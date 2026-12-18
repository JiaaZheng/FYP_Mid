"""Publish a complete real-robot episode using the installed G1 exporter."""
import av
from PIL import Image
from rgb_capture import CAMERAS, CAMERA_ROLES, MAX_DELTA_NS
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from paths import L1
sys.path.insert(0, str(L1 / 'recording'))
from export import DataCollectionInfo, FEATURES, FPS, Gr00tDataExporter, MODALITY, exchange, sampled
from model import Model, multiply, rotation
import numpy as np
from scipy.spatial.transform import Rotation

CLOCKS = ('pico_ns', 'left_read_ns', 'right_read_ns', 'command_ns')
FEATURE = {k: FEATURES[k] for k in ('observation.state', 'action', 'action.eef')}
FEATURE['capture.clocks_ns'] = dict(dtype='int64', shape=(4,), names=list(CLOCKS))
MOD = dict(MODALITY, video={})


def wrists(model, action):
    result = []
    for offset, side in [(0,'left'),(8,'right')]:
        t = np.eye(4).tolist()
        for origin, axis, idx in model.chains[side]:
            t = multiply(t, origin)
            if idx is not None:
                t = multiply(t, rotation(axis, action[offset+idx]))
                if idx == 6:
                    break
        t = np.array(t)
        result.extend(t[:3,3])
        xyzw = Rotation.from_matrix(t[:3,:3]).as_quat()
        result.extend(xyzw[[3,0,1,2]])
    return np.array(result)


def publish(dest, op, raw):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent/('.'+dest.name+'.lock')).open('a') as lock, tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage = Path(tmp)/'dataset'
        if dest.exists():
            info = json.loads((dest/'meta/info.json').read_text())
            if op != 'delete' and raw.name in info.get('capture_ids', []):
                return
            for folder in ('meta','data','videos','depth'):
                if (dest/folder).exists():
                    shutil.copytree(dest/folder, stage/folder, copy_function=shutil.copy2 if folder=='meta' else os.link)
        if op == 'delete' and not stage.exists():
            raise ValueError('没有可删除的轮次')
        depth = dest.name == 'l1_real_rgbd'
        rgb = depth or dest.name == 'l1_real_rgb'
        videos = {key:'observation.images.'+key for key in CAMERAS} if rgb else {}
        features = dict(FEATURE)
        modality = dict(MOD, video={key:{'original_key': field} for key,field in videos.items()})
        if rgb:
            features['capture.rgb_ns'] = dict(dtype='int64', shape=(len(videos),), names=list(videos))
            for key, field in videos.items():
                width, height = CAMERAS[key][-2:]
                features[field] = dict(dtype='video', shape=[height,width,3], names=['height','width','channel'])
        if depth:
            features['capture.head_depth_ns'] = dict(dtype='int64', shape=(1,), names=['head_depth'])
            features['capture.head_depth_mm_per_unit'] = dict(dtype='float32', shape=(1,), names=['head_depth'])
        out = Gr00tDataExporter.create(save_root=stage, fps=FPS, features=features, modality_config=modality,
                    task='demo', robot_type='vlai_l1', data_collection_info=DataCollectionInfo(robot_type='vlai_l1'),
                    script_config=dict(camera={k:CAMERAS[k][0] for k in videos} or None, arm_unit='rad', finger_unit='m', clock_units='ns'))
        idx = out.meta.total_episodes
        breaks = []
        depth_template = 'depth/episode_{episode_index:06d}/frame_{frame_index:06d}.png'
        try:
            if op == 'delete':
                for writer in out.video_writers.values():
                    writer.cancel()
                if idx == 0 or not out.delete_episode(idx-1):
                    raise ValueError('无法删除末轮')
            elif op in ('save', 'discard'):
                model = Model(L1/'prepare/robot-bimanual.urdf')
                frames = 0
                for row in sampled(raw, breaks):
                    frame = {'observation.state': np.array(row['q']), 'action': np.array(row['action']),
                                   'action.eef': wrists(model,row['action']),
                                   'capture.clocks_ns': np.array(row['clocks'], dtype=np.int64)}
                    if rgb:
                        clocks = row['rgb_ns']
                        frame['capture.rgb_ns'] = np.array(clocks, dtype=np.int64)
                        for (key, field), stamp in zip(videos.items(), clocks, strict=True):
                            if abs(stamp-row['clocks'][-1]) > MAX_DELTA_NS:
                                raise ValueError(f'{key} 图像与控制帧不同步')
                            with Image.open(raw.with_suffix('.rgb')/key/f'{stamp}.jpg') as img:
                                if img.size != CAMERAS[key][-2:]:
                                    raise ValueError(f'{key} 图像尺寸不符')
                                frame[field] = np.array(img.convert('RGB'))
                    if depth:
                        stamp, scale = row['head_depth']
                        if abs(stamp-row['clocks'][-1]) > MAX_DELTA_NS:
                            raise ValueError('深度图与机器人记录不同步')
                        frame['capture.head_depth_ns'] = np.array([stamp],dtype=np.int64)
                        frame['capture.head_depth_mm_per_unit'] = np.array([scale],dtype=np.float32)
                        color_stamp = dict(zip(videos,clocks,strict=True))['head']
                        src = raw.with_suffix('.rgb')/'head'/f'{color_stamp}.png'
                        dst = stage/depth_template.format(episode_index=idx,frame_index=frames)
                        dst.parent.mkdir(parents=True,exist_ok=True)
                        os.link(src,dst)
                    out.add_frame(frame)
                    frames += 1
                if op=='save':
                    out.save_episode()
                else:
                    out.save_episode_as_discarded()
                for field in videos.values():
                    with av.open(str(stage/out.meta.get_video_file_path(idx, field))) as media:
                        if sum(1 for _ in media.decode(video=0)) != frames:
                            raise ValueError(f'{field} 视频帧数不匹配')
            else:
                raise ValueError(op)
        finally:
            for writer in out.video_writers.values():
                if not writer._stopped:
                    writer.cancel()
        for field in videos.values():
            (stage/out.meta.get_video_file_path(out.meta.total_episodes,field)).unlink(missing_ok=True)
            if op == 'delete':
                (stage/out.meta.get_video_file_path(idx,field)).unlink(missing_ok=True)
        path = stage/'meta/info.json'
        info = json.loads(path.read_text())
        if rgb:
            info['camera_roles'] = {'observation.images.'+k:v for k,v in CAMERA_ROLES.items()}
            info['camera_sync'] = dict(
                serials={k:CAMERAS[k][0] for k in videos}, clock='host_monotonic_ns',
                source='GStreamer V4L2 buffer PTS mapped to the host monotonic clock',
                reference='capture.clocks_ns.command_ns', max_abs_delta_ns=MAX_DELTA_NS)
        if depth:
            if op == 'delete':
                shutil.rmtree(stage/'depth'/f'episode_{idx-1:06d}')
            info['head_depth'] = dict(path=depth_template, size_hw=[576,640], dtype='uint16',
                encoding='lossless PNG', coordinates='native depth camera', invalid_value=0,
                mm_per_unit_field='capture.head_depth_mm_per_unit', timestamp_field='capture.head_depth_ns',
                source_serial=CAMERAS['head'][0])
            info['camera_sync']['head_clock'] = 'SDK color host time mapped to monotonic; depth offset from paired device timestamps'
        ids = info.setdefault('capture_ids',[])
        segments = info.setdefault('resume_frames', {})
        if op == 'delete':
            ids.pop()
            segments.pop(str(idx-1),None)
            info['discarded_episode_indices'] = [i for i in info.get('discarded_episode_indices',[]) if i<idx-1]
            info['splits'] = {'train':f'0:{idx-1}'}
            info['total_chunks'] = (idx-1+info['chunks_size']-1)//info['chunks_size']
        else:
            ids.append(raw.name)
            segments[str(idx)] = breaks
        path.write_text(json.dumps(info, indent=2))
        exchange(stage,dest)


if __name__=='__main__':
    publish(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
