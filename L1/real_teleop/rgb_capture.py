"""Three serial-bound UVC color streams on the miniPC monotonic time base."""
from collections import deque
from pathlib import Path
import os
import json
import shutil
import subprocess
import sys
import tempfile
import time

# serial, Linux UVC control interface, video index, native color format and dimensions
CAMERAS = {
    'left_wrist': (os.environ.get('L1_LEFT_WRIST_SERIAL', 'SET_LEFT_WRIST_SERIAL'), '00', 4, 'raw', 640, 480),
    'right_wrist': (os.environ.get('L1_RIGHT_WRIST_SERIAL', 'SET_RIGHT_WRIST_SERIAL'), '00', 4, 'raw', 640, 480),
    'head': (os.environ.get('L1_HEAD_SERIAL', 'SET_HEAD_SERIAL'), '00', 0, 'jpeg', 1280, 720),
}
CAMERA_ROLES = {'left_wrist':'left_wrist', 'right_wrist':'right_wrist', 'head':'head'}
MAX_DELTA_NS = 50_000_000


def device(serial, interface, index):
    for node in Path('/sys/class/video4linux').glob('video*'):
        usb = (node/'device').resolve()
        if ((node/'index').read_text().strip() == str(index)
                and (usb/'bInterfaceNumber').read_text().strip() == interface
                and (usb.parent/'serial').is_file()
                and (usb.parent/'serial').read_text().strip() == serial):
            return '/dev/' + node.name
    raise RuntimeError(f'{serial} 的彩色视频节点不存在')


def run_camera(key, directory):
    import gi
    gi.require_version('Gst', '1.0')
    gi.require_version('GstApp', '1.0')
    from gi.repository import Gst, GstApp
    Gst.init(None)
    serial, interface, index, fmt, width, height = CAMERAS[key]
    path = device(serial, interface, index)
    caps = 'image/jpeg' if fmt == 'jpeg' else 'video/x-raw,format=YUY2'
    encode = '' if fmt == 'jpeg' else ' ! jpegenc quality=88'
    pipeline = Gst.parse_launch(f'v4l2src device={path} ! {caps},width={width},height={height},framerate=30/1'
                                + encode + ' ! appsink name=frames max-buffers=2 drop=true sync=false')
    # GstSystemClock (monotonic) supplies both base_time and running-time mapping.
    pipeline.use_clock(Gst.SystemClock.obtain())
    sink = pipeline.get_by_name('frames')
    recent = deque()
    try:
        pipeline.set_state(Gst.State.PLAYING)
        while True:
            timeout = 2 if recent else 8  # Femto Bolt needs several seconds on cold start.
            sample = sink.emit('try-pull-sample', timeout * Gst.SECOND)
            if sample is None:
                err = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
                raise RuntimeError(str(err.parse_error()[0]) if err else '相机取帧超时')
            buf = sample.get_buffer()
            pts = sample.get_segment().to_running_time(Gst.Format.TIME, buf.pts)
            stamp = pipeline.get_base_time() + pts
            if pts == Gst.CLOCK_TIME_NONE or not 0 <= time.monotonic_ns()-stamp < 500_000_000:
                raise RuntimeError(f'{key} 相机时间戳异常')
            target = directory/f'{stamp}.jpg'
            tmp = directory/'frame.tmp'
            tmp.write_bytes(buf.extract_dup(0, buf.get_size()))
            os.replace(tmp, target)
            recent.append(target)
            if len(recent) > 90:
                recent.popleft().unlink(missing_ok=True)
    finally:
        pipeline.set_state(Gst.State.NULL)


class CameraRing:
    """Camera I/O is outside the control loop; only recording writes a persistent draft."""
    def __init__(self, depth=False):
        self.depth = depth
        self.tmp = None
        self.children = {}

    def start(self):
        self.close()
        self.tmp = tempfile.TemporaryDirectory(prefix='l1-rgb-', dir=os.getenv('XDG_RUNTIME_DIR') or None)
        for key in CAMERAS:
            folder = Path(self.tmp.name)/key
            folder.mkdir()
            with (folder/'error.log').open('w') as log:
                args = ['/usr/bin/python3', __file__, key, str(folder)]
                if self.depth and key == 'head':
                    args.append('--depth')
                self.children[key] = subprocess.Popen(args,
                                                      stderr=log, stdin=subprocess.DEVNULL)

    def close(self):
        for proc in self.children.values():
            proc.terminate()
        for proc in self.children.values():
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self.children.clear()
        if self.tmp:
            self.tmp.cleanup()
            self.tmp = None

    def stamps(self, key):
        folder = Path(self.tmp.name)/key
        if self.children[key].poll() is not None:
            lines = (folder/'error.log').read_text().strip().splitlines()
            raise RuntimeError(f'{key}: ' + (lines[-1] if lines else '相机已退出'))
        return sorted(int(p.stem) for p in folder.glob('*.jpg'))

    def ready(self):
        if not self.tmp or len(self.children) != len(CAMERAS):
            return '三路相机正在启动'
        try:
            for key in CAMERAS:
                stamps = self.stamps(key)
                if not stamps or time.monotonic_ns()-stamps[-1] > 200_000_000:
                    return key+' 等待新图像'
        except RuntimeError as error:
            return str(error)
        return ''

    def match(self, target, dest):
        # Wait for a bracketing frame, including time spent converting raw UVC to JPEG.
        deadline = time.monotonic()+.20
        selected = []
        depth_meta = None
        for key in CAMERAS:
            while True:
                stamps = self.stamps(key)
                if stamps and stamps[-1] >= target or time.monotonic() >= deadline:
                    break
                time.sleep(.004)
            stamp = min(stamps, key=lambda t: abs(t-target)) if stamps else None
            if stamp is None or abs(stamp-target) > MAX_DELTA_NS:
                raise ValueError(f'{key} 与机械臂帧未对齐，目标 {target} ns，最近图像 {stamp} ns')
            filename = f'{stamp}.jpg'
            dst = dest/key/filename
            if not dst.exists():
                shutil.copyfile(Path(self.tmp.name)/key/filename, dst)
            if self.depth and key == 'head':
                folder = Path(self.tmp.name)/key
                depth_meta = json.loads((folder/f'{stamp}.json').read_text())
                if abs(depth_meta[0]-target) > MAX_DELTA_NS:
                    raise ValueError('头部深度帧与控制帧不同步')
                depth_file = dst.with_suffix('.png')
                if not depth_file.exists():
                    shutil.copyfile(folder/depth_file.name, depth_file)
            selected.append(stamp)
        return dict(rgb_ns=selected, head_depth=depth_meta) if self.depth else dict(rgb_ns=selected)


if __name__ == '__main__':
    if sys.argv[3:] == ['--depth']:
        from head_rgbd import record
        record(Path(sys.argv[2]))
    else:
        run_camera(sys.argv[1], Path(sys.argv[2]))
