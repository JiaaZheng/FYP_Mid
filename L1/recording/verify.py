"""Read the episode table, RGB video and one complete training sample independently."""
import json
from pathlib import Path
import sys
import av
import numpy as np
import pyarrow.parquet as pq
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from export import EEF,JOINTS,VIDEO

def verify(root,index=0):
    info=json.loads((root/'meta/info.json').read_text())
    layout=json.loads((root/'meta/modality.json').read_text())
    assert list(layout['video'])==['third_view'] and info['fps']==30
    assert info['features']['action']['names']==JOINTS and info['features']['action.eef']['names']==EEF
    args=dict(episode_chunk=index//info['chunks_size'],episode_index=index,video_key=VIDEO)
    table=pq.read_table(root/info['data_path'].format(**args))
    n=len(table)
    values=lambda key: np.asarray(table[key].to_pylist())
    np.testing.assert_array_equal(values('frame_index'),np.arange(n))
    np.testing.assert_allclose(values('timestamp'),np.arange(n)/30,atol=1e-5)
    assert values('observation.state').shape==(n,16) and values('action').shape==(n,16)
    assert values('action.eef').shape==(n,14) and np.all(values('observation.img_state_delta')==0)
    for i in (3,10):
        np.testing.assert_allclose(np.linalg.norm(values('action.eef')[:,i:i+4],axis=1),1.,atol=1e-6)
    clip=root/info['video_path'].format(**args)
    with av.open(str(clip)) as c:
        st=c.streams.video[0]
        assert (st.width,st.height,st.codec_context.name)==(640,480,'h264')
        frames=0
        for f in c.decode(st):
            assert abs(float(f.pts*st.time_base)-frames/30)<.0001
            frames+=1
        assert frames==n
    d=LeRobotDataset(repo_id='local/l1_sim',root=root,video_backend='pyav')
    row=d[int(values('index')[0])]
    assert tuple(row[VIDEO].shape)==(3,480,640)
    print(f'{n} aligned frames; {n/30:.2f}s; training reader OK; {clip}')

if __name__=='__main__': verify(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 0)
