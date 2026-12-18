"""Export captured RGB and 30 Hz trajectories to a single LeRobot v3 dataset."""
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from collect import ROOT, TASK, HEIGHT, WIDTH, write_json
from record_demo import JOINTS, video_key
from scene import CAMERAS, FPS

def main():
    name = "local/l1_pnp50_v1"
    root = ROOT/"lerobot"
    features={key:{"dtype":"float32","shape":(16,),"names":JOINTS} for key in ["observation.state","action"]}
    features.update({video_key(cam):{"dtype":"video","shape":(HEIGHT,WIDTH,3),"names":["height","width","channels"]} for cam in CAMERAS})
    if not root.exists():
        stage=ROOT/"lerobot.building"
        ds=LeRobotDataset.create(name,root=stage,fps=FPS,robot_type="vlai_l1_sim",features=features,
                                  vcodec="h264",encoder_threads=2,streaming_encoding=True)
        for e in range(50):
            ep=ROOT/"train"/f"{e:02d}"
            images={c:np.load(ep/f"{c}.npy",mmap_mode="r") for c in CAMERAS}
            with np.load(ep/"trajectory.npz") as tr:
                states,actions=tr["state"],tr["action"]
            for i,(state,action) in enumerate(zip(states,actions,strict=True)):
                ds.add_frame({"observation.state":state,"action":action,"task":TASK,
                              **{video_key(c):np.array(v[i]) for c,v in images.items()}})
            ds.save_episode()
            print("export",e,flush=True)
        ds.finalize()
        stage.rename(root)
    ds=LeRobotDataset(name,root=root)
    assert (ds.num_episodes,len(ds),ds.fps)==(50,50*469,30)
    table=pq.read_table(root/"data")
    sample_indices=[0,234,468]
    for e in range(50):
        ep=ROOT/"train"/f"{e:02d}"
        with np.load(ep/"trajectory.npz") as tr:
            for field,key in [("observation.state","state"),("action","action")]:
                np.testing.assert_array_equal(table[field].slice(e*469,469).to_pylist(),tr[key])
        for i in sample_indices:
            row=ds[e*469+i]
            assert row["task"]==TASK
            for cam in CAMERAS:
                img=row[video_key(cam)].numpy()
                rgb=np.load(ep/f"{cam}.npy",mmap_mode="r")[i].astype("f4")/255
                assert img.shape==(3,HEIGHT,WIDTH) and np.mean(abs(img.transpose(1,2,0)-rgb))<.045
    write_json(ROOT/"dataset_verification.json",dict(episodes=50,frames=len(ds),fps=30,cameras=list(CAMERAS),
               camera_size_wh=[WIDTH,HEIGHT],format="LeRobot v3",rgb_triplets_spot_checked=50*len(sample_indices),
               all_state_action_rows_checked=len(ds)))

if __name__=="__main__":
    main()
