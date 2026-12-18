"""Portable entry for the original two-worker, three-factor experiment.

Run in a separate experiment workspace with trained weights and vendor assets.
No hardware interface is used. This is deliberately distinct from --extra.
"""
import argparse
import os
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=(0,1), required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    l1 = Path(os.environ.get("L1_ROOT", root.parents[1])).resolve()
    os.environ.setdefault("L1_ROOT", str(l1))
    os.environ["SIX_ROOT"] = str(root)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    for path in [root/"fits/multi/expert.safetensors",root/"index.json",
                 l1/"assets/xarm/xarm_bimanual.xml"]:
        if not path.is_file():
            parser.error("Missing external experiment input: "+str(path))
    os.chdir(root)
    sys.path[:0]=[str(root/"src"),str(l1/"pnp50"),str(l1),str(l1/"pi05_runtime")]
    import rollouts
    rollouts.run("multi",["position","light","physics"],
                 root/"report_factors_20261215",args.rank,2)

if __name__=="__main__":
    main()

