#!/usr/bin/env python3
"""Read-only PICO pose probe. No ROS publication or robot control."""
import argparse
import json
import math
from pathlib import Path
import time

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds",type=float,default=20)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--compact",action="store_true",
                        help="Print a short hand-controller view; output file still stores raw JSONL")
    parser.add_argument("--print-every",type=int,default=1,
                        help="Print every N polls (polling remains 10 Hz)")
    args=parser.parse_args()
    if not 0 < args.seconds <= 600:
        parser.error("--seconds must be in (0, 600]")
    if args.print_every < 1:
        parser.error("--print-every must be at least 1")
    try:
        import xrobotoolkit_sdk as xrt
    except ImportError as exc:
        raise SystemExit("PICO SDK is missing in this Python environment: "+str(exc))
    required=["init","close","get_time_stamp_ns","get_left_controller_pose",
              "get_right_controller_pose","get_headset_pose"]
    missing=[name for name in required if not hasattr(xrt,name)]
    if missing:
        raise SystemExit("SDK API differs from this probe: "+", ".join(missing))
    output=None
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        output=args.output.open("x",encoding="utf-8")
    start=time.monotonic()
    last_timestamp=None
    changed=0
    invalid=0
    startup_samples=0
    invalid_after_first_timestamp=0
    stream_started=False
    samples=0
    longest_unchanged=0.0
    last_change=start
    ranges={side:{"min":[None]*3,"max":[None]*3,"pose_changes":0}
            for side in ["left","right"]}
    previous_poses={}
    input_ranges={}
    try:
        xrt.init()
        while time.monotonic()-start<args.seconds:
            now=time.monotonic()
            timestamp=int(xrt.get_time_stamp_ns())
            if timestamp>0:
                stream_started=True
            poses={side:list(getter()) for side,getter in [
                ("left",xrt.get_left_controller_pose),
                ("right",xrt.get_right_controller_pose),
                ("head",xrt.get_headset_pose)]}
            valid=all(len(p)==7 and all(math.isfinite(float(v)) for v in p) and
                      0.8 < sum(float(v)**2 for v in p[3:]) < 1.2
                      for p in poses.values())
            if not valid:
                invalid+=1
                if stream_started:
                    invalid_after_first_timestamp+=1
            if not stream_started:
                startup_samples+=1
            if timestamp>0 and timestamp!=last_timestamp:
                changed+=1
                last_change=now
            unchanged=now-last_change
            longest_unchanged=max(longest_unchanged,unchanged)
            row={"host_monotonic_ns":time.monotonic_ns(),"host_wall_ns":time.time_ns(),
                 "sdk_timestamp_raw_ns":timestamp,"poses_raw":poses,
                 "finite_pose_and_quaternion_norm_ok":valid,
                 "timestamp_unchanged_s":unchanged}
            for name in ["get_left_trigger","get_right_trigger","get_left_grip",
                         "get_right_grip","get_A_button","get_X_button"]:
                if hasattr(xrt,name):
                    row[name]=getattr(xrt,name)()
                    value=float(row[name])
                    if math.isfinite(value):
                        limits=input_ranges.setdefault(name,[value,value])
                        limits[0]=min(limits[0],value)
                        limits[1]=max(limits[1],value)
            for side in ranges:
                pose=poses[side]
                if len(pose)==7 and all(math.isfinite(float(v)) for v in pose):
                    for index,value in enumerate(pose[:3]):
                        value=float(value)
                        low=ranges[side]["min"][index]
                        high=ranges[side]["max"][index]
                        ranges[side]["min"][index]=value if low is None else min(low,value)
                        ranges[side]["max"][index]=value if high is None else max(high,value)
                    previous=previous_poses.get(side)
                    if previous is not None and any(abs(float(a)-float(b))>1e-6
                                                    for a,b in zip(previous,pose)):
                        ranges[side]["pose_changes"]+=1
                    previous_poses[side]=pose
            text=json.dumps(row,ensure_ascii=False)
            if samples % args.print_every == 0:
                if args.compact:
                    def format_pose(side):
                        return "["+", ".join(f"{float(v):+.3f}" for v in poses[side][:3])+"]"
                    def format_input(name):
                        return f"{float(row[name]):.2f}" if name in row else "n/a"
                    print(f"t={now-start:5.1f}s timestamp={timestamp} unchanged={unchanged:.1f}s "
                          f"L_xyz={format_pose('left')} R_xyz={format_pose('right')} "
                          f"L_trigger={format_input('get_left_trigger')} "
                          f"R_trigger={format_input('get_right_trigger')} "
                          f"L_grip={format_input('get_left_grip')} "
                          f"R_grip={format_input('get_right_grip')} "
                          f"A={row.get('get_A_button','n/a')} X={row.get('get_X_button','n/a')}",
                          flush=True)
                else:
                    print(text,flush=True)
            if output:
                output.write(text+"\n")
            samples+=1
            last_timestamp=timestamp
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        xrt.close()
        if output:
            output.close()
    report={"samples":samples,"observed_timestamp_changes":changed,
            "invalid_pose_samples":invalid,
            "startup_polls_before_first_positive_timestamp":startup_samples,
            "invalid_pose_samples_after_first_positive_timestamp":invalid_after_first_timestamp,
            "longest_unchanged_s":round(longest_unchanged,3),
            "controller_raw_position_ranges":ranges,
            "controller_input_ranges":input_ranges,
            "note":"Read-only diagnostic. Polling is 10 Hz; timestamp changes are not source FPS. Separate SDK getters are not an atomic frame. No controller tracking-status or robot-safety validation."}
    print(json.dumps(report,ensure_ascii=False))
    return 0 if changed>=2 and invalid_after_first_timestamp==0 else 2

if __name__=="__main__":
    raise SystemExit(main())
