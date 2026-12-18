# Experiment guide

## Physical L1

Run these two checks from the submission root on a Unix-like system with Python 3.10 or newer. They use a mock transport and temporary directories. Some cases deliberately simulate failed transitions. Check the final message and exit status.

```sh
(
  set -e
  cd L1
  python3 -B real_teleop/test_vendor_session.py
  python3 -B real_teleop/test_return_timing.py
)
```

`L1/prepare/` contains the pose, joint-limit and communication checks. `L1/feedback/`, `viewer/`, `g1_compare/` and `recording/` cover feedback, visualization, comparison and export experiments. Live use relies on ROS 2 Humble, the L1 factory stack, [XRoboToolkit](https://github.com/XR-Robotics/XRoboToolkit-PC-Service), tracking and camera drivers. The physical L1 URDF, G1 assets and vendor SDK are external. The boot templates use `ROBOT_USER` and `YOUR_PICO_SERIAL` placeholders. Camera binding reads `L1_LEFT_WRIST_SERIAL`, `L1_RIGHT_WRIST_SERIAL` and `L1_HEAD_SERIAL`. An early viewer reads `L1_MINIPC`. Inspect deployment scripts as source only.

## L1 training and evaluation

The commands below document the study and require an isolated, provisioned experiment workspace. For an offline check of the report, use `Review/analyse.py` instead. The inputs for that script are already included.

**External assets.** Under `L1-sim/` supply the manufacturer's `assets/xarm/xarm_bimanual.xml` with its meshes. `tasks.py` checks the XML digest. Supply [LeRobot π0.5 base](https://huggingface.co/lerobot/pi05_base/tree/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0) configuration and `model.safetensors` under `pi05_runtime/checkpoint/`, plus `pi05_runtime/tokenizer.model`. The runtime records the tokenizer URL and checks both file digests.

**Environment.** The GPU stages use Linux, Python 3.12, CUDA, EGL, PyTorch 2.7.1, LeRobot 0.4.4, Transformers 4.53.3 and MuJoCo 3.3.7. See `pi05_runtime/requirements-runtime.txt` for runtime versions. Include NumPy, SciPy, Pillow and PyAV for simulation and rendering. `L1-sim/requirements.lock` records a separate environment with CPU PyTorch. Keep it separate from the GPU runtime. Original batch launchers, including `collect_all.py`, assume assigned devices 2 and 3. Adapt device IDs before scheduling jobs.

### From demonstrations to policies

From `L1-sim/`, configure the pick-and-place experiment first. Its 50 demonstrations are the sixth task in the shared training set.

```sh
export L1_ROOT="$PWD"
export PY="$(command -v python3)"
export PYTHONPATH="$L1_ROOT:$L1_ROOT/pnp50:$L1_ROOT/pi05_runtime"
export MUJOCO_GL=egl HF_HUB_OFFLINE=1
"$PY" pnp50/collect.py train 0 1
"$PY" pnp50/learn.py cache
"$PY" pnp50/learn.py train
```

The final study adds press, pull, turn, push and lift to the same L1 model. `testbot.py` checks joints, actuators, cameras and mesh counts against the original scene. `capture_stage.sh` collects and verifies 50 successful demonstrations for each new task. `dataset.py` indexes the 300 training trajectories. The five specialists and the shared run each train for 1,800 updates. The pick-only policy is a separate transfer baseline.

```sh
export SIX_ROOT="$L1_ROOT/experiments/vendor_20261214"
export PYTHONPATH="$SIX_ROOT/src:$L1_ROOT/pnp50:$L1_ROOT:$L1_ROOT/pi05_runtime"
cd "$SIX_ROOT"
mkdir -p logs
bash src/capture_stage.sh > logs/capture.log
"$PY" src/finetune.py prefix
for name in button drawer lever push lift multi
do
  "$PY" src/finetune.py fit --name "$name"
done
"$PY" src/finetune.py verify
```

### Matched evaluations

`base` denotes the original public checkpoint. `tuned` denotes transfer of the pick-only policy with no fine-tuning on the five new tasks. Each task name selects its specialist and `multi` selects the shared policy. The original baseline is pinned to the stored pick-only checkpoint hash and calibration. Independent retraining may produce different bytes. Record a new experiment identity for such a run and keep the reference checks intact.

```sh
for name in base tuned button drawer lever push lift multi
do
  "$PY" src/rollouts.py "$name"
done
"$PY" src/comparison.py --baseline results --current results --out comparison
"$PY" report_factors_20261215/run_factors.py --rank 0
"$PY" report_factors_20261215/run_factors.py --rank 1
"$PY" report_factors_20261215/verify_factors.py
```

These commands summarize stage order. The study used parallel workers. The factor launcher packages the original three-condition call for review. The wider `--extra` sweep also tests color. The main design is 5 tasks × 20 layouts × 4 policies × 2 domains. The shared policy adds 5 × 20 × 3 trials. The three interventions separately change object position, illumination or a task-specific mechanical parameter. `comparison/episodes.csv` and `report_factors_20261215/factors.csv` supply the selected columns in `Review/inputs/`. The report treats repeated seed IDs as blocks. The base checkpoint had 0 successes across 200 trials and is checked separately from the three main table columns.

`src/renderer.py` renders saved rollouts. `Pilots/` preserves earlier layouts, some using proxy geometry. Its paths reflect historical workspaces. `Pilots/migration/port.py` rewrites source files and is retained for inspection only.

## Reproduction studies

Each wrapper assumes a separate checkout and its own runtime. Only the project-side additions are supplied.

| Study | Pinned source | Interface and boundary |
| --- | --- | --- |
| PrismWAM | [THUSI-Lab/PrismWAM](https://github.com/THUSI-Lab/PrismWAM/tree/e391e0dcc71d97e891ca451edd7d78a0fd58be1a) | Place `scripts/robotwin/eval_robotwin.py` at that relative path. It runs RoboTwin clean and randomized tasks and compares results with Table 12. Provide `external/RoboTwin`, its XPolicyLab runtime, client and policy environments, and `--weights` pointing to the parent of `PrismWAM/robotwin`. |
| BenchAudit | [ripl/ManipulationBenchmarkAudit](https://github.com/ripl/ManipulationBenchmarkAudit/tree/a5ad04ab0f26d46680c4d1c24911c728d37f7d16) | Under `Reproductions/BenchAudit/`, the scripts expect `ManipulationBenchmarkAudit/`, `external/LIBERO_runtime/` and external checkpoints. `run_libero_eval.py` evaluates trials. `run_libero_task_shards.py` distributes tasks. `create_reproduction_report.py` summarizes comparisons. |
| ASPIRE | [NVlabs/ASPIRE](https://github.com/NVlabs/ASPIRE/tree/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7) | Place `libero_walkthrough.py` in the checkout root. The default replay uses the external example. `--live` requests a new coding-agent run and requires separate authorization and setup. `live_repair/` contains the actual hinge-hinted, agent-generated repair and the resulting skill description. Two attempts to reuse the written skill failed before motion. |

`python3 -B Review/check_reproductions.py --help` lists optional checks against external results. The checker compares 500 matched LIBERO-Long trials, RoboTwin per-task counts, and the ASPIRE episode sequence. The upstream source, published trial files and full run outputs are excluded.
