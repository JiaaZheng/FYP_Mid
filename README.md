# Improving Robotic Manipulation Generalization through Depth-Aware Perception and Agentic Recovery

**Jia Zheng · HKUST(GZ) · AI Thrust · Research-oriented FYP**  
Midterm code and experiments · 18 December 2026

## Review the results offline

From the extracted folder, run the following command with Python 3.10 or newer. It uses only the standard library and reads two local CSV files. It does not start any hardware, contact a server or load a model.

```sh
python3 -B Review/analyse.py
```

The script checks the trial keys, scoring flags and pairing information, then recomputes the two L1 tables and paired statistics in the milestone report. For the shared policy, the expected totals are **82/100 nominal, 26/100 position, 87/100 light, 88/100 mechanics and 24/100 combined OOD**. The data cover 800 main trials and 300 additional single-factor trials. These are simulated outcomes. The two files in `Review/inputs/` contain only selected metrics and hashes from this project's runs. Replaying the physical trajectories or rerunning the models requires separate resources.

## Where to read the code

| Report topic | Source entry points | Project work |
| --- | --- | --- |
| Physical L1 and PICO 4 Ultra | `L1/real_teleop/vendor_session.py`, `headset.py`, `vendor_topics.py` | Calibration, controller mapping, pause and return logic, interface to the factory arm controller |
| Data collection | `L1/real_teleop/capture.py`, `rgb_capture.py`, `head_rgbd.py`, `export_real.py` | Wrist RGB, head RGB-D, state and target recording, time alignment and export |
| L1 simulation | `L1-sim/pnp50/` and `L1-sim/experiments/vendor_20261214/src/` | Six tasks, scripted demonstrations, model checks, training, closed-loop evaluation and scoring |
| Generalization | `report_factors_20261215/` under the vendor experiment, `Review/analyse.py` | Controlled perturbations, paired outcomes, contact analysis and uncertainty |
| Three reproduction studies | `Reproductions/` and `Review/check_reproductions.py` | Evaluation wrappers, trial matching, a repair experiment and result checks |
| Earlier development | `Pilots/` | Initial PICO interface, earlier scene models, transfer studies, migration and diagnostics. Use the vendor experiment above for report results. |

See [Experiment guide](EXPERIMENTS.md) for external dependencies, pinned versions and scripts. `MANIFEST.csv` lists each payload file, its source group and changes for review. It excludes itself and `SHA256SUMS`. Verify all other files on Linux with `sha256sum -c SHA256SUMS` from this directory.

## Scope and attribution

This submission contains project-specific code and small supporting files. It excludes the public repositories, manufacturer SDK, robot models and meshes, pretrained and trained weights, raw demonstrations, videos and personal device settings. Code snapshots retain a few identical modules where experiments import them from different locations. The ASPIRE single-push baseline adapts waypoints from its cited public example. Its learned skill and repaired policy are experiment outputs. OpenAI Codex assisted with implementation, experiments, analysis and documentation, as disclosed in the report.

The physical deployment used human teleoperation. Autonomous L1 policy tests ran in simulation with RGB input. Depth-conditioned control and agent-guided recovery on L1 remain research directions. The ASPIRE repair study ran separately in LIBERO.

**Hardware caution.** The start scripts, service templates, CAN setup and motion routines are for source review. Running them on configured equipment can move the robot. Only the offline analysis above and the two mock tests documented in the guide are intended for equipment-free L1 review.
