"""Verify completed outcomes and write a Chinese report from real artifacts."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    reports = root / 'reports'
    state = json.loads((reports / 'libero_pipeline_status.json').read_text())
    assert state['phase'] == 'completed' and state['completed_tasks'] == 40
    rows = list(csv.DictReader((reports / 'libero_reproduction_summary.csv').open()))
    assert len(rows) == 4
    integrity = []
    expected_counts = {'libero_spatial': 495, 'libero_object': 500, 'libero_goal': 494, 'libero_10': 462}
    labels = {'libero_spatial': 'Spatial', 'libero_object': 'Object', 'libero_goal': 'Goal', 'libero_10': 'Long'}

    def link(label, path):
        return f'[{label}](<{path.resolve()}>)'

    lines = []
    for row in rows:
        suite = row['suite']
        folder = root / f"runs/libero/{suite}/step{row['step']}"
        trial_path = folder / 'trials.csv'
        trials = list(csv.DictReader(trial_path.open()))
        assert len(trials) == 500
        assert {(int(t['task_idx']), int(t['trial_idx'])) for t in trials} == {(i, j) for i in range(10) for j in range(50)}
        assert all(t['success'] in ('0', '1') for t in trials)
        count = sum(int(t['success']) for t in trials)
        assert count == int(row['successes'])
        assert int(row['paper_successes']) == expected_counts[suite]
        integrity.append({'suite': suite, 'trials': 500, 'successes': count, 'trials_csv_sha256': hashlib.sha256(trial_path.read_bytes()).hexdigest()})
        difference = (count - expected_counts[suite]) / 5
        lines.append(f"| {labels[suite]} | {expected_counts[suite] / 5:.1f}% | {count / 5:.1f}% | {difference:+.1f} | {count}/500 | {row['paired_outcome_disagreements']} |")
    (reports / 'final_result_integrity.json').write_text(json.dumps(integrity, indent=2))
    commits = json.loads((reports / 'source_commits.json').read_text())
    hashes = json.loads((reports / 'libero_checkpoint_hashes.json').read_text())
    assert len(hashes) == 4 and all(row['matches'] for row in hashes)
    validation = json.loads((root / 'logs/release_validation.stdout.json').read_text())
    assert validation['status'] == 'passed' and validation['exact_input_summary']['status'] == 'passed'
    current_diff = json.loads((root / 'logs/compare_paper.stdout.json').read_text())
    assert current_diff['mismatch_count'] == 88

    def event_records(paths):
        outcomes, states = {}, {}
        for path in paths:
            for line in path.read_text().splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get('event') == 'trial_finished':
                    outcomes[(event['task'], event['trial_idx'])] = event['observed_success']
                elif event.get('event') == 'trial_started':
                    states[(event['task'], event['trial_idx'])] = event['input_state_sha256']
        return outcomes, states

    pilot_checks = []
    for suite in ['libero_spatial', 'libero_object']:
        a, sa = event_records((root / f'runs/libero_serial_partial/{suite}').glob('step*/progress.jsonl'))
        b, sb = event_records((root / f'runs/libero_task_shards/{suite}').glob('step*/task_*/progress.jsonl'))
        shared = set(a) & set(b)
        shared_states = set(sa) & set(sb)
        pilot_checks.append({'suite': suite, 'shared_completed_instances': len(shared),
                             'outcome_disagreements': sum(a[key] != b[key] for key in shared),
                             'shared_input_states': len(shared_states),
                             'input_state_hash_disagreements': sum(sa[key] != sb[key] for key in shared_states)})
    (reports / 'serial_vs_task_shards.json').write_text(json.dumps(pilot_checks, indent=2))
    pilot_n = sum(row['shared_completed_instances'] for row in pilot_checks)
    pilot_diff = sum(row['outcome_disagreements'] for row in pilot_checks)
    state_diff = sum(row['input_state_hash_disagreements'] for row in pilot_checks)
    completed = datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
    table = '\n'.join(lines)
    report = f'''**What Are We Actually Benchmarking in Robot Manipulation 复现结果**

已在 `BenchAudit` 完成四套 LIBERO 公开 checkpoint 的独立仿真复评，共 **2000 次正式试验**，并完成公开数值、图表和精确初始状态材料的验证。此次使用作者发布权重，没有从头训练模型。报告生成时间为北京时间 {completed}。

**正式结果**

| Suite | 论文所选 checkpoint | 本次复评 | 差值百分点 | 本次成功数 | 与公开逐次结果不同的标签数 |
|---|---:|---:|---:|---:|---:|
{table}

每套都覆盖任务 0–9，各任务官方初始状态 0–49；已重新读取逐次结果验证 500 个实例完整且没有重复，成功数与汇总一致。一次 smoke test 和保留的串行试验没有混入正式 2000 次结果。逐套数据见 {link('结果对照 CSV', reports / 'libero_reproduction_summary.csv')}，结果文件校验见 {link('完整性记录', reports / 'final_result_integrity.json')}。

**运行方式及版本**

- 论文代码：`{commits['audit']}`，上游训练和评测源码未修改。实际调用的是 [`libero.py::eval`](https://github.com/ripl/ManipulationBenchmarkAudit/blob/{commits['audit']}/shortcut_solvability/code/shortcut_policy/libero.py#L279-L366)。
- 官方 LIBERO：`{commits['libero']}`。源码和资产的 1086 个文件按官方 Git blob SHA1 验证，记录见 {link('源码清单', reports / 'libero_source_snapshot_manifest.json')}。
- 四个模型权重均与作者发布的 SHA256 一致，见 {link('权重校验', reports / 'libero_checkpoint_hashes.json')}。
- 正式评测使用独立 Python 3.8.20、PyTorch 2.4.1+cu121、torchvision 0.19.1、NumPy 1.23.5、MuJoCo 2.3.7、robosuite 1.4.1、xFormers 0.0.28.post1。完整实际依赖见 {link('环境快照', reports / 'libero_pip_freeze.txt')}，硬件见 {link('硬件记录', reports / 'hardware.json')}。
- 使用 GPU 0、1，按任务分片，每任务仍调用发布的完整评测函数运行 50 个官方实例，再汇总为每套 500 次。没有改变动作、观测、物理步进、成功判定或输入初始状态。配置副本、每任务逐次结果和运行版本位于 `configs/libero_eval/task_shards/` 与 `runs/libero_task_shards/`。
- 与保留的串行试验共有 {pilot_n} 个已完成实例，成功标签有 {pilot_diff} 个差异，初始状态哈希有 {state_diff} 个差异。详见 {link('串行与分片对照', reports / 'serial_vs_task_shards.json')}。

实际模型是 0.09B 量级 DINOv2 图像编码器和 MLP。正式日志记录了真实 GPU 前向、参数数目、输出形状和逐次试验，不是随机骨干或合成仿真结果。完整选定权重使用严格加载；评测配置将 `pretrained_visual` 设为 false，避免下载随后会被完整 checkpoint 覆盖的初始化权重。

**环境差异和证据边界**

DINOv2 固定为官方历史版本 `{commits['dinov2']}`，其 14 个核心文件中 12 个与作者保存的源码哈希一致。`attention.py`、`block.py` 的历史精确实现未恢复；本次对所选官方版本只添加延迟求值类型注解，适配 Python 3.8。具体记录和补丁见 {link('DINOv2 来源说明', reports / 'dinov2_runtime_source.json')}。因此不能把本次运行称作与历史环境逐项完全相同，也没有证明数值差异具体由哪一项环境因素造成。

LIBERO 的旧式安装声明没有在现代 editable wheel 中注册 namespace 源码根目录，本次通过显式导入路径解决；同时补齐官方要求的 `future` 依赖。这些兼容处理没有修改官方 benchmark 源码。CPU 分析使用已有环境只读运行，其版本与正式 GPU 环境分别记录，见 {link('CPU 分析环境', reports / 'cpu_analysis_environment.json')}。

运行日志还记录了 1 条 MuJoCo QACC 非有限或过大加速度警告，发生在 Long 的任务 5、实例 18；该实例按官方成功判定记为失败，完整计入本次 500 次结果。警告和相邻试验记录见 {link('物理稳定性记录', reports / 'physics_warning_audit.json')}，原始 MuJoCo 日志保存在 `logs/MUJOCO_LOG.TXT`。

**统计与图表复现**

主要结果重算、完整发布包验证、精确初始状态文件加载均通过。当前分析 CSV 与仓库提交的预期结果一致，冻结论文输入的数值表、TeX 表和 SVG 已重新生成，位于 `runs/analysis/`。

当前代码的 LIBERO 显著改进占比为 `144/789 = 18.3%`，冻结旧论文输入为 `156/789 = 19.8%`。`compare-paper` 的 88 条分类差异和退出码 1 是作者明确保留的版本差异，不能当作本次发布包检查失败。详见 {link('CPU 检查摘要', reports / 'cpu_reproduction_checks.json')} 和 {link('完整发布包验证', root / 'logs/release_validation.stdout.json')}。

**复现范围与产物**

本次完成的是 LIBERO 公开权重的完整四套复评和已发布统计材料复算；CALVIN、SimplerEnv 的真实 rollout 与从头训练尚未执行。

另核查了四个公开 checkpoint 的优化器快照：参数组大小均为 `[10, 175]`，未发现形状为 `[10, 32]` 的 task embedding 动量状态，这与发布 trainer 排除该参数的行为一致。因此，先前发现的现象不能直接当作“发布 trainer 偏离历史训练”的证据；它仍与论文 learned embedding 的表述存在需要澄清之处。完整快照检查见 {link('优化器证据', reports / 'checkpoint_optimizer_snapshot_audit.json')}。本次没有修改训练实现或重新训练模型。

服务器工作目录为 `BenchAudit`。`scripts/` 保留环境、下载、单任务评测及分片汇总脚本；`reports/` 保留版本、哈希、资源配置和完整性证据；`runs/libero/` 是四套最终结果；`runs/libero_task_shards/` 是官方评测函数产生的 40 个分片结果；`logs/` 保留准备和运行过程。
'''
    output = root / 'REPRODUCTION_REPORT_ZH_2026-11-13.md'
    output.write_text(report)
    print(output)
    print(table)


if __name__ == '__main__':
    main()
