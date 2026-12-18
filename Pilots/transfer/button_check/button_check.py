"""Post-hoc sensitivity analysis of the matched L1 button trials, using saved 30 Hz data."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

FPS = 30
REPLAN = 20
PRESS = 0.008
REST = 0.002
LIMIT = 0.018
RELEASE_FRAMES = 15
SEEDS = range(91201, 91221)
CHECKPOINTS = {
    'tuned': 'c4634412267f25d927757d97d9ad94a1870e36e14b086b6690333231b10bda7d',
    'base': '0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f',
}


def first_step(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) + 1 if len(indices) else None


def at_seconds(step):
    return None if step is None else round(step / FPS, 6)


def consecutive(mask):
    index = np.arange(len(mask))
    return index - np.maximum.accumulate(np.where(mask, -1, index))


def examine(raw, actor, domain, seed):
    stem = f'button_{domain}_{seed}_{actor}'
    row = json.loads((raw / f'{stem}.json').read_text())
    assert (row['task'], row['actor'], row['domain'], row['seed']) == ('button', actor, domain, seed)
    assert row['weight_sha256'] == CHECKPOINTS[actor]
    assert (row['fps'],row['frames'],row['replan']) == (FPS,300,REPLAN)
    assert row['trace'] == f'{stem}.npz'
    assert row['metric_columns'][0] == 'mechanism_q_m_or_rad'
    assert row['metric_columns'][4] == 'pad_contact'
    with np.load(raw / row['trace']) as trace:
        m = trace['metrics']
        assert m.shape == (300,7) and np.isfinite(m).all()
        # The moving button joint follows the 18 robot coordinates.
        assert trace['qpos'].shape == (300,19)
        np.testing.assert_allclose(trace['qpos'][:,-1], m[:,0], rtol=0, atol=1e-10)
    q = m[:,0]
    contact = m[:,4].astype(bool)
    pressed = contact & (q >= PRESS)
    at_rest = (~contact) & (np.abs(q) < REST)
    through_press = consecutive(pressed)
    terminal = int(consecutive(at_rest)[-1])
    longest = int(through_press.max())
    # A qualifying press must occur before the uninterrupted final return.
    # The two booleans require mutually exclusive contact states.
    response = consecutive(np.logical_or.accumulate(pressed) & at_rest)
    np.testing.assert_array_equal(response, m[:,6])
    passed = bool(longest >= 1 and terminal >= RELEASE_FRAMES)
    contact_peak = max(float(q[contact].max(initial=0)),0.0)
    assert np.isclose(contact_peak, row['max_contact_joint_value'], rtol=0, atol=1e-10)
    assert passed == row['success'] and response[-1] == row['end_streak_frames']
    onset = first_step(pressed)
    touch = first_step(contact)
    return dict(actor=actor,domain=domain,seed=seed,success=passed,
        solver_flagged=row['solver_flagged'],first_pad_step=touch,first_pad_s=at_seconds(touch),
        first_press_step=onset,first_press_s=at_seconds(onset),
        first_press_chunk=None if onset is None else (onset-1)//REPLAN+1,
        contact_in_chunk1=bool(contact[:REPLAN].any()),press_in_chunk1=bool(pressed[:REPLAN].any()),
        peak_during_contact_mm=round(1000*contact_peak,6),
        max_joint_mm=round(1000*float(q.max()),6),
        contact_over_soft_limit=bool(contact_peak>LIMIT),
        any_over_soft_limit=bool((q>LIMIT).any()),
        contact_frames_over_soft_limit=int(np.sum(contact & (q>LIMIT))),
        press_frames=int(pressed.sum()),max_contiguous_press_frames=longest,
        max_contiguous_press_s=round(longest/FPS,6),final_rest_frames=terminal,
        final_rest_s=round(terminal/FPS,6),final_rest_after_press_s=round(int(response[-1])/FPS,6),
        pass_0p1s=bool(longest>=3 and terminal>=RELEASE_FRAMES),
        pass_0p2s=bool(longest>=6 and terminal>=RELEASE_FRAMES),
        pass_4_samples=bool(longest>=4 and terminal>=RELEASE_FRAMES),
        pass_7_samples=bool(longest>=7 and terminal>=RELEASE_FRAMES))


def summarize(rows):
    successful = [r for r in rows if r['success']]
    def interval(key):
        z = [r[key] for r in successful]
        return [min(z), max(z)] if z else None
    def seeds(key):
        return [r['seed'] for r in successful if r[key]]
    return dict(n=len(rows),flagged=sum(r['solver_flagged'] for r in rows),
        counts={k:sum(r[k] for r in rows) for k in
            ('success','pass_0p1s','pass_0p2s','pass_4_samples','pass_7_samples')},
        success_seeds=[r['seed'] for r in successful],
        success_with_first_chunk_touch=seeds('contact_in_chunk1'),
        success_with_first_chunk_press=seeds('press_in_chunk1'),
        success_with_contact_peak_above_18mm=seeds('contact_over_soft_limit'),
        success_with_joint_above_18mm=seeds('any_over_soft_limit'),
        dropped_at_0p1s=[r['seed'] for r in successful if not r['pass_0p1s']],
        dropped_at_0p2s=[r['seed'] for r in successful if not r['pass_0p2s']],
        success_ranges={k:interval(k) for k in ('first_pad_s','first_press_s',
            'peak_during_contact_mm','max_contiguous_press_frames','final_rest_after_press_s')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path,help='Directory containing the matched raw JSON and NPZ files')
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    options = parser.parse_args()
    options.out.mkdir(exist_ok=True,parents=True)
    rows = []
    groups = {}
    for actor, domain in itertools.product(CHECKPOINTS, ('nominal','ood')):
        subset = [examine(options.raw, actor, domain, s) for s in SEEDS]
        groups[f'{actor}_{domain}'] = summarize(subset)
        rows.extend(subset)
    with (options.out/'trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result=dict(analysis='Exploratory post-hoc button sensitivity, recorded 30 Hz endpoints',
        nominal_mechanical_limit_mm=18,press_mm=8,return_abs_mm_strictly_below=2,
        release_frames=RELEASE_FRAMES,chunk_steps=REPLAN,checksums=CHECKPOINTS,groups=groups)
    (options.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for group, details in groups.items():
        print(group,details['n'],details['counts'])


if __name__=='__main__':
    main()
