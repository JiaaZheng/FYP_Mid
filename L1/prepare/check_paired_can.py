"""Exercise the same paired supervisor and the existing simulated arm drivers."""
from pathlib import Path
from unittest.mock import patch

from model import Model
from paired_can import Pair,SIDES
from server import Controller

root=Path(__file__).resolve().parent
model=Model(root/'robot-bimanual.urdf')
now=100.
with patch('time.monotonic',side_effect=lambda:now):
    pair=Pair({s:Controller(model,simulate=True) for s in SIDES})
    def action(cmd):
        pair.command(cmd,now)
    def run(seconds,ping=True):
        global now
        for _ in range(round(seconds/.05)):
            now+=.05
            if ping: action('ping')
            pair.tick(now,.05)
    action('pause')
    assert pair.state=='idle'
    action('connect')
    run(.3)
    action('pause')
    assert pair.state=='connected'
    assert not any(a.armed for a in pair.arms.values())
    action('acquire')
    initial={s:a.command[:] for s,a in pair.arms.items()}
    run(.25)
    assert all(a.command==initial[s] for s,a in pair.arms.items())
    action('raise')
    run(3)
    run(.8,ping=False)
    assert pair.state=='paused'
    stopped={s:a.command[:] for s,a in pair.arms.items()}
    run(1)
    assert all(a.command==stopped[s] for s,a in pair.arms.items())
    action('raise')
    run(73)
    assert pair.state=='holding',pair.status()
    print('simulated hardware endpoint J4', [round(a.feedback['q'][3],4) for a in pair.arms.values()])
    action('park')
    run(73)
    assert pair.state=='parked',pair.status()
    action('release-supported')
    run(4)
    action('pause')
    assert pair.state=='connected' and not any(a.armed for a in pair.arms.values())
    with patch.object(pair.arms['right'].driver,'enable',side_effect=RuntimeError('injected failure')):
        try: action('acquire')
        except RuntimeError: pass
    assert pair.state=='paused' and pair.arms['left'].armed and pair.arms['right'].fault
    print('PASS initial takeover, lease loss, return, supported release, partial-enable fault')
