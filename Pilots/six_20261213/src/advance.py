"""Compute existing frozen-model controls during the last two GPU-2 training runs.

Optional. Run only on the spare device after GPU 3 finishes its specialists.
The main dispatch validates existing checkpoint hashes and skips complete batches.
"""
import os
from pathlib import Path
from dataset import ROOT
from rollouts import run,EXTRA
assert (ROOT/'fits/push/config.json').is_file()
assert (ROOT/'fits/drawer/config.json').is_file()
assert not (ROOT/'fits/multi/config.json').exists()
run('base',EXTRA,ROOT/'factors',0,1,stop_when=ROOT/'fits/multi/config.json')
