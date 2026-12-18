"""Measure potential rendering jitter. Only count image pairs that reproduce the stored hashes."""
from pathlib import Path
import argparse,sys,json,os
from itertools import combinations
from dataset import ROOT,read,write
from rollouts import Rollout,scene
from tasks import CAMERAS
import numpy as np
def test(which,n,out):
    report=[]
    for case in read(ROOT/which/'comparison.json')['audit']['observation_mismatches']:
        key=tuple(case[k] for k in ('task','domain','seed'))
        name='_'.join(map(str,key))
        folder=out/name
        folder.mkdir(exist_ok=True,parents=True)
        for i in range(n):
            w=Rollout(scene(*key))
            try:
                obs=w.observe()
                key_hash=w.hashes[0]
                path=folder/(key_hash+'.npz')
                if not path.exists():np.savez_compressed(path,**obs)
                if set(case['hashes'].values())<={p.stem for p in folder.glob('*.npz')}:break
            finally:w.renderer.close()
        pairs=[]
        for a,b in combinations(sorted(set(case['hashes'].values())),2):
            if not all((folder/(k+'.npz')).exists() for k in (a,b)):continue
            r,s=[np.load(folder/(k+'.npz')) for k in (a,b)]
            assert np.array_equal(r['state'],s['state'])
            delta=np.abs(np.stack([r[k].astype('i4')-s[k].astype('i4') for k in CAMERAS]))
            pairs.append(dict(key1=a,key2=b,pixels=int((delta.max(-1)>0).sum()),count=int(np.prod(delta.shape[:-1])),mean=float(delta.mean()),max=int(delta.max())))
        r=dict(scene=name,attempts=i+1,pairs=pairs,observed=len(list(folder.glob('*.npz'))),expected=len(set(case['hashes'].values())))
        report.append(r)
        print(name,r['observed'],[(a['pixels'],a['max']) for a in pairs],flush=True)
    write(out/(which+'.json'),report)
if __name__=='__main__':
    test(sys.argv[1],int(sys.argv[2]),ROOT/'reset_test')
