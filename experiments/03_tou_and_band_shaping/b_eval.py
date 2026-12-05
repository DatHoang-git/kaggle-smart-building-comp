"""usage: b_eval.py spec steps k=v ...   (mode=cool|heat, ws=6, we=10, depth=1.0) ; appends JSON line to ./b_out/results.jsonl"""
import os, sys, json, time
sys.path.insert(0, '.')
import numpy as np
import v19_eval
from b_policy import BandPolicy
from sb_knobs import KnobPolicy

def go(spec, steps, mode='cool', ws=6, we=10, depth=0., base=False):
    t0 = time.time()
    if base:
        res, acts, _ = v19_eval.run(spec, steps, cls=KnobPolicy)
    else:
        res, acts, _ = v19_eval.run(spec, steps, cls=BandPolicy, mode=mode, pre_hours=(ws, we), heat_hours=(ws, we), pre_depth=depth)
    return res, acts, time.time() - t0

if __name__ == '__main__':
    spec, steps = sys.argv[1], int(sys.argv[2])
    kw = {}
    for a in sys.argv[3:]:
        k, v = a.split('=')
        kw[k] = v if k == 'mode' else (v == 'True' if k == 'base' else float(v))
    res, acts, secs = go(spec, steps, **kw)
    os.makedirs('./b_out', exist_ok=True)
    line = json.dumps(dict(spec=spec, steps=steps, kw=kw, secs=secs, **res))
    print(line, flush=True)
    open('./b_out/results.jsonl', 'a').write(line + '\n')
