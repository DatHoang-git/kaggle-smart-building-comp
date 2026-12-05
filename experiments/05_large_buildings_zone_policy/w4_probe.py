import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
ROOT = '/tmp/sk_clone/starter-kit'
sys.path.insert(0, ROOT); sys.path.insert(0, '.')
from pathlib import Path
d = Path('./w2_out/scen/building_0504/fairbanks_1')
os.chdir(ROOT)
from smart_buildings import evaluate as ev
env = ev.load_hybrid_environment(d / 'config.gin')
meta = ev.create_building_meta_data(env, d)
names = meta['observation_field_names']
print(len(names)); 
import re
print([n for n in names if 'VAV_6_' in n or n.startswith('ahs_') and 'AHU_1' in n or 'hws' in n][:60])
print([n for n in names if 'VAV' not in n][:80])
print({k:(v if not hasattr(v,'__len__') or len(str(v))<200 else '...') for k,v in meta.items() if k not in('observation_field_names','zone_map')})
tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
print([a for a in dir(tr) if not a.startswith('_')])
print([a for a in dir(env) if not a.startswith('_')][:80])
