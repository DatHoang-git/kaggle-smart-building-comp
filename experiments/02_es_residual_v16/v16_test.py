"""usage: v16_test.py MODE spec steps   MODE in: v6 | cell | cellzero | residual_py. Prints JSON (loss, time per get_action, action hash) and saves actions."""
import os, sys, json, time, types, hashlib
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, '.')
import numpy as np
import run_sweep as rs
from es_train_w import _gin, _split
ROOT = '/kaggle/input/competitions/neurips-2026-smart-buildings'

def load_cell(path='./submission_cell_v16.py'):
    import abc
    m = types.ModuleType('kaggle_evaluation'); s = types.ModuleType('kaggle_evaluation.smart_buildings_inference_server')
    class Policy(abc.ABC):
        def __init__(self, building_meta_data, action_spec): pass
        @abc.abstractmethod
        def get_action(self, obs): ...
    cap = {}
    class Srv:
        def __init__(self, cls): self.cls = cls
        def run(self, competition_data_folder=None): cap['cls'] = self.cls; cap['folder'] = competition_data_folder
    s.Policy = Policy; s.SmartBuildingsInferenceServer = Srv; m.smart_buildings_inference_server = s
    sys.modules['kaggle_evaluation'] = m; sys.modules['kaggle_evaluation.smart_buildings_inference_server'] = s
    ns = {'__name__': '__cell__'}
    exec(compile(open(path).read(), path, 'exec'), ns)
    return ns, cap['cls']

def main():
    mode, spec, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    scenario, start = _split(spec)
    ev = rs._load_evaluate(ROOT)
    d = rs.find_scenario_dir(ROOT, scenario)
    env = ev.load_hybrid_environment(_gin(d, start))
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, d)
    if mode == 'v6':
        from sb_knobs import KnobPolicy
        pol = KnobPolicy(meta, env.action_spec())
    elif mode in ('cell', 'cellzero', 'cellround'):
        ns, cls = load_cell()
        if mode == 'cellzero': ns['THETA'] = [0.0] * 91
        pol = cls(meta, env.action_spec())
    tr.reset(); obs = tr.last_obs
    acts, tt = [], 0.0; l2016 = None; mo = np.zeros(3)
    for _ in range(steps):
        t0 = time.perf_counter(); a = pol.get_action(obs); tt += time.perf_counter() - t0
        if hasattr(pol, 'last_out'): mo = np.maximum(mo, np.abs(pol.last_out))
        a = ev.validate_action(a, env.action_spec())
        acts.append(np.concatenate([a['continuous_action'], np.asarray(a['discrete_action'], float)]))
        obs, _, term, trunc, _ = tr.step(a)
        if len(acts) == 2016: l2016 = float(-np.mean(tr.rewards))
        if term or trunc: break
    loss = float(-np.mean(tr.rewards))
    acts = np.array(acts)
    tag = f"{mode}_{spec.replace('/','_').replace('@','_')}_{steps}"
    np.save(f'/tmp/v16_{tag}.npy', acts)
    print(json.dumps(dict(mode=mode, spec=spec, steps=len(acts), loss=loss, loss_2016=l2016, max_abs_out=mo.tolist(), sec_per_call=tt/len(acts), act_sha=hashlib.sha1(acts.tobytes()).hexdigest()[:12])), flush=True)
main()
