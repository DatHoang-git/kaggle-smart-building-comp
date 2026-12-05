# V18: chan doan v6 tren CA 30 scenario huan luyen (khong doi controller). CPU, ~2 gio voi 4 loi.
# Moi scenario: 8640 buoc, tach ton that (thoai mai/nang luong/carbon), gas vs dien, theo gio, trong/ngoai gio co nguoi,
# cuoi tuan, 5 ngay te nhat; so voi pid_water. Ghi 1 dong JSON/scenario ngay khi xong (resume duoc).
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

SMOKE = False                      # True: 3 scenario x 288 buoc, 1 worker, ghi vao v18_smoke (de kiem tra nhanh)
SMOKE_SCENARIOS = ["building_train_1/fairbanks_1", "building_train_8/atlanta_1", "building_train_7/phoenix_3"]
STEPS = 288 if SMOKE else 8640
WORKERS = 1 if SMOKE else (os.cpu_count() or 2)
OUT = Path(os.environ.get("V18_OUT", "/kaggle/working/v18_smoke" if SMOKE else "/kaggle/working/v18"))
OUT.mkdir(parents=True, exist_ok=True)

ROOT = next(str(p) for p in (Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
                             Path("/kaggle/input/neurips-2026-smart-buildings")) if (p / "smart_buildings").is_dir())
_srcs = [Path(p) for p, d, f in os.walk("/kaggle/input") if "run_sweep.py" in f and "sb_knobs.py" in f]
SRC_DIR = _srcs[0] if _srcs else Path(os.environ.get("SB_SRC", os.getcwd()))
for f in ("causal_base.py", "sb_knobs.py", "run_sweep.py"):
    if (SRC_DIR / f).resolve() != (Path(os.getcwd()) / f).resolve():
        shutil.copy(SRC_DIR / f, f)
WORK = os.getcwd()                 # chdir cua run_sweep chi xay ra trong worker; moi duong dan ra deu tuyet doi

WORKER_PY = r'''
import os, sys, time
import numpy as np
sys.path.insert(0, os.environ["V18_WORK"])
_EV = {}


def run_one(args):
    """Chay v6 (KnobPolicy mac dinh, giong decompose.py) tren 1 scenario; tra ve dict thong ke (hoac {'error':...})."""
    root, scenario, steps, outdir = args
    t0 = time.time()
    try:
        import run_sweep as rs
        from sb_knobs import KnobPolicy
        if root not in _EV:
            _EV[root] = rs._load_evaluate(root)
        ev = _EV[root]
        d = rs.find_scenario_dir(root, scenario)
        env = ev.load_hybrid_environment(d / 'config.gin')
        tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = ev.create_building_meta_data(env, d)
        pol = KnobPolicy(meta, env.action_spec())
        tr.reset(); obs = tr.last_obs
        hours = []
        for _ in range(steps):
            act = ev.validate_action(pol.get_action(obs), env.action_spec())
            hours.append(pol._clock(np.asarray(obs, float)))
            obs, _, term, trunc, _ = tr.step(act)
            if term or trunc:
                break
        rc = tr.reward_components
        n = min(len(rc), len(hours))
        wp, we, wc = float(tr.productivity_weight), float(tr.energy_weight), float(tr.carbon_weight)
        tot = wp + we + wc
        g = lambda k: np.array([float(r[k]) for r in rc[:n]])
        comfort = -g('normalized_productivity_regret') * wp / tot
        energy = g('normalized_energy_cost') * we / tot
        carbon = g('normalized_carbon_emission') * wc / tot
        loss = -g('agent_reward')
        gas = g('natural_gas_energy_cost'); elec = g('electricity_energy_cost')
        occ = g('total_occupancy')
        ts = [r['timestamp'] for r in rc[:n]]
        hour = np.floor(np.asarray(hours[:n])).astype(int) % 24
        wkend = np.array([t.dayofweek >= 5 for t in ts])
        L = max(float(loss.sum()), 1e-12)
        G, E = float(gas.sum()), float(elec.sum())
        day = np.array([t.normalize() for t in ts])
        ud = sorted(set(day))
        dl = np.array([loss[day == u].mean() for u in ud])
        h = lambda lo, hi: float(loss[(hour >= lo) & (hour <= hi)].sum() / L)
        res = dict(
            scenario=scenario, steps=int(n), loss=float(loss.mean()),
            comfort=float(comfort.sum() / L), energy=float(energy.sum() / L), carbon=float(carbon.sum() / L),
            gas_usd_share=G / max(G + E, 1e-12), energy_usd=G + E,
            h4_7=h(4, 7), h8_18=h(8, 18), h_other=1.0 - h(4, 7) - h(8, 18),
            empty=float(loss[occ <= 0].sum() / L), weekend=float(loss[wkend].sum() / L),
            worst5_days=float(np.sort(dl)[-5:].sum() / max(dl.sum(), 1e-12)), n_days=len(ud),
            recon_err=float(np.abs(loss - (comfort + energy + carbon)).max()),
            secs=time.time() - t0)
        np.savez(os.path.join(outdir, scenario.replace('/', '_') + '.npz'), loss=loss.astype(np.float32),
                 hour=hour.astype(np.float32), occ=occ.astype(np.float32))
        return res
    except Exception as e:
        import traceback
        return dict(scenario=scenario, error=repr(e), tb=traceback.format_exc()[-600:], secs=time.time() - t0)
'''
Path(WORK, "v18_worker.py").write_text(WORKER_PY)
os.environ["V18_WORK"] = WORK
sys.path.insert(0, WORK)
import v18_worker

# ---- danh sach scenario + baseline ----
# baseline_returns.json nam trong starter-kit, KHONG co trong du lieu Kaggle -> nhung san pid_water (chi can cot nay)
BASE_JSON = r'''{"building_train_1/atlanta_2": {"pid_water": -208.20547078879645}, "building_train_1/denver_7": {"pid_water": -258.4793906195655}, "building_train_1/fairbanks_1": {"pid_water": -1828.9035575342423}, "building_train_1/phoenix_5": {"pid_water": -1153.7718883943899}, "building_train_1/singapore_8": {"pid_water": -243.23388407597668}, "building_train_2/atlanta_3": {"pid_water": -172.65914525010658}, "building_train_2/denver_8": {"pid_water": -343.6842219436385}, "building_train_2/fairbanks_2": {"pid_water": -689.567621762244}, "building_train_2/phoenix_6": {"pid_water": -611.9813639851012}, "building_train_2/singapore_1": {"pid_water": -220.97255796444597}, "building_train_4/atlanta_5": {"pid_water": -246.09202752732745}, "building_train_4/denver_2": {"pid_water": -470.91149244279586}, "building_train_4/fairbanks_4": {"pid_water": -272.8497261964967}, "building_train_4/phoenix_8": {"pid_water": -249.19310807158763}, "building_train_4/singapore_3": {"pid_water": -280.4680900068397}, "building_train_5/atlanta_6": {"pid_water": -235.9095256853475}, "building_train_5/denver_3": {"pid_water": -377.2483699281556}, "building_train_5/fairbanks_5": {"pid_water": -145.0307303881068}, "building_train_5/phoenix_1": {"pid_water": -287.2800934418565}, "building_train_5/singapore_4": {"pid_water": -937.5886547335988}, "building_train_7/atlanta_8": {"pid_water": -416.95834617485343}, "building_train_7/denver_5": {"pid_water": -311.7814880398123}, "building_train_7/fairbanks_7": {"pid_water": -464.1482945604612}, "building_train_7/phoenix_3": {"pid_water": -383.5615453256977}, "building_train_7/singapore_6": {"pid_water": -268.6022983860212}, "building_train_8/atlanta_1": {"pid_water": -280.38980270400134}, "building_train_8/denver_6": {"pid_water": -174.18797162599913}, "building_train_8/fairbanks_8": {"pid_water": -667.2827985863423}, "building_train_8/phoenix_4": {"pid_water": -1365.1872321021126}, "building_train_8/singapore_7": {"pid_water": -467.2933495677735}}'''
_bp = Path(ROOT) / "baseline_returns.json"
BASE = json.load(open(_bp)) if _bp.exists() else json.loads(BASE_JSON)
ALL = sorted(BASE)
SCEN = SMOKE_SCENARIOS if SMOKE else ALL
print(f"{len(ALL)} scenario trong baseline_returns.json; chay {len(SCEN)}; steps={STEPS}; workers={WORKERS}; out={OUT}", flush=True)
pidw = lambda s: abs(BASE[s]["pid_water"]) / 8640 if s in BASE else float("nan")
climate = lambda s: s.split("/")[1].split("_")[0]

RES = OUT / "results.jsonl"
done = {}
if RES.exists():
    for line in RES.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("steps") == STEPS:
                done[r["scenario"]] = r
todo = sorted([s for s in SCEN if s not in done], key=lambda s: -pidw(s) if s in BASE else 0)  # xau/lanh truoc
print(f"da co {len(done)} ket qua (resume), con {len(todo)} scenario", flush=True)

failed = {}
t_start = time.time()


def report(r):
    c = climate(r["scenario"])
    print(f"[{len(done)}/{len(SCEN)}] {r['scenario']:34s} v6 {r['loss']:.5f} pid_w {r['pid_water']:.5f} x{r['ratio']:.2f} | "
          f"c/e/k {100*r['comfort']:.0f}/{100*r['energy']:.0f}/{100*r['carbon']:.0f}% gas$ {100*r['gas_usd_share']:.0f}% "
          f"h4-7 {100*r['h4_7']:.0f}% h8-18 {100*r['h8_18']:.0f}% empty {100*r['empty']:.0f}% wkend {100*r['weekend']:.0f}% "
          f"w5d {100*r['worst5_days']:.0f}% | {r['secs']/60:.1f} min", flush=True)


if todo:
    with ProcessPoolExecutor(WORKERS) as pool:
        futs = {pool.submit(v18_worker.run_one, (ROOT, s, STEPS, str(OUT))): s for s in todo}
        for fu in as_completed(futs):
            s = futs[fu]
            try:
                r = fu.result()
            except Exception as e:
                r = dict(scenario=s, error=repr(e))
            if "error" in r:
                failed[s] = r["error"]
                print(f"LOI {s}: {r['error']}  {r.get('tb', '')[-300:]}", flush=True)
                continue
            r["pid_water"] = pidw(s)
            r["ratio"] = r["loss"] / r["pid_water"] if r["pid_water"] == r["pid_water"] and r["pid_water"] > 0 else float("nan")
            r["climate"] = climate(s)
            with open(RES, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            done[s] = r
            report(r)
print(f"\nxong chay sau {(time.time()-t_start)/60:.1f} min; loi: {len(failed)} {list(failed)}", flush=True)

# ---- bang tong hop ----
rows = sorted((done[s] for s in SCEN if s in done), key=lambda r: r["loss"])
if rows:
    print("\n=== TAT CA scenario, sap theo v6 loss ===")
    print(f"{'scenario':34s} {'climate':10s} {'v6':>8s} {'pid_w':>8s} {'v6/pidw':>8s} {'comf%':>6s} {'ener%':>6s} {'carb%':>6s} {'gas$%':>6s}")
    for r in rows:
        print(f"{r['scenario']:34s} {r['climate']:10s} {r['loss']:8.5f} {r['pid_water']:8.5f} {r['ratio']:8.2f} "
              f"{100*r['comfort']:6.1f} {100*r['energy']:6.1f} {100*r['carbon']:6.1f} {100*r['gas_usd_share']:6.1f}")
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "climate", "v6_loss", "pid_water_loss", "ratio", "comfort_pct", "energy_pct", "carbon_pct", "gas_usd_pct",
                    "h4_7_pct", "h8_18_pct", "other_h_pct", "empty_pct", "weekend_pct", "worst5days_pct", "steps"])
        for r in rows:
            w.writerow([r["scenario"], r["climate"], f"{r['loss']:.6f}", f"{r['pid_water']:.6f}", f"{r['ratio']:.4f}",
                        f"{100*r['comfort']:.2f}", f"{100*r['energy']:.2f}", f"{100*r['carbon']:.2f}", f"{100*r['gas_usd_share']:.2f}",
                        f"{100*r['h4_7']:.2f}", f"{100*r['h8_18']:.2f}", f"{100*r['h_other']:.2f}", f"{100*r['empty']:.2f}",
                        f"{100*r['weekend']:.2f}", f"{100*r['worst5_days']:.2f}", r["steps"]])
    tot = sum(r["loss"] for r in rows)
    print("\n=== THEO KHI HAU ===")
    print(f"{'climate':10s} {'n':>3s} {'mean v6':>9s} {'share of total':>15s} {'mean ratio':>11s}")
    for c in ("fairbanks", "phoenix", "singapore", "denver", "atlanta"):
        rc_ = [r for r in rows if r["climate"] == c]
        if rc_:
            rat = [r["ratio"] for r in rc_ if r["ratio"] == r["ratio"]]
            print(f"{c:10s} {len(rc_):3d} {np.mean([r['loss'] for r in rc_]):9.5f} {100*sum(r['loss'] for r in rc_)/tot:14.1f}% "
                  f"{(np.mean(rat) if rat else float('nan')):11.2f}")
    top5 = sorted((r["loss"] for r in rows), reverse=True)[:5]
    print(f"\nTRUNG BINH v6 loss tren {len(rows)} scenario: {tot/len(rows):.5f}  (thang diem leaderboard ~0.0099)")
    print(f"top 5 scenario chiem {100*sum(top5)/tot:.1f}% tong loss")
    print(f"file: {RES}  {OUT/'summary.csv'}  {OUT}/<scenario>.npz")
