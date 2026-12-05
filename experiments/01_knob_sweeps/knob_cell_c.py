# Dot 3C: hinh dang hoi phuc truoc gio lam (arrival_lead, size_power, cold_clip).
# Can dataset First_Test (co causal_base.py, sb_knobs.py, run_sweep.py) lam Input.
import json, os, shutil, subprocess, sys
from pathlib import Path

CONFIGS = [
    ("arrival_lead=0.0", {'arrival_lead': 0.0}),
    ("arrival_lead=0.5", {'arrival_lead': 0.5}),
    ("size_power=0.0", {'size_power': 0.0}),
    ("size_power=1.0", {'size_power': 1.0}),
    ("cold_clip=4", {'cold_clip': 4.0}),
    ("cold_clip=12", {'cold_clip': 12.0}),
]
SCENARIOS = "building_train_1/fairbanks_1,building_train_8/atlanta_1"   # Fairbanks quyet dinh ~70% loss
STEPS = 8640
WORKERS = os.cpu_count() or 2
OUT = "/kaggle/working/knob_out_c"

ROOT = next(str(p) for p in (Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
                             Path("/kaggle/input/neurips-2026-smart-buildings")) if (p / "smart_buildings").is_dir())
SRC_DIR = next(Path(p) for p, d, f in os.walk("/kaggle/input") if "run_sweep.py" in f and "sb_knobs.py" in f)
for f in ("causal_base.py", "sb_knobs.py", "run_sweep.py"):
    shutil.copy(SRC_DIR / f, f)
Path("cfg.json").write_text(json.dumps([{"name": n, "params": p} for n, p in CONFIGS]))
subprocess.run(["rm", "-rf", OUT])


def run(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    p.wait()


run([sys.executable, "-u", "run_sweep.py", "run", "--root", ROOT, "--preset", "baseline", "--config-json", "cfg.json",
     "--scenarios", SCENARIOS, "--steps", str(STEPS), "--workers", str(WORKERS), "--out", OUT])
run([sys.executable, "run_sweep.py", "report", "--out", OUT])
