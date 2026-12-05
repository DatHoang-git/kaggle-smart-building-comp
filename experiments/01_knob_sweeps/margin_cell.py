# Thi nghiem margin AM: cho nhiet do thap hon nguong thoai mai mot chut de doi lay nang luong.
# Can dataset First_Test (co causal_base.py, sb_knobs.py, run_sweep.py) lam Input.
import json, os, shutil, subprocess, sys
from pathlib import Path

CONFIGS = [("margin=-0.3", -0.3), ("margin=-0.6", -0.6), ("margin=-1.0", -1.0)]   # K duoi nguong comfort
SCENARIOS = "screen"      # fairbanks_1, atlanta_1, phoenix_3 (cung bo voi cac lan chay truoc)
STEPS = 8640
WORKERS = os.cpu_count() or 2
OUT = "/kaggle/working/margin_out"

ROOT = next(str(p) for p in (Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
                             Path("/kaggle/input/neurips-2026-smart-buildings")) if (p / "smart_buildings").is_dir())
SRC_DIR = next(Path(p) for p, d, f in os.walk("/kaggle/input") if "run_sweep.py" in f and "sb_knobs.py" in f)
for f in ("causal_base.py", "sb_knobs.py", "run_sweep.py"):
    shutil.copy(SRC_DIR / f, f)
Path("cfg.json").write_text(json.dumps([{"name": n, "params": {"margin": m}} for n, m in CONFIGS]))
subprocess.run(["rm", "-rf", OUT])


def run(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    p.wait()


run([sys.executable, "-u", "run_sweep.py", "run", "--root", ROOT, "--preset", "baseline", "--config-json", "cfg.json",
     "--scenarios", SCENARIOS, "--steps", str(STEPS), "--workers", str(WORKERS), "--out", OUT])
run([sys.executable, "run_sweep.py", "report", "--out", OUT])
