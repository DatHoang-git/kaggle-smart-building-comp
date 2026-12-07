# research_plan/ — kế hoạch Round 2 và công cụ thực nghiệm

| file | nội dung |
|---|---|
| [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md) | Kế hoạch đầy đủ: trạng thái 07/12, giải phẫu reward, 14 giả thuyết có EV/kill criteria, cây thực nghiệm, giao thức kiểm định, lịch đến 15/01, chiến lược 2 bài nộp cuối, hướng dài hạn |
| [`E0_occupancy_observability.md`](E0_occupancy_observability.md) | Thực nghiệm E0: hiện diện từng phòng có quan sát được không (kết quả: không → kill H5) |
| [`experiments.yaml`](experiments.yaml) | Registry thực nghiệm (ID, giả thuyết, cổng go/kill, phụ thuộc, nhật ký dự đoán LB) |
| `tools/paired_eval.py` | So sánh cặp hai policy từ cây kết quả của `smart_buildings.evaluate`: CI bootstrap, sign test, Δ theo trạm, phân rã comfort/energy/carbon, phán quyết cổng |
| `tools/make_pool.sh` | Sinh pool kiểm định `screen` / `stress` bằng generator chính thức |
| `tools/reward_economics.py` | Tỷ giá điểm: kW điện/gas theo giờ, giá 1 K comfort, bảng "luật cấp nhiệt khi lạnh" |
| `tools/probe_policy.py`, `tools/run_probe.py` | Bộ điều khiển dò + runner ghi quan sát và sự thật occupancy từng phòng (chỉ để chấm) |
| `tools/e0_detect.py`, `tools/e0_effort.py`, `tools/e0_eta.py` | Ba bộ ước lượng của E0 |
| `results/e0_summary.csv` | Số liệu E0 |

## Chạy

```bash
git clone https://github.com/smart-buildings-2026/starter-kit.git && cd starter-kit
uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install -e .   # numba 0.60 cần Python 3.12
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python ../research_plan/tools/reward_economics.py
python ../research_plan/tools/run_probe.py building_train_1/phoenix_5 2016 /tmp/phx.npz
python ../research_plan/tools/e0_effort.py /tmp/phx.npz

python -m smart_buildings.evaluate --policies pid pid_water --results-dir /tmp/run
python ../research_plan/tools/paired_eval.py --root /tmp/run --base pid --cand pid_water --expect-steps 8640
```
