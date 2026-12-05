# Cấu hình và mã dùng chung

## Mã

| File | Việc |
|---|---|
| `causal_base.py` | Code gốc của tác giả bộ điều khiển (v3, v4, v6), copy nguyên văn từ notebook công khai. **Không sửa.** |
| `sb_knobs.py` | `KnobPolicy`: v6 cộng các đòn bẩy. Để mặc định thì hành động giống hệt v6 (bit-exact). |
| `run_sweep.py` | Chạy nhiều cấu hình × nhiều kịch bản, tách 3 thành phần loss, so cặp với baseline. |
| `build_submission.py` | Gộp mọi thứ thành 1 cell để dán vào notebook Kaggle. |
| `v19_eval.py` | Harness chạy một lớp họ KnobPolicy trên một kịch bản, trả loss tách comfort/energy/carbon (có chế độ chẩn đoán đọc trạng thái simulator chỉ để ghi log; policy chỉ thấy `obs`). |
| `es_train_w.py` | Chiến lược tiến hóa (ES) có giữ cá thể tốt nhất, và các hàm tiện ích `_gin`, `_split` mà nhiều harness import. |
| `residual.py` | Lớp residual MLP 7→8→3 (91 tham số). `theta=0` ⇒ giống hệt v6. |

## Môi trường (Python 3.12)

```bash
git clone --depth 1 https://github.com/smart-buildings-2026/starter-kit.git   # simulator + 30 kịch bản
python3.12 -m venv venv && source venv/bin/activate
pip install numpy==2.0.2 numba==0.60.0 pandas==2.3.3 matplotlib==3.10.0 gymnasium==1.2.0 gin-config==0.5.0 \
  opencv-python-headless protobuf==5.29.5 pillow==11.3.0 pytz==2025.2 holidays==0.95 plotly==5.24.1 \
  seaborn==0.13.2 scipy==1.16.3 scikit-learn==1.6.1 pyyaml==6.0.3 absl-py==1.4.0 importlib_resources==7.1.0 \
  imageio==2.37.3 tqdm==4.67.3
```

Trên Kaggle: gắn cuộc thi vào notebook, tắt Internet. Các script tìm gốc dự án ở `/kaggle/input/competitions/neurips-2026-smart-buildings`; chạy máy riêng thì đặt `--root` (hoặc sửa `ROOT`) trỏ tới thư mục chứa `smart_buildings/`. Một số script sinh tòa nhà mới dùng `/tmp/sk_clone/starter-kit` làm gốc.

Tốc độ tham khảo (máy 2 nhân): khoảng 20 bước/giây mỗi tiến trình, một lần 8640 bước ≈ 7 phút (Fairbanks lâu hơn). Số liệu chạy ngắn (ví dụ 288 bước) chỉ để thử lỗi, không so được với 8640 bước.

## Tập kịch bản dùng chung (`run_sweep.py`)

- `screen`: `building_train_1/fairbanks_1` (rất lạnh), `building_train_8/atlanta_1` (ôn hòa), `building_train_7/phoenix_3` (nóng).
- `seven`: 7 kịch bản mở rộng để xác nhận ứng viên (xem `SCENARIO_SETS` trong `run_sweep.py`).
- Spec dạng `toa/thoi_tiet@YYYY-MM-DD` bắt đầu từ ngày đó lúc 06:00 (dùng để tránh 3 ngày đầu tháng 1 có ngày nghỉ).
- Hai thứ cần nhớ khi đọc kết quả: (1) Thứ Hai 2023-01-02 là **ngày lễ** trong simulator (0 người), v6 không biết; (2) khoảng 276 bước đầu mỗi lần chạy có thưởng bằng 0.

## Các đòn bẩy của v6 (`KnobPolicy`, bảng trong `sb_knobs.py`)

| Knob | Mặc định | Ý nghĩa |
|---|---|---|
| `gas_weight` | 0.30 | trọng số nhiệt từ gas trong hàm loss của tìm kiếm điểm vận hành |
| `water_target` | 345.0 | nhiệt độ nước nóng cấp [K] khi (gần đây) cần sưởi |
| `water_hold` | 864 | số bước giữ `water_target` sau lần cuối cần sưởi (864 = 3 ngày) |
| `water_cold` | 310.0 | nhiệt độ nước [K] khi hết thời gian giữ |
| `setback_frac` | None | cận dưới ngoài giờ: 0 → 274 K (hành vi v6), 1 → đáy cửa sổ eco |
| `prestart` | 1.0 | số giờ dốc điều hòa tuyến tính trước giờ bắt đầu buổi sáng |
| `arrival_lead` | 0.25 | số giờ (theo cỡ zone) của đoạn hồi phục cuối trước giờ bắt đầu |
| `early_hours` | 2.0 | cửa sổ sưởi sớm của v6 [giờ]; 0 là tắt |
| `early_thresh` | 6.0 | nhóm chỉ sưởi sớm nếu nhiệt độ trung bình thấp hơn comfort chừng này K |
| `margin` | 0.08 | đệm comfort [K] bên trong cửa sổ comfort |
| `reserve` | 0.5 | sai số dự báo gần đây nới đệm mạnh cỡ nào |
| `recovery` | 1.0 | >1: hồi phục zone ngoài dải nhẹ hơn (chia khoảng chênh) |
| `cold_clip` | 8.0 | v4: chặn độ trôi lạnh dự báo [K] |
| `size_power` | 0.5 | v4: số mũ co giãn đệm và thời gian dẫn theo cỡ zone |
| `rec_max` | 0.7 | trần phần tuần hoàn khí (0.7 = ít nhất 30% khí ngoài) |

## Hằng số cấu trúc của simulator đã kiểm chứng

- Trần tuần hoàn 0.7 (`air_handler.py`), không có damper khí ngoài riêng, không thu hồi nhiệt.
- Nhiệt độ cấp tối đa tại VAV 308.15 K; COP chiller hằng 3.5; damper tối thiểu 0.1; áp suất tĩnh ≥ 200 Pa.
- Tỉ lệ gas/nhiệt hữu ích = $(308.15 - T_{mix})/(308.15 - T_z)$, khoảng 1.9–2.3 ở Fairbanks.
- Mẫu số thưởng năng lượng = 80 kW × số AHU (điện) và 205 kW × số AHU (gas): **tòa lớn có nhiều zone/AHU hơn thì loss chuẩn hóa tăng** dù cường độ điện theo m² còn thấp hơn.
- Bộ sinh tòa nhà (`run_floor_generator.py`) có `DEFAULT_RANGES` rộng hơn tập train; tập ẩn rút từ cùng khoảng tham số này: 31–146 zone, 4–15 AHU, 9.9k–36k m² (train: 30–85 zone, 3–9 AHU, 3.1k–9.2k m²). Đây là lý do tỉ lệ public/local ≈ 1.4.
