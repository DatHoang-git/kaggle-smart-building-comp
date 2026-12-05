# 01 — Quét hằng số (knob) của v6

## Động lực
v6 có nhiều hằng số do tác giả đặt tay. Câu hỏi: đổi chúng (nhiệt độ nước, tốc độ hồi phục, đệm comfort, thời gian dẫn buổi sáng...) có giảm loss ổn định không? Nếu có một cấu hình tốt cho mọi kịch bản thì đó là cải tiến rẻ nhất.

## Cấu hình
- Mỗi đợt đổi **một nhóm knob**, chạy 30 ngày (8640 bước) trên Fairbanks_1 và Atlanta_1, so cặp với v6 mặc định. Chạy 3 ngày chỉ để dò, không dùng để kết luận.
- Baseline 30 ngày: Fairbanks_1 = 0.043357, Atlanta_1 = 0.004203.
- `knob_cell.py` (đợt 2: nước nóng, recovery, arx), `knob_cell_b.py` (margin, reserve), `knob_cell_c.py` (arrival_lead, size_power, cold_clip), `margin_cell.py` (margin âm), `run_scale.py`/`scale_cell.py` (ablation hệ số residual của chính sách PPO công khai, không train lại).

## Kết quả
Bảng đầy đủ (thay đổi % so với v6, dương = tệ hơn) nằm trong [`negative_results.md`](negative_results.md). Tóm tắt:

- `water_target` 315/325: Fairbanks +20% / +6%; chỉ Atlanta nhẹ lợi.
- `margin=0`: Fairbanks +0.65%, Atlanta +5.2%. Margin âm: "thảm họa" (phạt comfort ngoài dải dốc đứng).
- `recovery`, `arrival_lead`, `size_power`, `cold_clip`: hầu hết trong ±1%; ngoại lệ `recovery=2.5` làm Atlanta +4.2% và `cold_clip=4` làm Fairbanks +2.5%.
- Nhóm `prestart`: toàn nhiễu; tốt nhất `early_thresh=9` khoảng −0.5% trung bình.
- Ablation PPO: α = 1 gần tối ưu, α = 1.5 hỏng Fairbanks; v6 vẫn thắng PPO +10.6% / +15.7% / +34.8% tùy kịch bản.
- `rec_max` (3 ngày Fairbanks, chỉ là dấu hiệu): 0.8 → +11%, 0.85 → +21%, 1.0 → +128% (điện tăng ~13 lần); 0.7 của tác giả đã đúng chỗ.

## Kết luận
Chọn cấu hình tốt nhất cho **từng** kịch bản trong mọi knob đã thử chỉ đạt khoảng −0.5% trên tổng loss. Dấu của tác động phụ thuộc khí hậu (nước nóng giúp Atlanta, hại Fairbanks, mà Fairbanks quyết định điểm). Không đáng làm lớp "supervisor chỉnh knob".

## File
`knob_cell*.py`, `margin_cell.py`, `run_scale.py`, `scale_cell.py`, `negative_results.md`.
