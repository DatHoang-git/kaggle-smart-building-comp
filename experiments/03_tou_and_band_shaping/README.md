# 03 — Trọng số điện theo giờ (TOU) và dịch dải nhiệt (band shaping)

## Động lực
- **TOU**: giá điện và cường độ carbon lưới thay đổi theo giờ. Ý tưởng: nhân phần điện của hàm loss tìm kiếm một bước bằng "trọng số biên thực" của 1 J điện tại giờ đó (chuẩn hóa theo giá trung bình giờ làm việc), để v6 dồn tải điện sang giờ rẻ/sạch.
- **Band shaping**: hạ cận trên dải comfort vài giờ buổi sáng (làm lạnh trước, `mode=cool`) hoặc nâng cận dưới buổi chiều (sưởi trước, `mode=heat`), để tận dụng khối nhiệt khi điện rẻ hoặc thời tiết thuận lợi.

## Cấu hình
- `sb_tou.py`: `TouPolicy(KnobPolicy)`. `tou=False` ⇒ nhân đúng 1.0 (bit-exact v6). Trọng số biên theo công thức: năng lượng $w_e p(h)/(p(h) R_e + p_g R_g)$ và carbon $w_c c(h)/(c(h) R_e + c_g R_g)$; mẫu số chứa cùng giá/carbon của giờ h nên một phần bị triệt tiêu.
- `b_policy.py`: `BandPolicy(KnobPolicy)`, tham số `mode, pre_hours, pre_depth` (cận dịch tối đa `pre_depth` K, không bao giờ vượt `lo+0.3 K`/`hi−0.3 K`). `b_eval.py` chạy một cấu hình; `b_batch1.sh`, `b_batch2.sh` chạy cả loạt.
- Kịch bản: Phoenix_5 (nóng, điện đắt) và Singapore_8: 2016 bước; Atlanta_1 từ 2023-01-10: 864 bước (mùa sưởi).
- `clk_*.py`: kiểm tra đồng hồ suy từ quan sát có khớp thời gian simulator không (231/2016 bước không khớp nhãn thời gian của reward; cần biết khi dùng giờ trong ngày).

## Kết quả
- **TOU**: loss bằng đúng baseline đến chữ số cuối trên Phoenix_5 (0.012206) và Singapore_8 (0.006730) ⇒ không có tác dụng. Theo docstring `sb_tou.py`, trọng số biên chỉ dao động khoảng ±3% trong ngày; có lẽ quá nhỏ để đổi quyết định của tìm kiếm một bước (chưa kiểm tra riêng điều này).
- **Band shaping** (so với baseline v6, dương = tệ hơn). Comfort giảm gần như về 0 nhưng chi phí năng lượng tăng nhiều hơn:

| Kịch bản | Bước | Cấu hình | Loss | So baseline | Comfort | Energy |
|---|---|---|---|---|---|---|
| phoenix_5 | 2016 | baseline v6 | 0.012206 | – | 0.000090 | 0.009847 |
| phoenix_5 | 2016 | cool 6–10h, depth 1 K | 0.012433 | +1.86% | 0.000020 | 0.010095 |
| phoenix_5 | 2016 | cool 6–9h, depth 1 K | 0.012356 | +1.23% | 0.000018 | 0.010034 |
| phoenix_5 | 2016 | cool 7–11h, depth 1 K | 0.012500 | +2.40% | 0.000068 | 0.010104 |
| atlanta_1@01-10 | 864 | baseline v6 | 0.005385 | – | 0.000545 | 0.001468 |
| atlanta_1@01-10 | 864 | heat 12–16h, depth 1 K | 0.005721 | +6.24% | 0.000515 | 0.001565 |
| atlanta_1@01-10 | 864 | heat 11–15h, depth 1 K | 0.005766 | +7.07% | 0.000511 | 0.001584 |
| atlanta_1@01-10 | 864 | heat 12–16h, depth 0.5 K | 0.005517 | +2.45% | 0.000529 | 0.001507 |
| atlanta_1@01-10 | 864 | heat 11–15h, depth 0.5 K | 0.005535 | +2.80% | 0.000525 | 0.001516 |
| singapore_8 | 2016 | baseline v6 | 0.006730 | – | 0.000070 | 0.005360 |
| singapore_8 | 2016 | cool 6–9h, depth 1 K | 0.006801 | +1.05% | 0.000021 | 0.005462 |

## Kết luận
Cả hai hướng bị loại. Làm lạnh/sưởi trước tốn năng lượng hơn mức comfort tiết kiệm được (phạt comfort ở các kịch bản này vốn đã rất nhỏ).

## File
`sb_tou.py`, `tou_*.py`, `b_*.py`, `b_batch*.sh`, `clk_*.py`; kết quả thô nhỏ trong `results/`.
