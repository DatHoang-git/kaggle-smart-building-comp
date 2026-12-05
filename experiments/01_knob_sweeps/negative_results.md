# Thực nghiệm không cải tiến được v6 (kết quả âm)

Điểm = trung bình |reward| theo bước, thấp hơn là tốt hơn. Mọi mức % là thay đổi so với baseline v6, dương nghĩa là tệ hơn.
Baseline v6 (30 ngày, 8640 bước): Fairbanks_1 = 0.043357, Atlanta_1 = 0.004203.
Fairbanks chiếm khoảng 70% loss. Trong Fairbanks, comfort 0.00062, energy 0.01227, carbon 0.03047.
Ghi chú: các lần chạy 3 ngày chỉ dùng để dò, không đáng tin. Chỉ các bảng 30 ngày mới dùng để kết luận.

## Version 7 (knob A: nhiệt độ nước, recovery, arx), 30 ngày
| Cấu hình | Fairbanks | Atlanta |
|---|---|---|
| arx=True | +1.69% | −1.32% |
| combo (water 325 + recovery 1.5 + early_thresh 9) | +6.21% | −3.06% |
| recovery=1.5 | −0.20% | −0.41% |
| recovery=2.5 | −0.11% | +4.16% |
| water_target=315 | +20.08% | −0.62% |
| water_target=325 | +5.95% | −0.79% |

## Version 8 (knob B: margin, reserve), 30 ngày
| Cấu hình | Fairbanks | Atlanta |
|---|---|---|
| margin=0.04 | −0.03% | +0.82% |
| margin=0.0 | +0.65% | +5.22% |
| reserve=0.0 | +0.01% | +0.04% |
| reserve=0.25 | +0.01% | −0.03% |
| margin=0 + reserve=0.25 | +0.65% | +5.30% |

## Version 9 (knob C: arrival_lead, size_power, cold_clip), 30 ngày
| Cấu hình | Fairbanks | Atlanta |
|---|---|---|
| arrival_lead=0.0 | −0.02% | −0.37% |
| arrival_lead=0.5 | +0.21% | +0.86% |
| size_power=0.0 | +0.08% | +0.40% |
| size_power=1.0 | +0.04% | +0.19% |
| cold_clip=4 | +2.50% | −0.00% |
| cold_clip=12 | +0.00% | +0.00% |

## Các thực nghiệm khác
- **Nhóm prestart (Version 1):** toàn nhiễu. Tốt nhất là early_thresh=9 với −0.5% trung bình.
- **Margin âm:** thảm họa. Phạt comfort bên ngoài dải thoải mái dốc đứng, nên "đánh đổi comfort lấy năng lượng" không có lợi.
- **Ablation hệ số residual PPO (SCALE α):** RL tốt hơn luật của chính nó 8%, α=1 gần tối ưu, α=1.5 làm hỏng Fairbanks. v6 vẫn thắng RL +10.6% / +15.7% / +34.8% tùy kịch bản.
- **Trần tuần hoàn khí `rec_max` (chỉ 3 ngày Fairbanks, dấu hiệu):** 0.8 → +11.3%, 0.85 → +20.9%, 1.0 → +127.6% (điện tăng ~13 lần). 0.5 và 0.6 giống hệt baseline. Hằng số 0.7 của tác giả đã nằm đúng chỗ tốt.

## Kết luận từ các kết quả âm
- Chọn cấu hình tốt nhất cho từng kịch bản trong tất cả knob đã thử chỉ được khoảng −0.5% trên tổng loss tuyệt đối. Không còn dư địa ở mức knob nên một lớp supervisor chỉnh knob không đáng làm.
- Nước nóng và arx giúp khí hậu ôn hòa (Atlanta) nhưng hại Fairbanks, mà Fairbanks quyết định điểm. Dấu của tác động phụ thuộc khí hậu.
- Hướng tiếp theo là lớp residual học (ES) trên đầu ra của v6, với đầu ra nước nóng bị tắt để không học gian lận hóa đơn B1.
