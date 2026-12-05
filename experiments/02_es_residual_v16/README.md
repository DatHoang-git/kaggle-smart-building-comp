# 02 — Lớp residual học bằng ES (V16)

## Động lực
Nếu knob tay không còn dư địa, thử học một hiệu chỉnh nhỏ cộng lên hành động của v6: $a = \text{clip}(a_{v6} + \alpha f_\theta(s))$ trên 3 nhóm hành động liên tục (nhiệt độ cấp, áp suất tĩnh cấp, nhiệt độ nước nóng). Thiết kế để an toàn: $\theta=0$ cho đúng hành động của v6 (bit-exact), nên học xấu nhất cũng không tệ hơn v6.

## Cấu hình
- $f_\theta$: MLP 7→8→3, tổng cộng **91 số** (`residual.py`).
- Huấn luyện: ES với lấy mẫu đối xứng và xếp hạng, có giữ cá thể tốt nhất (elitist). Fitness = trung bình loss(θ)/loss(v6) trên các kịch bản train, mỗi ứng viên mô phỏng thật (`es_train*.py`, chạy trên Kaggle qua `es_cell*.py`).
- Các cell: `es_cell.py` (Fairbanks+Atlanta), `_b` (chỉ Fairbanks, σ=0.2, lr 0.5), `_c` (σ=0.1, lr 0.5, seed 2), `_d` (elitist + tự kiểm 30 ngày), `_w` (huấn luyện trên các cửa sổ ngày làm việc lạnh thay vì 3 ngày đầu tháng 1 có ngày lễ; tự kiểm tháng 1 + tháng 2 + tòa giữ lại).
- Đầu ra nước nóng được tắt/hạn chế để không học cách "gian lận" hóa đơn boiler.
- Bản nộp: `build_submission_v16.py` → `submissions/submission_cell_v16.py` (θ nhúng sẵn, làm tròn 5 chữ số). Kiểm bit-exact và thời gian: `v16_test.py`.

## Kết quả
- Validation `fairbanks_4`, 8640 bước: loss 0.001163 → 0.001143 (khoảng −1.7%).
- Chi phí chạy thêm khoảng 4–5% thời gian.
- **Public leaderboard: 0.00998 so với v6 0.00994 — ngang nhau (thậm chí kém nhẹ).**

## Kết luận
Cải thiện trên validation không chuyển sang public. Giữ v6 làm bản nộp tốt nhất. Hướng này có thể thử lại với tập huấn luyện đa dạng hơn (tòa nhà sinh mới, khí hậu khác), nhưng cần chấp nhận rủi ro chỉ ngang v6.

## File
`residual.py` (ở `common/`), `es_train.py`, `es_train_d.py`, `es_train_w.py` (ở `common/`), `es_cell*.py`, `build_submission_v16.py`, `v16_test.py`.
