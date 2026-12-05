# NeurIPS 2026 Smart Buildings (HVAC) — các nhánh thử nghiệm

Repo này gom toàn bộ thử nghiệm của nhóm xung quanh bộ điều khiển **v6** (Causal Adaptive: lớp vật lý với mô hình nhiệt RLS có chặn theo từng zone + tìm kiếm một bước). Mục tiêu của mỗi thư mục: **nói rõ vì sao làm thí nghiệm đó, cấu hình đã dùng, kết quả, và kết luận**, để người mới vào đọc là nắm được mà không cần hỏi.

Chỉ điều khiển trung thực: nhóm không khai thác kẽ hở cách tính hóa đơn hay seed của simulator.

## Luật chấm điểm (tóm tắt)

- Mỗi kịch bản (tòa nhà × thời tiết) chạy 30 ngày = 8640 bước (5 phút/bước).
- Phần thưởng mỗi bước: $r_t = 0.6\,\text{comfort} + 0.2\,\text{energy cost} + 0.2\,\text{carbon}$ (cả ba là phạt nên đều dương khi tệ). Điểm kịch bản = trung bình $|r_t|$ trên 8640 bước. **Thấp hơn là tốt hơn.** Bảng xếp hạng lấy trung bình trên các kịch bản.
- Public leaderboard chỉ chấm một tập con xoay vòng (~1/3), phần còn lại dùng cho chấm cuối. Tập ẩn: 6 tòa nhà mới × 5 trạm thời tiết mới, sinh bằng cùng bộ sinh với tập train.
- Quan sát không có dự báo thời tiết, bức xạ, độ ẩm, hay số người từng zone; chỉ có tổng số người của cả tòa (trễ 2 bước).

Chi tiết cấu hình dùng chung: xem [`common/README.md`](common/README.md).

## Kết quả đã nộp (public leaderboard)

| Bản | Mô tả | Điểm public | Ghi chú |
|---|---|---|---|
| **v6** | Bộ điều khiển nền (knob mặc định) | **0.00994** | tốt nhất hiện tại |
| V16 | v6 + lớp residual học bằng ES (91 tham số) | 0.00998 | ngang v6, không cải thiện |

Cell nộp tương ứng nằm ở [`submissions/`](submissions/). Điểm local (train) của v6 khoảng 0.0069 trên 30 kịch bản; tỉ lệ public/local ≈ 1.4 xuất hiện ở mọi đội (thời tiết khó hơn và tòa nhà lớn hơn), nên đừng so thẳng điểm local với điểm public.

Ảnh chụp bảng xếp hạng gần đây: hạng ~467 ở 0.00994; hạng ~153 ở khoảng 0.00949. Muốn vào top 150 cần giảm khoảng 5%.

## Bản đồ thư mục

| Thư mục | Câu hỏi nó trả lời | Kết luận ngắn |
|---|---|---|
| [`experiments/00_diagnostics`](experiments/00_diagnostics) | Loss của v6 đến từ đâu? Mô hình nhiệt sai ở đâu? | Fairbanks ≈ 70% loss; comfort chỉ 5–26% loss |
| [`experiments/01_knob_sweeps`](experiments/01_knob_sweeps) | Chỉnh hằng số của v6 có giúp không? | Không: tốt nhất từng kịch bản chỉ ≈ −0.5% |
| [`experiments/02_es_residual_v16`](experiments/02_es_residual_v16) | Học lớp hiệu chỉnh nhỏ trên v6 bằng ES? | Ngang v6 (public 0.00998 vs 0.00994) |
| [`experiments/03_tou_and_band_shaping`](experiments/03_tou_and_band_shaping) | Trọng số điện theo giờ, dịch dải nhiệt để làm lạnh/sưởi trước? | Không có tác dụng / tệ hơn +1–7% |
| [`experiments/04_occupancy`](experiments/04_occupancy) | Biết số người từng zone thì được bao nhiêu? Ước lượng được không? | Cận oracle 3–10%; bộ ước lượng không đạt ngưỡng |
| [`experiments/05_large_buildings_zone_policy`](experiments/05_large_buildings_zone_policy) | Tòa lớn có zone thiếu công suất; chính sách riêng cho zone lớn? | Khớp train, không chuyển sang tòa mới → loại |
| [`experiments/06_electricity_floor_unseen_climate`](experiments/06_electricity_floor_unseen_climate) | Điện của v6 còn dư không? Khí hậu lạ có hỏng không? | Điện đã ở sàn cấu trúc; không hỏng ở khí hậu lạ |
| [`experiments/07_v20_variant_screen`](experiments/07_v20_variant_screen) | Sàng 30 kịch bản cho các biến thể nhỏ | **Cell đã viết, chưa có kết quả chạy** |
| [`research/`](research) | Ghi chú tìm hiểu tài liệu / code / bài toán tương tự | tham khảo |
| [`submissions/`](submissions) | Cell dán vào Kaggle để nộp | |
| [`notebook/`](notebook) | Notebook thí nghiệm gốc (không phải bản nộp) | |

## Những điều đã chắc chắn qua đo đạc

- Gas ở Fairbanks và điện ở Phoenix/tòa lớn của v6 **đã chạm sàn cấu trúc** của simulator (tỉ lệ 1.000 so với sàn). Phần còn lại để cải thiện chủ yếu ở comfort và ở sai lệch mô hình, vốn nhỏ.
- Hằng số trần tuần hoàn khí 0.7, nhiệt độ cấp tối đa 308.15 K, COP 3.5, damper tối thiểu 0.1 là giới hạn cứng của simulator, không phải tham số có thể chỉnh.
- Đánh đổi comfort lấy năng lượng không có lợi: phạt comfort ngoài dải dốc đứng.
- Các bộ điều khiển trung thực khác mà nhóm đọc được cũng tụm quanh 0.0096–0.0103; khoảng cách lớn tới đầu bảng được các đội khác gán cho kẽ hở tính hóa đơn, nhóm không theo hướng đó.

## Cách chạy lại

Các script được viết để chạy trong **một thư mục phẳng** (import trực tiếp `from sb_knobs import ...`). Dùng:

```bash
./make_workdir.sh experiments/05_large_buildings_zone_policy /tmp/work05
cd /tmp/work05 && python w5_run.py <scenario_dir> v0 2016 out.json
```

`make_workdir.sh` copy `common/*` và các file `.py/.sh` của nhánh vào một thư mục. Cần starter-kit của cuộc thi (xem `common/README.md`). Dữ liệu output thô của các lần chạy (~600 MB `.npz/.pkl`) **không** đưa lên repo; mỗi nhánh chỉ giữ bảng tóm tắt trong `results/`. Một số phân tích (nhánh 04) đọc output thô nên cần chạy lại bước ghi dữ liệu trước.
