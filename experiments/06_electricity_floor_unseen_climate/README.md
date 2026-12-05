# 06 — Điện đã chạm sàn chưa? Khí hậu lạ có làm v6 hỏng không? (w3, w7, E-ELEC)

## Động lực
(1) Nếu điện của v6 còn dư (quạt, chiller chạy nhiều hơn mức vật lý cần) ở khí hậu nóng và tòa lớn thì có chỗ cải thiện lớn. (2) Tập ẩn có 5 trạm thời tiết mới; cần biết v6 có suy giảm ở khí hậu chưa thấy không.

## Cấu hình
- `e_run.py` + `e_an*.py` (E-ELEC): chạy v6 và ghi từng bước tách điện (quạt, chiller) và các đại lượng vật lý từng zone (đọc trạng thái simulator chỉ để ghi log); phân tích so với "sàn" tính theo nhu cầu tải từng bước.
- **w3** (`w3_run.py`, `w3_an*.py`, `w3_runall*.sh`): điện của v6 trên tòa lớn ở Phoenix (bắt đầu CN 2023-07-16 06:00, 864 bước, 1 seed): 0504, 0502 và `pid_water` làm đối chiếu; train tr1 để so.
- **w7** (`w7_*.py`): khí hậu chưa thấy, 2016 bước (7 ngày bắt đầu Chủ nhật 06:00): `mspcold` (tuần lạnh nhất Minneapolis, thật), `msphot` (tuần nóng nhất, thật), `marine` (**giả lập**: Atlanta nén, 10 °C trung bình, ẩm, biên độ nhỏ). Chỉ có **một** trạm lạ thật trong starter-kit (Minneapolis); simulator chỉ đọc nhiệt độ ngoài trời + hệ số đối lưu.

## Kết quả
- **w3**: (quạt + chiller)/sàn = **1.000** (ngày đủ, giờ 8–18, chế độ comfort, ban đêm) ở 0504 và 0502; v6 chọn nhiệt độ cấp 285 K (tối thiểu) và tuần hoàn 0.70 (trần cứng) ở mọi bước có tải, và đó cũng là tối ưu của lưới. Không có dư ≥ 5%. `pid_water` đắt hơn sàn 12–17% (ngoài giờ 35%).
- Loss lớn hơn ở tòa lớn vì mẫu số thưởng năng lượng = 80 kW × số AHU: điện/AHU tăng ×1.94 (0502) và ×2.42 (0504) so với tr1 trong khi điện/m² thấp hơn 10–12%.
- **w7**: ở Minneapolis tuần lạnh/nóng và `marine`: tỉ lệ loss v6/`pid_water` trong khoảng 0.04–0.26, in-band 95.7–98.0% (Fairbanks train: 74.9–79.3%). Không thấy suy giảm; một cờ cảnh báo kỹ thuật (`msphot` tr1 ×2.05 so tham chiếu) là do mẫu số `pid_water` nhỏ, loss tuyệt đối của v6 thấp hơn cả Phoenix. Hạn chế: 1 seed, 1 tuần, 2 tòa, cửa sổ bắt đầu CN với trạng thái lạnh, không có trạm nhiệt đới/sa mạc/biển thật.

## Kết luận
Điện ở hot/electric đã ở sàn cấu trúc (không còn hướng cải thiện từ điều khiển), và v6 không suy giảm rõ ở khí hậu lạ. Không có mục nào ở đây tạo cải tiến để nộp.

## File
`e_run.py`, `e_an*.py`, `w3_*`, `w7_*`; kết quả tóm tắt ở `results/{w3,w7}/`.
