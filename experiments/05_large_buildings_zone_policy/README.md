# 05 — Tòa nhà lớn và chính sách riêng cho zone lớn (w2, w4, w5, w6)

## Động lực
Tập ẩn có tòa nhà lớn hơn tập train (xem `common/README.md`). Trên các tòa lớn, v6 chạy ở Fairbanks cho thấy vài zone không đạt dải comfort. Giả thuyết: zone lớn/thiếu công suất cần thời gian dẫn buổi sáng riêng (hồi phục sớm hơn) hoặc nhiệt độ nước cao hơn. Nếu đúng thì đây là loại cải tiến có thể chuyển sang tập ẩn.

## Cấu hình
- **w2**: sinh các tòa lớn bằng bộ sinh của starter-kit (`w2_gen.py`, `w2_gen_train.py`): 0500 (120 zone/12 AHU), 0502 (45/5), 0504 (51/6), 0507 (68/7), cùng thời tiết Fairbanks_1 và Phoenix_5; so v6 với `pid_water`. `w2_worker.py` chạy một lần, `w2_agg.py` tổng hợp.
- **w4**: phân tích 0504 Fairbanks (zone thiếu công suất) và thử các biến thể: `early3/early4`, `arrival_lead=1`, `setback 0.5/1.0`, `water_target=350`, và `ZonePolicy` (`w4_policy.py`): mỗi zone có thời gian dẫn riêng $lead_i = \text{clip}(zs\_mass \cdot C_i \Delta T_i / Q^{ex}_i, 0, zs\_max)$ với $zs\_mass=10$, $zs\_max=6$ giờ.
- **w5**: kiểm tra giữ lại trên tập train (Fairbanks_1/2/8, Denver_6, Atlanta_1, Phoenix_5; tham số đã khóa trước: `zs_mass=10`, `zs_max=6`, `water_target=350`), 1 seed mỗi ô, so cặp với v6.
- **w6**: kiểm tra giữ lại trên tòa sinh mới: 0502, 0507, 0521 (mới), 0500; tiêu chí quyết định đăng ký trước.
- Các `*_chain*.sh` là các chuỗi chạy của từng đợt.

## Kết quả
- **w2**: loss chuẩn hóa tăng theo diện tích trên mỗi AHU (tương quan 0.98 ở Phoenix, 0.39 ở Fairbanks, n=7, không có nghĩa nhân quả). Phần loss tăng ở tòa lớn chủ yếu do chuẩn hóa theo số AHU (xem nhánh 06), không phải v6 chạy kém.
- **w4 (sửa w2)**: w2 ghép nhầm tên zone với diện tích nên kết luận "zone > 600 m² không đủ công suất sưởi" **sai** (đã rút lại): tương quan log diện tích – in-band = +0.03. Zone VAV_40 (543 m²) và VAV_6 (371 m²) thiếu công suất thật (tối đa ~17.6 kW ở nhiệt độ cấp tối ưu; tăng `water_target` lên 350 K chỉ +7% công suất). Các zone khác lỗi do điều khiển (hồi phục chậm sau đêm lạnh).
- w4 trên 0504 (cửa sổ 1728 bước, trong mẫu): `ZonePolicy` −5.87% (comfort −50%, energy +10.8%), `water350` −2.71%, kết hợp −7.31%. **Đây là khớp mẫu**: tối ưu trên chính tòa 0504.
- **w5 (giữ lại trên train)**: cả ba biến thể **REJECT**: `zs` +0.47% (trung bình Fairbanks; Fairbanks_1 +1.31%), `kw350` +0.32%, `zs350` +0.79%; không cái nào cải thiện đủ Fairbanks.
- **w6 (giữ lại trên tòa mới)**: kết hợp VC (`zs + water350`): 0502 −1.60%, 0507 −1.14%, 0521 −2.79%, nhưng **0500 (120 zone) +4.65%** (1008 bước; +1.34% ở 1728 bước) vượt ngưỡng định trước +1.5% ⇒ **REJECT**. Trung bình tòa mới (0502, 0507, 0521): −1.84%; thêm 0500: −0.22% đến −1.05% tùy cửa sổ.

## Kết luận
Cải thiện chỉ đến từ phần comfort, mà comfort chỉ chiếm 5–26% loss và đánh đổi 5–15% năng lượng/carbon; không chuyển ổn định sang tòa khác, nên loại. Zone thiếu công suất thật thì không có cách điều khiển nào cứu được trong giới hạn vật lý.

## File
`w2_*`, `w4_*` (có `w4_policy.py`), `w5_*`, `w6_*`; kết quả tóm tắt ở `results/{w2,w4,w5,w6}/`.
