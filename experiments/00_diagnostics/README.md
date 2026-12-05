# 00 — Chẩn đoán v6 (không đổi bộ điều khiển)

## Động lực
Trước khi thử cải tiến, cần biết loss của v6 nằm ở đâu: comfort, điện hay gas; ban ngày hay ban đêm; zone nào. Nếu loss phần lớn là năng lượng nằm sát sàng vật lý thì chỉnh knob vô ích.

## Cấu hình
- Chạy v6 mặc định (`KnobPolicy` không đổi tham số), 8640 bước.
- `decompose.py` / `decompose_cell.py`: tách loss từng bước thành comfort / energy / carbon, và chi phí năng lượng thành gas vs điện; thống kê theo giờ trong ngày, có người/không người, ngày thường/cuối tuần.
- `probe_error.py` / `probe_cell.py`: ghi sai số dự báo một bước $e = T_{\text{quan sát}} - T_{\text{dự báo}}$ theo từng zone và bước; xem sai số theo giờ, theo chế độ, theo zone.
- `v18_cell.py`: bản chạy cả 30 kịch bản train trên Kaggle (CPU), ghi 1 dòng JSON mỗi kịch bản (chạy lại được), so với `pid_water`.

## Kết quả chính
- Fairbanks chiếm khoảng 70% tổng loss. Với `fairbanks_1` (30 ngày): comfort 0.00062, energy 0.01227, carbon 0.03047, tổng 0.0434. Atlanta_1: 0.0042.
- Phần loss thuộc comfort chỉ 5–26% tùy tòa (đo thêm ở nhánh 05); phần còn lại là năng lượng/carbon, nhiều trong số đó đã chạm sàn cấu trúc (xem nhánh 06).
- Mô hình nhiệt RLS (đo ở các tòa của nhánh 05): sai số dự báo một bước median 0.002–0.003, lớn nhất 0.005–0.007 (K/bước).

## Kết luận
Không có "lỗi lớn" nào để sửa; mọi cải tiến còn lại phải đến từ chỗ nhỏ (dưới ~1–2% mỗi mục).

## File
`decompose*.py`, `probe_*.py`, `v18_cell.py`. Dữ liệu `.npz` sinh ra không đưa lên.
