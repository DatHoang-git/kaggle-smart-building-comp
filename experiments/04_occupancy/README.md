# 04 — Biết số người từng zone thì được bao nhiêu? Ước lượng được không?

## Động lực
Quan sát chỉ có **tổng số người của tòa**, không có số người từng zone. Nếu biết zone nào đang trống, v6 có thể thả (setback) zone đó và tiết kiệm năng lượng. Hai câu hỏi: (1) giá trị tối đa của thông tin này (cận oracle)? (2) có thể suy luận zone trống từ nhiệt độ + số đếm tổng không?

## Cấu hình
- **Oracle** (`o_oracle.py`): chế độ `rec` ghi lại số người *thật* từng zone (qua wrapper không làm đổi thứ tự gọi RNG); chế độ `oracle` đọc chính số đó, kể cả tương lai (chỉ để chẩn đoán), thả zone khi biết nó sẽ trống (tham số H=2 giờ, L=1 giờ). Chạy trên Fairbanks_1 và Atlanta_1 (30 ngày).
- **Ước lượng** (`y1_*.py`): bộ lọc Bayes theo zone dựa trên phần dư nhiệt của mô hình RLS, ràng buộc bởi số đếm tổng (thay đổi của tổng = số sự kiện đến/đi); noise scale robust, hiệu ứng mỗi zone học online bằng EM; có thêm bộ lọc hạt để so sánh.
- Quy tắc quyết định định trước: đạt khi (đến, top-1 ≥ 70%) và (báo trống nhầm ≤ 3%) và (bắt ≥ 30% số zone-bước thật sự trống trong 8–18h).
- Dữ liệu: 5 vết (Fairbanks_1 30 ngày, Atlanta_1 30 ngày, Atlanta_5/Phoenix_5/Singapore_8 mỗi cái 7 ngày; hai trong ba vết 7 ngày dùng chung một bản thực hiện occupancy).

## Kết quả
- Cận oracle: 3–10% tổng loss (Fairbanks_1: 3.95%).
- Mô hình người: mỗi người Bernoulli 1/36 mỗi bước; chỉ ngày thường; khoảng 40–50% bước thay đổi đếm có ≥ 2 sự kiện.
- Ước lượng: ràng buộc đếm giúp định vị sự kiện (top-1 đến 0.67 → 0.75; đi 0.82 → 0.90) và precision gấp 2–3 lần bộ dò ngưỡng độc lập. Nhưng gộp 5 vết: **bắt được 26% (< 30%) và báo trống nhầm 4.7% (> 3%)** ⇒ **REFUTE (sát ngưỡng)**. Chỉ Atlanta_1 và Phoenix_5 qua đủ ba tiêu chí.
- Nguyên nhân: (i) cấu trúc: trong 8–13h một zone chưa có người đến vẫn còn 1–2 người sắp đến, nên không bao giờ đạt xác suất trống > 0.9; (ii) quan sát trễ 2–3 bước; (iii) tín hiệu nhiễu: bước nhảy ~0.02–0.03 K so với nhiễu 0.003–0.006 K.
- Giá trị ước tính (tỉ lệ, **trước** khi trừ phạt comfort do thả nhầm): ≈ 1.8–2.0% loss ở Fairbanks_1, ≈ 0.5–0.7% ở Atlanta_1; toàn cục dưới ~1%.

## Kết luận
Không xây bộ điều khiển dựa trên ước lượng occupancy: trần ≈ 1% toàn cục trước rủi ro comfort. Đội khác cũng báo bộ ước lượng thua ở cả 30 kịch bản. Lưu ý giới hạn đo: chỉ 4 bản thực hiện occupancy độc lập, ba vết 7 ngày chỉ có 4 ngày để đánh giá.

## File
`o_*.py` (oracle + chẩn đoán), `y1_*.py` (bộ lọc, đánh giá, ước lượng giá trị); `results/verdict.txt` là bảng quyết định, `results/summary*.txt` là toàn bộ số liệu. Các `.npz` đầu vào (vết thật từng zone) không đưa lên; tạo lại bằng `o_oracle.py rec ...` và `e_run.py` (nhánh 06).
