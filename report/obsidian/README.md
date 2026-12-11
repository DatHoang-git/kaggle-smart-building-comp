# Snapshot tài liệu viết bài từ Obsidian

Ngày lưu: 12/12/2026. Obsidian là nguồn chỉnh sửa chính; thư mục này lưu bản sao để review bằng Git và chia sẻ cùng mã nguồn, kết quả thí nghiệm.

- `1_Notes/00_title_abstract.md` đến `09_references.md`: 10 mục bản thảo, giữ nguyên nội dung và trạng thái review.
- Các ghi chú còn lại trong `1_Notes/`: giáo trình nền tảng, cách hiểu bài toán, POMDP và mạch báo cáo.
- `3_Assets/`: hình ảnh và sơ đồ Excalidraw được các ghi chú tham chiếu, gồm cả tài nguyên nhúng trong sơ đồ.
- `.hinote/`: nhận xét của 4 mục và mapping tương ứng. Chỉ lưu metadata thuộc các mục đã xuất; giữ nguyên nhận xét.
- `project_context/`: bối cảnh và quyết định kỹ thuật riêng của dự án tại thời điểm snapshot. Một số mốc đồng bộ Git trong tài liệu là thông tin lịch sử.
- `manifest.json`: danh sách nguồn, đường dẫn bản sao và SHA-256 để kiểm tra tính toàn vẹn.

Các liên kết wiki dùng cấu trúc vault gốc. Để tiếp tục review trong Obsidian, chép các thư mục tương ứng vào vault có HiNote; snapshot không chứa cấu hình plugin cá nhân. Các nhãn môn học trong YAML chỉ là metadata phân loại.

## Tham chiếu hình chưa có file nguồn

Bản thảo hiện tham chiếu 5 hình chưa tìm thấy trong repo hoặc vault: `fig1_architecture.png`, `fig2a_thermal_id.png`, `fig2b_decoupled_sensing.png`, `fig2c_morning_recovery.png` (Method) và `fig3_diagnostics.png` (Results). Giữ nguyên các tham chiếu để tiếp tục hoàn thiện, không thay thế bằng hình khác.

Bản thảo tổng hợp và phụ lục hiện có nằm ở thư mục `report/` phía trên. Khi đồng bộ sang bản tổng hợp hoặc LaTeX, dùng bản review trong Obsidian và quyết định đã chốt để xử lý các khác biệt; snapshot này không tự hợp nhất nội dung.
