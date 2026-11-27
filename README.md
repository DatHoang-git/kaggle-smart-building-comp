# NeurIPS 2026 Smart Buildings Challenge (Round 2)

Kho lưu trữ tài liệu định hướng, khảo sát kỹ thuật, quyết định kiến trúc và mã nguồn phát triển giải pháp điều khiển HVAC đa tòa nhà (zero-shot / online adaptive control) cho cuộc thi Kaggle **NeurIPS 2026 Smart Buildings Challenge (Round 2)**.

> [!CAUTION]
> **Lưu ý bắt buộc cho cả nhóm về bản vá Round 2 (18/11/2026):**
> Simulator đã được cập nhật **PR #2** (cân bằng năng lượng bồn nước nóng thật) và **PR #3** (trộn khí hồi AHU theo lưu lượng khối khí), đồng thời **Leaderboard cũ đã bị xóa**.
> **Tuyệt đối không** sao chép các cơ chế *sawtooth setpoint* hoặc *saturated hot loop* từ các notebook Round 1 (`0.00618 - 0.00884`), vì các cơ chế đó khai thác lỗi kế toán bồn nước đã bị vá.

---

## Định hướng kiến trúc đã chốt: Hướng A (Physics-Informed Supervisory Residual RL trên nền Online RLS Physics-MPC)

Nhóm kết hợp ưu điểm của hai nhánh mạnh nhất hiện có để khắc phục nhược điểm của từng nhánh:

- **Tầng dưới (Base Solver - Online SysID + Physics-Inversion MPC):** Xuất phát từ codebase sạch, gọn (~430 dòng thuần NumPy) của [`survey/smart-buildings-causal-adaptive-hvac.ipynb`](./survey/smart-buildings-causal-adaptive-hvac.ipynb), bổ sung chọn lọc các thành phần vật lý sạch đã kiểm chứng (`FullRecircGrid`, `DemandTrackingWater` + `ObservedWaterCoast`, `Smoothstep`, mã hóa hướng lên `float32`). Tầng này đảm nhiệm nhận dạng trực tuyến động lực tòa nhà (Bounded Online RLS), bù trễ cảm biến 1 bước, thực thi ràng buộc cứng và tối ưu phân bổ cơ cấu chấp hành cục bộ.
- **Tầng trên (Supervisory Residual RL - Entity-Shared PPO):** Mạng nơ-ron chia sẻ trọng số theo thực thể (`ZoneNet / AHUNet / PlantNet`, khởi tạo lớp cuối bằng `0`) nhận **đặc trưng trạng thái vật lý do chính Online RLS chiết xuất** ($\hat{\theta}_t$, tốc độ trôi tự do, sai số dự báo nhân quả) để học **hiệu chỉnh có chặn các biến mục tiêu chiến lược đa bước** (dịch chuyển dải nhiệt mục tiêu $[T_{\text{lo}}, T_{\text{hi}}]$, trọng số đánh đổi chi phí động, lịch pre-conditioning / tích trữ nhiệt).
- **Nguyên tắc giao diện cứng:** Tầng RL **không bao giờ** ghi đè trực tiếp lên damper, van reheat hay công tắc bật/tắt AHU để tránh xung đột hai tầng (*control fighting*) và sự cố mất ổn định ở khí hậu cực lạnh (Fairbanks).

---

## Cấu trúc kho lưu trữ

| Đường dẫn | Mục đích |
| :--- | :--- |
| [`docs/PROJECT_CONTEXT.md`](./docs/PROJECT_CONTEXT.md) | Bối cảnh đầy đủ cho đồng đội: phát biểu bài toán (trừu tượng & cụ thể), giải phẫu hàm mất mát, kiến trúc Hướng A, giao thức validation và lộ trình thực thi theo từng pha. |
| [`docs/DECISIONS.md`](./docs/DECISIONS.md) | Nhật ký các quyết định kiến trúc (ADR-001 đến ADR-006): chọn gì, tại sao, loại phương án nào và điều kiện dừng (*kill criteria*). |
| [`SURVEY_REPORT.md`](./SURVEY_REPORT.md) | Báo cáo khảo sát toàn diện cuộc thi (Overview, Discussion, 15 bài báo thắng giải Round 1, 8 sơ đồ cây quyết định theo vấn đề, bảng kiểm toán 11 notebook công khai). |
| [`survey/`](./survey/) | 11 notebook công khai đã tải từ Kaggle phục vụ đối chiếu và kiểm toán. |

---

## Đọc nhanh cho đồng đội mới vào dự án

1. Đọc [`docs/DECISIONS.md`](./docs/DECISIONS.md) để nắm nhanh 6 quyết định đã chốt và danh sách những hướng đã bị loại bỏ.
2. Đọc [`docs/PROJECT_CONTEXT.md`](./docs/PROJECT_CONTEXT.md) để nắm rõ kiến trúc 2 tầng Hướng A, quy chuẩn validation (60+ tòa nhà sinh ngẫu nhiên, z-score, chốt đơn luồng) và phân công công việc theo 4 pha.
3. Tra cứu chi tiết công thức, thảo luận Kaggle và kiểm toán từng notebook trong [`SURVEY_REPORT.md`](./SURVEY_REPORT.md).

---

## Lộ trình thực thi trước mắt

- **Pha 0 - Môi trường & Baseline sạch Round 2:** Dựng `starter-kit` bản Round 2 (có PR #2, #3, #5), tách 2 mốc chuẩn sạch (`causal_adaptive` và `smooth_refined_recovery` đã cắt lớp sawtooth) và xây tập validation 30-60 tòa nhà sinh ngẫu nhiên cố định danh sách.
- **Pha 1 - Headroom Probe (Falsification Gate) & Nâng cấp tầng dưới:** Đo trần tiềm năng cải thiện của các đòn bẩy supervisory trên simulator Round 2 trước khi chạy PPO dài ngày; hoàn thiện bộ khung tầng dưới sạch.
- **Pha 2 - Tích hợp Supervisory Residual RL (Hướng A):** Cài đặt giao diện truyền trạng thái RLS sang mạng chia sẻ thực thể, huấn luyện PPO khởi tạo bằng `0` trên tập lớn tòa nhà sinh ngẫu nhiên.
- **Pha 3 - Ablation, Kiểm định độ vững & Nộp bài:** Đánh giá tách thành phần (`comfort / electricity / gas / carbon`), kiểm tra đuôi rủi ro ở Fairbanks và đóng gói submission tuân thủ giới hạn runtime $\le 9$ giờ.
