# Khung Báo Cáo Chi Tiết & Kế Hoạch Phân Công Nhóm (Report Blueprint)

Tài liệu này khóa chặt cấu trúc báo cáo cuối kỳ môn `INT3405E1` (chuẩn IEEE Transactions / ACL 2 cột, **~9 trang thân bài chính + 4-6 trang Phụ lục mở rộng**) và phân công viết cho 3 thành viên (Hoàng Đạt, Hữu Cảnh, Thanh Hùng). **Chưa soạn nội dung bài báo ngay** - các thành viên cần đọc trước [`docs/TEAMMATE_CONCEPT_GUIDE.md`](TEAMMATE_CONCEPT_GUIDE.md) để thống nhất khái niệm và ký hiệu trước khi viết.

---

## 1. Bốn Nguyên Tắc Bất Biến Của Báo Cáo

1. **Một đóng góp kiến trúc hợp nhất duy nhất (Single Unified Architectural Novelty - Direction B Clean 3-Pillar Architecture):**
   - **Kiến trúc Nhận dạng Chọn kênh - Conformal - Quan sát Kép Tách rời** trên nền bộ phân bổ cân bằng nhiệt dạng đóng (**0 tham số CMA-ES**):
     - *(A) Trụ 1A - Nhận dạng Chọn kênh & Online BMA:* **Joseph-Form Selective-Channel MAP-RLS** (khóa mặt nạ kênh kích thích + cửa sổ chuyển chế độ `6` bước, `0.0` trôi đêm và bất biến PSD) + Bộ lọc Kalman 2x2 + **Online Prequential BMA** trộn trong miền vật lý giải đánh đổi Bias-Variance phòng nhỏ/lớn.
     - *(B) Trụ 1B - Biên Bất định Phi tham số:* **Online Adaptive Conformal Margin (ACI)** bất đối xứng cập nhật riêng trên bước có người chưa nhả phòng + sàn phương sai BMA + bước nhảy phụ tải $70\text{ W}$ có hướng sáng/chiều.
     - *(C) Trụ 2 - Cảm nhận Biến ẩn Tách rời:* **Decoupled Dual-Observer** giữ nhánh vật lý cứng `m2_slow` độc lập (triệt tiêu State-Absorption / Innovation Masking) + **Kiểm định Ngày lễ Nhị thức Chính xác** (`[6, 36]`) + **Giải phóng phòng sát điểm gãy bậc hai $5.0\text{ K}$**.
     - *(D) Lớp tách riêng trong bảng Ablation:* **Attributed Physics Hygiene** (`H1` trọng số điện $2.20$, `H2` ngắt bước biên `18:55`, `H3` xả lạnh ban đêm có kiểm soát theo từng phòng).
2. **Đặt đúng vị trí cho nội dung phụ trợ & kết quả âm (Không tô vẽ thành novelty chính):**
   - *Saturation Trap, bác bỏ Nhiệt trễ ngoại sinh ($u_{t-1}$) & giới hạn Khởi động muộn:* Giữ làm **Section 7.1 (Error Analysis & Negative Findings)**; toàn bộ chi tiết thử nghiệm khởi động muộn đẩy xuống **Appendix C**.
   - *Giao thức Đánh giá Hai chân (Public LB + `OOD-12` + `Stress-6` + Đa seed hiện diện + Sàn nhiễu `A0`):* Là **Evaluation Protocol** ở Section 5, không gắn nhãn là đóng góp thuật toán mới.
3. **Ranh giới tuyệt đối giữa Thân bài và Phụ lục (Main Body vs Appendix Rule):**
   - **Thân bài chính** viết bằng văn phong học thuật trừu tượng, mạch lạc: **TUYỆT ĐỐI KHÔNG** đưa tên file (`.py`, `.ipynb`, `.csv`), tên script, cờ CLI, tên hàm nội bộ hay tên trường telemetry thô (`num_occupants`, `comfort_mode_now`, `building_0502`, `07_plus_p2_occ`...) vào thân bài. Thay bằng thuật ngữ tường minh (ví dụ: *tổng số người hiện diện toàn tòa nhà*, *cờ chế độ tiện nghi theo lịch*, *tòa nhà tổ hợp chưa từng thấy*, *kiến trúc đề xuất Dual-Observer BMA*).
   - **Phụ lục (Appendix)** lưu toàn bộ chi tiết triển khai kỹ thuật, siêu tham số, giải phẫu 23 hằng số CMA-ES, toàn bộ mạch tiến hóa trên nền `v6` (`H2`, `V27a`, `V30 OptStart`) và **Sổ Kết quả Âm** (`V16/V24 ES`, `V25` thả mềm, Plackett-Burman, `ret_flow`, `rls_ff`, `bias_res_clip`, nhánh tuân thủ `>= 277 K`).
4. **Quy chuẩn trung thực số liệu:** Lưu ý quan trọng trong bộ số liệu cũ (`NB4`), hàng `05_nmindui_base` chạy `occ=False` (không phải `nmindui_orig` `0.00953` chạy `occ=True`), do đó mức `-0.64%` cũ là so với `nmindui (no-occ)`, còn lợi ích ròng của Trụ 1 so với `nmindui_orig` là `-0.22%` đến `-0.34%`. Báo cáo chính thức phải sử dụng bộ số liệu đã hiệu chỉnh công bằng với `nmindui_orig (occ=True)` trên `OOD-12` + `A0` + Public LB thật (theo [`EXPERIMENT_DESIGN_2_3_DAYS.md`](EXPERIMENT_DESIGN_2_3_DAYS.md)).

---

## 2. Cấu Trúc Chi Tiết Từng Mục & Ngân Sách Trang (~9 Trang Thân Bài)

| Mục | Tiêu đề đề xuất | Ngân sách trang | Mục đích & Luận điểm cốt lõi | Bảng / Hình bắt buộc |
| :---: | :--- | :---: | :--- | :--- |
| **0** | **Title & Abstract** | 0.4 | Tóm tắt bài toán zero-shot HVAC sạch Round 2, 2 đánh đổi lý thuyết (Bias-Variance theo quy mô phòng & State-Absorption), 1 đóng góp kiến trúc hợp nhất (Scale-Adaptive BMA + Decoupled Dual-Observer), và kết quả định lượng hai chân (Public LB + OOD đa tòa nhà + đa seed). | Không |
| **1** | **Introduction** | 1.1 | (1) Bối cảnh khử carbon tòa nhà & bước ngoặt simulator sạch Round 2. (2) **4 thách thức cốt lõi C1-C4** (dịch chuyển đa môi trường zero-shot, quan sát một phần có trễ và biến ẩn, chi phí bất đối xứng bậc hai + nhiễu chuyển mạch, trần tính toán CPU $\le 10$ ms/bước). (3) Khoảng trống của RL/ES/RBC/CMA-ES. (4) Phát biểu rõ **1 đóng góp kiến trúc hợp nhất** kèm bằng chứng cơ chế. | **Fig. 1:** Sơ đồ tổng quan kiến trúc 3 tầng & vị trí Dual-Observer (2 cột). |
| **2** | **Problem Formulation & System Physics** | 1.0 | Mô hình hóa **Zero-Shot Multi-Entity Hybrid POMDP** tách thành 3 bài toán con khớp nối (System ID, Latent Context Inference, Constrained Dispatch); quy ước độ trễ cảm biến (nhiệt độ trễ 1 bước; tổng số người trễ 1 bước vật lý + 1 bước đồng bộ = 2 bước tổng); hàm thưởng `0.6/0.2/0.2` + vực phạt bậc hai $> 5\text{ K}$ + giải phẫu chi phí khí hậu & sàn vật lý thiết bị. | **Table 1:** Không gian trạng thái/hành động, ràng buộc vật lý cứng và giải phẫu chi phí theo khí hậu. |
| **3** | **Related Work (Problem-Driven Taxonomy)** | 0.9 | Phân loại theo **5 hướng tiếp cận (5 Paradigms)** giải quyết 3 tầng bài toán (không liệt kê paper rời rạc): (1) PI/RBC phản hồi; (2) Model-Free/Residual RL; (3) Black-Box Optimization / CMA-ES trên hằng số vật lý; (4) LP/Nonlinear MPC; (5) Online Grey-Box SysID + Physics-Inversion Dispatch. Kèm tiểu mục ngắn **Broader Literature Bridge** (~0.3-0.5 trang) nối các điểm nghẽn sang Amortized SysID, Active Sensing và Differentiable MPC với ranh giới phạm vi minh bạch. | **Table 2:** Ma trận 5 hướng tiếp cận x 3 tầng bài toán x chế độ thất bại trừu tượng. |
| **4** | **Method: Scale-Adaptive Decoupled Dual-Observer** | 2.2 | **Trọng tâm bài báo:**<br>- **4.1.** Nền tảng 3 tầng phân bổ cân bằng nhiệt dạng đóng.<br>- **4.2.** Mô hình 2 trạng thái MAP-RLS (5 tham số, điều chuẩn thích nghi diện tích, quên có điều kiện) + Bộ lọc Kalman 2x2 ước lượng khối nhiệt ẩn $T_m$.<br>- **4.3.** Online Prequential BMA (trộn đúng miền vật lý `g*tie`, `g*pull`) giải Bias-Variance phòng nhỏ/lớn.<br>- **4.4.** Hiện tượng State-Absorption (Innovation Masking) & Kiến trúc Decoupled Dual-Observer tách nhánh điều khiển khỏi nhánh cảm nhận 70 W. | **Fig. 2:** Sơ đồ luồng tín hiệu Decoupled Dual-Observer.<br>**Alg. 1:** Mã giả chu trình 1 bước (12-15 dòng). |
| **5** | **Experimental Setup (Two-Legged Evaluation)** | 0.8 | Trình bày Giao thức Đánh giá Hai chân: (1) **Public Leaderboard** để so sánh công bằng với cộng đồng; (2) **Bộ kiểm định OOD đa tòa nhà (`OOD-12`) + Đa seed hiện diện + Sàn nhiễu chuyển mạch `A0` (`0.01 Pa`)** kèm Bootstrap 95% CI, Sign Test và hiệu chuẩn thứ hạng Spearman 6 điểm. Liệt kê minh bạch nguồn gốc mọi baseline (kể cả phân tách 5 nhóm của `alifeofavibecoder`). | **Table 3:** Đặc tả giao thức 2 chân, sàn nhiễu `A0` và hiệu chuẩn thứ hạng Local-vs-LB. |
| **6** | **Main Results & Ablation Study** | 1.7 | - **6.1. Main Benchmark & Offline Calibration vs Online Adaptation:** Bảng đối chiếu hai chân (Public LB + `OOD-12`) giữa `nmindui_orig`, `alifeofavibecoder` (giải phẫu 5 nhóm), kiến trúc đề xuất và bản tổ hợp cộng tính.<br>- **6.2. Bias-Variance & Thang đối chứng BMA:** Đối chiếu `M2`, `M3_raw`, `M3_adapt`, `Static 50/50`, `Static ScalePrior`, `Hard Size-Switch` và `Online BMA` theo tam phân vị diện tích phòng + độ nhạy `rls_ridge`.<br>- **6.3. Xác thực Đa seed & Ma trận khớp nối State-Absorption:** Thang 4 tầng quan sát hiện diện (PI -> Xác suất mềm -> Kalman/BMA ghép cặp -> Dual-Observer tách rời) qua 3 seed độc lập (SNR, Precision, False-Release, Recall). | **Table 4:** Bảng kết quả chính (Public LB + `OOD-12`, phân rã Comfort/Energy/Carbon, 95% CI, `|z|` vs `A0`, ms/step).<br>**Table 5:** Thang so sánh BMA & RMSE theo cỡ phòng.<br>**Table 6:** Ma trận khớp nối 6 nhánh đa seed.<br>**Fig. 3:** Biểu đồ 2 panel (RMSE/trọng số theo cỡ phòng & SNR/False-Release). |
| **7** | **Error Analysis, Limitations & Conclusion** | 0.9 | - **7.1. Error Analysis (ngắn gọn, KHÔNG là novelty):** (i) *Saturation Trap & Reward Misalignment* (vì sao bão hòa công suất chặn cải thiện trên tòa cực lạnh và lập lịch sưởi sớm giảm 87.5% comfort nhưng tăng tổng loss); (ii) *Rủi ro quá khớp OOD của CMA-ES* (khóa cứng 44.75 phút ở miền `mild`).<br>- **7.2. Limitations & Future Work:** Bão hòa công suất, rủi ro luật sàn chống đông `< 277 K`, hướng mở nối lại Broader Literature.<br>- **7.3. Conclusion:** Tóm tắt thông điệp lõi. | **Fig. 4 (1 cột):** Biểu đồ Pareto Comfort vs Carbon/Total Loss minh họa Reward Misalignment. |
| **App.** | **Appendix (Phụ lục kỹ thuật mở rộng)** | 4-6 | - **App. A:** Chi tiết triển khai, ánh xạ không gian hành động, độ trễ telemetry và bảng siêu tham số đầy đủ.<br>- **App. B:** Kiểm toán 23 hằng số `RegimeHBD` (5 nhóm vật lý + chứng minh toán học khóa cứng 44.75 phút ở `mild`).<br>- **App. C:** Thuật toán lập lịch phục hồi 2 trạng thái bằng bisection (Pillar 3) & chẩn đoán độ trễ.<br>- **App. D:** Toàn bộ mạch tiến hóa trên nền `v6` (`H2`, `V27a`, `V30 OptStart`), kỷ luật bit-exact và **Sổ Kết quả Âm** (`V16/V24 ES`, `V25` thả mềm 15-20x, Plackett-Burman, `ret_flow`, `rls_ff`, `bias_res_clip`, nhánh tuân thủ `>= 277 K`).<br>- **App. E:** Kết quả từng kịch bản, mã băm seed `OOD-12` / `occ_sha` và đối chiếu mốc LB đầy đủ. | **Tables A1-A4:** Siêu tham số, 5 nhóm CMA-ES, Sổ Kết quả Âm, Chi tiết theo trạm/kịch bản. |

---

## 3. Phân Công Viết Bài & Đọc Chéo (3 Thành Viên)

| Thành viên | Mục phụ trách soạn thảo (Drafting) | Dữ liệu & Hình/Bảng | Đọc chéo (Cross-Review) |
| :--- | :--- | :--- | :--- |
| **Hoàng Đạt** *(Lead Kiến trúc & Lý thuyết)* | - Abstract & Section 1 (Introduction).<br>- Section 4.2, 4.3, 4.4 (MAP-RLS + Kalman 2x2, Online BMA, State-Absorption & Decoupled Dual-Observer).<br>- Section 6.2 & 6.3 (Bias-Variance + Multi-Seed Coupling).<br>- Section 7.2 & 7.3 (Limitations & Conclusion); Appendix A & B. | Xuất dữ liệu chuẩn hóa `NB5-NB7`, vẽ **Fig. 1, 2, 3** (vector SVG/PDF chuẩn IEEE), khóa **Table 4, 5, 6**. | Biên tập thống nhất toàn bài (Editorial Consistency, kiểm tra Main Body vs Appendix rule & Anti-Overclaim). |
| **Hữu Cảnh** *(Lead Thực nghiệm OOD, Negative Results & Error Analysis)* | - Section 5 (Two-Legged Evaluation Protocol, `A0`, thống kê Bootstrap/Sign/Spearman, bit-exact).<br>- Section 6.1 (Main Benchmark & Offline Calibration vs Online Adaptation narrative).<br>- Section 7.1 (Error Analysis: Saturation Trap, Reward Misalignment, Pareto contrast).<br>- Appendix C & D (Pillar 3 bisection, mạch `v6 -> V30` và **Sổ Kết quả Âm**). | Tổng hợp **Table 3, Table A3, Table A4**, vẽ **Fig. 4** (Pareto Comfort vs Carbon), kiểm chéo độ trễ `num_occupants` và số liệu `V21-V31`. | Phản biện **Section 4 (Method)** dưới góc nhìn độc giả mới để đảm bảo mạch toán rõ ràng, không nhảy bước. |
| **Thanh Hùng** *(Lead Bài toán, Vật lý hệ thống & Related Work)* | - Section 2 (Problem Formulation & System Physics: POMDP, ràng buộc cứng, hàm thưởng, giải phẫu chi phí).<br>- Section 3 (Related Work 5 Paradigms + Broader Literature Bridge).<br>- Section 4.1 (Nền tảng 3 tầng phân bổ dạng đóng).<br>- Appendix E (Mốc Public LB đầy đủ & chuẩn hóa BibTeX). | Hoàn thiện **Table 1, Table 2**, chuẩn hóa toàn bộ trích dẫn BibTeX (starter-kit, Shieh & Fu, ASHRAE G36, BMA, Kalman/RLS, Fault Detection / Innovation Masking). | Rà soát **Format & Hygiene** toàn thân bài (xóa tên file, biến code, lỗi chính tả, đồng nhất ký hiệu toán học). |

**Quy trình phối hợp 4 bước:**
1. *Bước 1:* Cả 3 đọc xong [`docs/TEAMMATE_CONCEPT_GUIDE.md`](TEAMMATE_CONCEPT_GUIDE.md) và thống nhất bảng ký hiệu toán học.
2. *Bước 2:* Soạn nháp bằng Markdown trên repo (dễ review bằng `git diff` và ghi chú) trong lúc hoàn tất bộ chạy thực nghiệm chốt.
3. *Bước 3:* Đọc chéo theo bảng trên + soát 100% **Checklist Anti-Overclaim & Hygiene** ở Mục 4.
4. *Bước 4:* Đồng bộ sang LaTeX 2 cột (IEEE/ACL), chèn hình vector PDF, tối ưu vị trí bảng/hình và kiểm duyệt PDF cuối.

---

## 4. Checklist Kiểm Duyệt Bắt Buộc (Anti-Overclaim & Hygiene)

### A. Anti-Overclaim Guardrails
- [ ] Ghi rõ nguồn công khai cho `v6` (MIT, `0.00994`), `nmindui_orig` (Apache-2.0, `0.00953`), bộ dò `StrictSense` (`nmindui` & port `V27a`), và `alifeofavibecoder` (fork Apache-2.0 `elreyleon` V10 = `nmindui` + CMA-ES 23 hằng số, `0.00946`) - không nhận vơ làm phát minh của nhóm.
- [ ] Khẳng định đúng **1 đóng góp kiến trúc chính** (Scale-Adaptive Online BMA + Decoupled Dual-Observer); đặt *Saturation Trap / Reward Misalignment* ở Error Analysis và *Two-Legged Evaluation* ở Experimental Setup.
- [ ] Báo cáo trung thực cả hai mặt (kể cả nếu `Static 50/50` gần BMA hoặc `RegimeHBD` an toàn/xung đột với BMA); không dùng so sánh `occ=False` cũ để thổi phồng delta.
- [ ] Thống nhất quy ước độ trễ toàn bài: nhiệt độ phòng trễ **1 hành động**; tổng số người trễ **1 bước simulator + 1 bước đệm phần mềm = 2 bước tổng**.

### B. Main Body Hygiene
- [ ] **0 tên file / script / notebook** trong thân bài chính (`pillars_policy.py`, `NB3`, `NB4`, `NB5`, `V27a`, `submit_...` chỉ nằm trong Phụ lục hoặc tài liệu nội bộ).
- [ ] **0 tên trường telemetry / hằng số code thô** trong thân bài (`num_occupants`, `comfort_mode_now`, `LEAD_HOURS_PER_K`, `building_0502`, `07_plus_p2_occ`... thay bằng ký hiệu toán học và tên khái niệm).
- [ ] **0 cờ CLI / chi tiết cấu hình máy** trong thân bài (`OMP_NUM_THREADS`, `SHA256`, `WORKERS=4` đẩy xuống Phụ lục).
- [ ] **0 dấu em-dash (dấu gạch ngang dài)** trong toàn bộ văn bản tiếng Việt.
