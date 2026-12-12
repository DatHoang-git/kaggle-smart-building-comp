---
type: decisions
project: "[[projects/neurips-2026-smart-buildings/overview]]"
updated: 2026-12-12
---

# Decisions - NeurIPS 2026 Smart Buildings

## 1. Quy chuẩn làm việc & Nền tảng sạch Round 2
- **Chọn:** Tập trung toàn bộ tài liệu, kế hoạch, mã nguồn và thực nghiệm tại `/mnt/lamviec/PROJECTS/ML/` (`DatHoang-git/kaggle-smart-building-comp`). Chỉ sử dụng điều khiển hợp lệ vật lý trên simulator Round 2 (đã vá PR #2 cân bằng năng lượng bồn nước, PR #3 trộn khí hồi theo lưu lượng, PR #5 seed lỗi).
- **Từ chối:** Mọi cơ chế exploit Round 1 (`sawtooth` / `saturated hot loop`), khai thác seed occupancy (vi phạm luật, bị vô hiệu khi host chạy lại với seed mới), tra cứu thời tiết ngoài luật (H6, VOI ~0,01%), và truyền state chéo kịch bản (H7, đo được tệ hơn +1,5% và rủi ro luật).

## 2. Chốt nền thực nghiệm mới (`nmindui`) & Trọng tâm lõi vật lý (H3 + H4)
- **Chọn:** Hoãn/hạ ưu tiên **Hướng A (Supervisory Residual PPO trên nền `v6`)** cho mục tiêu LB ngắn hạn; nâng nền B0 từ `v6` lên **`nmindui`** (`HeatBalanceDispatchPolicy`) và tập trung vào:
  1. **P0 (Tuần 1 - Đã hoàn tất B0 & E2):** Chạy song song 2 nhánh `aggressive` (`nmindui_orig`, sàn tự do) và `compliant` (`nmindui_277`, sàn `>= 277 K`) để phòng hộ phán quyết luật thread `765646`.
  2. **P1 (Cược chính H3 + H4 - Đã qua cổng G3a & G4a):** Nhận dạng trực tuyến từng phòng **2 trạng thái** (không khí + khối nhiệt ẩn qua Kalman Filter 2x2 + Bounded RLS quên có điều kiện, kết hợp ưu thế của `nmindui` ở zone lớn) và **bộ lập lịch phục hồi năng lượng tối thiểu** (bisection theo luật cấp nhiệt khi lạnh, tối ưu tốc độ từ `66.39 ms/AHU` bằng cache/vector hóa).
- **Vì (bằng chứng thực nghiệm):**
  - Toàn bộ nhánh `01..06` và `V16` (ES residual 91 tham số, LB `0.00998` vs `v6` `0.00994`) đã chứng minh tinh chỉnh knob/residual trên `v6` gần như hết dư địa; trên LB chính thức, đội đã cải thiện từ `0.00994` lên **`0.00975`** (`ML-finale V27`).
  - Kết quả NB1 (`A+ ML here we go V3`) xác nhận `nmindui_orig` thắng `v6_base` **6/6 kịch bản 30 ngày** (`-1.90%` dScore, `-2.12%` mean, CI `[-3.04%, -1.44%]`, `p=0.0312`) và nhanh hơn ~1.7x (`3.51` vs `6.00 ms/st`).
- **Tạm rút khỏi danh sách KILL tuyệt đối (mở lại kiểm chứng H5):**
  - Chỉ giữ **KILL** cho suy luận hiện diện thụ động trên vòng lặp PI nhiễu (E0, AUC 0,48-0,59).
  - Mở lại kiểm chứng riêng cho bộ dò rời phòng dựa trên innovation mô hình nhiệt (`nmindui._sense()`, `RMSE_1 = 0.054 K`, cổng SNR) sau khi NB1 Stage 1 ghi nhận `nmindui_orig` (`occ=True`) thắng `nmindui_noocc` (`occ=False`) **11/11 kịch bản** (`-0.48%` dScore, `p=0.0010`); cần xác nhận trên 30 ngày + >= 2 seed occupancy trước khi chốt đưa vào bản nộp cuối.
- **Từ chối (đã chứng minh thất bại hoặc ROI thấp):**
  - TOU / dịch dải nhiệt (`03_tou_and_band_shaping`), chính sách riêng cho zone lớn (`05_large_buildings_zone_policy` - overfit 0504, fail trên tòa 0500), MPC/LP mỗi giờ (2,8 s/lần -> vượt trần 9h CPU), và chạy `experiments/07_v20_variant_screen/v20_cell.py` (tốn 4h CPU Kaggle chỉ kỳ vọng 0-0,5% trên `v6`).

## 3. Chốt câu chuyện nghiên cứu 4 phần & Dừng hẳn Hướng A (08/12/2026)
- **Bối cảnh rubric môn học (`INT3405E1`):** Điểm Leaderboard chỉ chiếm **`5/30`**, trong khi ~**`25/30`** điểm nằm ở mức độ hiểu bản chất bài toán, độ thuyết phục của hệ thống giả thuyết và trình bày khoa học.
- **Quyết định:**
  1. **Dừng hẳn Hướng A (Supervisory Residual PPO) và dừng micro-tuning public LB:** Với đặc thù POMDP đa chiều, nghẽn simulator CPU 97% và nguồn lực cá nhân (20 CPU / 15 GiB RAM), đốt tài nguyên vào RL/PPO có ROI rất thấp.
  2. **Đóng khung báo cáo thành câu chuyện nghiên cứu 4 phần (*Online Statistical Learning & Latent-State Inference under Cross-Building Distribution Shift*):**
     - *Phần 1 (Cấu trúc bài toán & Trần vật lý):* Giải phẫu mất mát 3:1 + phạt bậc hai không chặn trên, phân bố chi phí theo khí hậu/khung giờ, và bằng chứng chạm sàn điện làm mát (`ratio = 1.000`).
     - *Phần 2 (6 chế độ thất bại dưới Distribution Shift):* Chuỗi bác bỏ (`01..06`, `E0`) giải thích vì sao knob tuning, TOU, band shaping, ES residual (`V16` thắng local `-1.7%` nhưng trượt LB `0.00998`), và chuyên biệt hóa theo tòa lớn (`0504 -> 0500` sụp `+4.65%`) đều thất bại OOD.
     - *Phần 3 (3 trụ cột học thống kê & tối ưu vật lý):*
       - **Trụ 1 (`E3b`):** Học không gian trạng thái trực tuyến 2 trạng thái có điều chuẩn theo quy mô phòng (`Scale-Adaptive 2-State RLS + Kalman Filter` + `Online BMA` dung hòa đánh đổi Bias-Variance mà `NB2` vừa phát hiện giữa phòng nhỏ `M3` và phòng lớn `M2`).
       - **Trụ 2 (`H5`):** Giải mã thực nghiệm 3 bậc *Nghịch lý Khả năng Quan sát biến ẩn Occupancy* (`PI -> RLS+Bayes -> Heat-Balance+SNR`), kiểm chứng trên 30 ngày x 3 seed độc lập và đối chiếu trực tiếp phần dư Kalman vs `nmindui`.
       - **Trụ 3 (`E4b`):** Bộ lập lịch phục hồi năng lượng tối thiểu theo từng nhóm AHU (bisection trên mô hình 2 trạng thái, hàm mục tiêu gồm đủ comfort để tránh *Saturation Metric Trap*, độ trễ tích hợp `< 1 ms/bước`).
     - *Phần 4 (Minh bạch Baseline vs Đóng góp):* Phân tách rạch ròi `v6` / `nmindui` (nền sạch cộng đồng) với chuỗi bác bỏ, phân tích Bias-Variance, kiểm chứng đa seed và bảng Ablation tổng hợp OOD (`NB3` & `NB4`).

## 4. Phán quyết cổng mở vòng & vòng kín NB1-NB4 (cập nhật 09/12/2026)
- **NB1 (`A+ ML here we go V3`):** Hoàn tất Stage 1 (11 kịch bản x 7 ngày) + Stage 2 (6 kịch bản x 30 ngày) và tự xuất 2 cell nộp Kaggle (`submit_best_compliant.py -> nmindui_277`, `submit_best_aggressive.py -> nmindui_orig`). Bản submission V3 (`nmindui_orig`) **đã chấm xong đạt `0.00953` Public LB**; bản fork sạch `alifeofavibecoder-dd626e V1` **đạt `0.00946` Public LB**.
- **NB2 (`A+ ML here we go V4`, `40m 36s`):**
  - **Cổng G3a (H3) - PASS:** `M3_rls2_kalman` giảm RMSE 12 bước so với `M0_frozen_prior` đạt **`+91.8%`** ở phòng nhỏ (`0.2529` vs `3.0946 K`) và **`+90.7%`** ở phòng lớn (`0.1915` vs `2.0669 K`) với độ trễ `0.376 ms/st` (vượt ngưỡng `>= 30%`, thắng `M1_rls1_v6` `+32.1%` và `M2_hb_nmindui` `+12.4%`). Lưu ý: `M2_hb_nmindui` đạt RMSE 12 bước thấp hơn trên nhóm phòng lớn (`0.1416` vs `0.1915 K`) -> cần kiểm tra regularization/lai ghép trong **E3b**.
  - **Cổng G4a (H4) - GIỮ / KHÔNG KILL (bác bỏ auto-KILL của script):** 4/4 kịch bản lạnh khả thi (`miss <= 0.05 K`) đều vượt cổng `-0.5%` (`fairbanks_2` `-1.20% / -4.81%`, `denver_2` `-1.49% / -2.54%`, `atlanta_2` `-1.58% / -1.58%`, `minneapolis_1` `-0.97% / -2.19%`). Tín hiệu auto-KILL (`+12.54%`) do script chỉ cộng năng lượng+carbon trên `fairbanks_1` bão hòa công suất trong khi bỏ qua mức comfort được cứu (`miss` giảm từ `4.81 K` xuống `3.55 K`) -> giữ **E4b** và sửa metric đánh giá có tính comfort.
- **NB3 (`sb-nb3-pillar1-pillar2-closedloop` V1, `scriptVersionId=380070500`, `5h 15m 29s`) & NB4 (`sb-nb4-pillar3-unified-ablation` V1, `scriptVersionId=380070889`, `6h 33m 45s`) - Hoàn tất 09/12/2026:**
  - **Trụ 1 (`E3b` - GIỮ `Online BMA(M2,M3)`):** `p1_bma_2state` đạt 0 trận thua trên cả NB3 (`5W/2T/0L`, `-0.22%`, `CI [-0.35%, -0.09%]`) lẫn NB4 (`5W/1T/0L`, `-0.34%` vs `nmindui_base`, `CI [-0.39%, -0.11%]`, `4.86 ms/st`), tự tách trọng số theo diện tích phòng (`w3_small = 0.5078`, `w3_large = 0.4493`) và khắc phục cú nổ lỗi của RLS 2-trạng thái thô trên tòa mới `0502` (`0.0806 K -> 0.0274 K`).
  - **Trụ 2 (`E5_multiseed` - PASS + phát hiện State-Absorption Trade-off):** Trên 3 kịch bản x 3 seed occupancy độc lập (9 lượt), `nmindui_orig` (`M2` innovation) thắng **9/9 (`100.0%` precision, `0.0%` false-release trên 76,239 zone-step, `-0.40%` dScore, `p=0.0039`)**, còn Kalman innovation giảm gần nửa SNR (`8.43-10.12` vs `12.04-17.60`) và phát sinh `0.5-2.2%` false-release -> **quyết định tách rời observer** (dùng `BMA(M2,M3)` cho dự báo điều khiển, dùng innovation chậm `M2` cho phát hiện rời phòng).
  - **Trụ 3 (`E4b` - FAIL cổng tổng điểm/độ trễ vòng kín v1, KHÔNG đưa vào bản nộp LB):** `08_plus_p3_rec` cắt `87.5%` phạt comfort (`0.00014 -> 0.00002`) và cứu `+7.22 K` trên `0502/fairbanks_1`, nhưng sưởi quá sớm ở kịch bản lạnh cực đoan làm tổng điểm kém đi (`+0.33%` trên 6 kịch bản, `+8.86%` trên `0502`, độ trễ scheduler amortized `1.83-3.80 ms/st > 1.0 ms/st`) -> giữ làm phát hiện khoa học Pareto trong báo cáo, loại khỏi cấu hình nộp LB.
  - **Chốt cấu hình nội bộ thắng cổng (`E_ablation`):** **`07_plus_p2_occ`** (`nmindui + Pillar 1 Online BMA(M2,M3) + Pillar 2 M2-innovation OccSense`: `0.01550`, thắng **6/6** `-0.64%` vs `nmindui_base`, `-2.20%` vs `v6`, `CI [-0.98%, -0.56%]`, `4.86 ms/st`). *(Lưu ý không dùng `submit_nb4_best_aggressive.py` tự xuất từ NB4 vì file đó chọn nhầm `08_plus_p3_rec`.)*
  - **Hiệu chỉnh pool (`E1` sơ bộ):** Trên 5 controller có R2 LB trong NB4 Stage 1 (`pid_water`, `v16_es`, `v6`, `v27`, `nmindui`), pool 6 kịch bản 30 ngày đạt **Spearman `rho = 1.0000` (`p = 0.0000`)**.

## 5. Giao thức Validation & Cổng chấp nhận chuẩn (đồng bộ với `RESEARCH_PLAN.md §6.4`)
- **Chọn:** Mọi so sánh cặp chạy trên cùng máy/image, khóa đơn luồng (`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`), quy trình 2 tầng (sàng 7-14 ngày -> xác nhận 30 ngày, không so chéo độ dài).
- **Cổng chấp nhận thay đổi vòng kín:**
  1. Bootstrap 95% CI của $\Delta$ tương đối $< 0$ và $\Delta$ điểm $\le -0,3\%$;
  2. Không trạm nào tệ hơn $> 1\%$, không kịch bản stress nào tệ hơn $> 3\%$;
  3. Comfort không tăng $> 0,05\%$ điểm, min nhiệt độ phòng có người $\ge \text{band} - 1\text{ K}$;
  4. Tốc độ policy $\le 10\text{ ms/bước}$ (trần an toàn cho giới hạn 9 giờ CPU của 30 kịch bản).
- **Kỷ luật nộp LB:** Ghi trước dự đoán local trước mỗi lần nộp; giữ 2 bài nộp cuối phòng hộ luật (nếu đến 10/01 chưa có phán quyết cho phép sàn thấp thì cả 2 bài cuối đều tuân thủ $\ge 277\text{ K}$).

## 6. Hợp nhất mạch `V21-V31` của đồng đội & Định vị Tính độc đáo / Chống Overclaim (09/12/2026)
- **Hợp nhất 2 mạch (`ADR-008`):** Hợp nhất toàn bộ nhánh `v6 -> V21-V31` của Nguyễn Hữu Cảnh ([`update_since_1205.zip`](../../../PROJECTS/ML/update_since_1205.zip), commit `cc688ae`) với mạch `nmindui -> 3 Trụ cột (NB1-NB4)` vào một câu chuyện 4 phần duy nhất:
  - `V25 OccTracker` (precision `0.94` -> `+3.31%` / LB `0.01036`) khép kín **Thang 4 tầng Quan sát Occupancy** (`E0` PI `AUC 0.48-0.59` -> `V25` soft occ -> `P2 Kalman` State-Absorption SNR giảm nửa -> `M2 StrictSense` `100%` precision qua 9/9 multi-seed).
  - `V30 OptStart` (`-0.831%` held-out, hy sinh nhẹ comfort `+0.59/+1.38 pp` lấy carbon) làm đối chứng trực diện cho **Pareto Comfort Rescue / Reward Misalignment** của Pillar 3 v1 (`-87.5%` comfort nhưng `+0.33%` tổng điểm).
  - Sổ kết quả âm bit-exact (`V21`, `V24 ES`, `ret_flow`, `Plackett-Burman`, `rls_ff`, `bias_res_clip`, `os_min_obs=0`) bổ sung bằng chứng định lượng cho Phần 2 (Distribution Shift & Cạn dư địa trên nền cũ).
- **Quy chuẩn Anti-Overclaim (Kiểm toán nguồn gốc vs Đóng góp gốc):**
  - **Không nhận là phát minh mới:** Xương sống 1-step physics inversion (`v6`, `nmindui`), `alifeofavibecoder` (`0.00946` = `nmindui` nguyên bản + CMA-ES tuning 23 hằng số với 4 tham số `LEAD_*` tách tại `-16 °C`), cơ chế `StrictSense` (`nmindui` / `V27a`), `H2` (`V22-V23`), và `V30 OptStart` (~85% trùng cấu trúc `ApexCrownPolicy` + selection bias `os_min_obs=20`).
  - **4 đóng góp thật sự độc đáo giữ làm trụ cột báo cáo:** (1) Chẩn đoán Bias-Variance theo quy mô phòng + Scale-Adaptive MAP-RLS 2 trạng thái + **Online Prequential BMA** (`0` trận thua OOD); (2) Phát hiện **State-Absorption Trade-off** + **Thang 4 tầng Occupancy** + **Decoupled Dual-Observer** đa seed; (3) Phát hiện **Saturation Metric Trap** & **Pareto Comfort/Reward Misalignment**; (4) Bộ kiểm định OOD 8 dòng (`Spearman rho = 1.0000` trên 5 mốc R2 LB) + kỷ luật negative-result bit-exact.
- **Chuẩn hóa kỹ thuật đã khóa:** (i) Quy ước trễ `num_occupants` = 1 bước trễ simulator (`E0`) + 1 bước đệm phần mềm (`N(c-1) - N(c-2)`) = 2 bước tổng từ sự kiện rời phòng thật; (ii) Lỗi Cell 7 NB4 lọc `min_occ_margin_k >= -1.0` làm `cand_aggr` rỗng nên rơi về `"08_plus_p3_rec"` -> cấm nộp `submit_nb4_best_aggressive.py`.

## 7. Quy chuẩn viết bài báo NeurIPS & Quy trình review Obsidian (10/12/2026)
- **Chọn (khóa chung cho toàn bộ các thread viết báo cáo):**
  1. **Định dạng & cấu trúc chuẩn NeurIPS theo từng module cải tiến (khóa thứ tự `1. Introduction -> 2. Related Work -> 3. Problem Formulation -> 4. Method -> 5. Experimental Setup -> 6. Results -> 7. Error Analysis, Limitations, and Conclusion -> Appendices A-C`):** Bỏ hoàn toàn thuật ngữ "trụ cột" (`pillar`); trình bày kiến trúc theo kiểu `zoom-out` (sơ đồ tổng quan trên mô hình nền) -> `zoom-in` từng module cải tiến. Giữ Section 1 gọn (chỉ tóm các hướng cũ trong 2 câu khái quát), để phần khảo sát sâu và chỉ rõ mô hình nền kế thừa cho Section 2 (viết bằng ngôn ngữ tự nhiên trước khi định nghĩa ký hiệu ở Section 3). Kết quả thử sai, khám phá phụ và các giả thuyết bị bác bỏ đẩy toàn bộ xuống Phụ lục (`Appendix A`: Khám phá bài toán, `Appendix B`: Nhật ký thử sai liên kết từ A, `Appendix C`: Siêu tham số & bảng từng tòa nhà).
  2. **Ranh giới đóng góp của Direction B v3 theo ADR-009.** C1 nhận dạng nhiệt theo từng vùng, kết hợp mô hình và hiệu chỉnh biên tiện nghi. C2 tách bộ quan sát phát hiện rời phòng khỏi bộ ước lượng điều khiển. C3 lập lịch sưởi theo AHU có xét quán tính bồn nước và thời điểm người đến bất định. Mô hình một trạng thái, quy tắc ghép biến động số người với phần dư nhiệt và bộ điều phối cân bằng nhiệt là phần kế thừa. Các tinh chỉnh vật lý và bộ kiểm định được báo cáo riêng.
  3. **Kỷ luật văn phong & lập luận NeurIPS (lưu đầy đủ tại `/mnt/lamviec/PROJECTS/ML/docs/PAPER_WRITING_RULES.md`):** Viết đoạn văn xuôi học thuật sáng rõ, đơn giản, không dùng từ "đao to búa lớn" (cấm gạch đầu dòng/bullet list AI-slop trong phần tự sự và cấm bảng tóm tắt kiểu AI như `Property | Value | Consequence`); dùng tư duy *"So what?"* đúng mục và **tuyệt đối không lặp lại ý đã nói ở mục trước**; phân biệt rõ đặc tả mục tiêu bài toán với thách thức kỹ thuật; đánh giá chính xác điểm yếu của các hướng cũ (kể cả phân bố OOD của RL và CMA-ES); nối 1-đối-1 từ Gap sang Giải pháp; **cấm tuyệt đối khái niệm mồ côi / con số mồ côi**; **tách bạch tuyệt đối trạng thái vốn có của simulator với biến do mô hình tự định nghĩa** (ví dụ không đưa $T_{m,z,t}$ vào Problem Formulation, thay bằng phân bố nhiệt 2D thực tế của simulator); giữ Problem Formulation thật súc tích đúng chức năng quy ước ký hiệu/đầu vào/đầu ra/hàm mục tiêu; và giữ `[PLACEHOLDER]` cho phần kết quả ở Introduction khi Section 6 chưa khóa xong (Abstract viết sau cùng).
  4. **Quy trình bình duyệt Obsidian + HiNote & Cổng Sub-agent phản biện:** Các file từng mục đặt phẳng trực tiếp trong `/mnt/lamviec/keepskyclear.Obsidian/1_Notes/` (không lồng thư mục con), gắn sẵn YAML property `subject: "[[Class. Học máy + Machine learning|ML]]"` và `project: "[[Kaggle Contest - Smart Buildings Competition]]"`, đọc nhận xét từ `.hinote/highlights/`, highlight phần đã sửa trong Obsidian và giữ nguyên nhận xét HiNote. Chỉ dọn dấu review và nhận xét của vòng đó khi Lead xác nhận đã chốt. Trước khi gửi bản nháp mới/bản sửa lớn cho Lead, **bắt buộc dùng sub-agent phản biện độc lập** rà sạch lỗi theo toàn bộ quy chuẩn (bao gồm giữ câu ngắn dưới 30 từ và mạch Related Work tuyến tính *Cách hoạt động -> Điểm mạnh -> Khuyết điểm*).

  5. **Hình minh họa cho paper NeurIPS.** Dùng Academic Diagram và FigGenie để dựng hình vector có thể sửa từng thành phần. Duyệt bố cục trước khi vẽ. Hình Introduction ghép ba thách thức với C1, C2, C3. Hình Method giữ đúng thứ tự ba cột đó, làm rõ phần kế thừa và đường truyền mô hình từ C1 sang C3, độc lập với bộ quan sát của C2. Mỗi hình giải thích một ý, giữ màu nhất quán cho cùng vai trò, căn các khối tương ứng khi so sánh với baseline và phân biệt phần kế thừa với phần mới. Ưu tiên nguồn SVG hoặc draw.io để sửa chính xác nhãn và liên kết. Đối chiếu từng mũi tên với thuật toán, kiểm tra PDF ở chiều rộng bản in và dùng PNG cho vòng review Obsidian.

## 8. Khóa cứng Kiến trúc Direction B v3 (`0.00920` Public LB, 0 CMA-ES) & Dừng tuning `v4` (`ADR-009`, 11/12/2026)
- **Chọn (khóa cứng code & số liệu báo cáo):**
  1. **Mốc chốt cuối `Direction B Sub #3` (`25_dirb_v3_combo`, 0 CMA-ES):** `L1-Fix` Joseph Selective-Channel MAP-RLS + Online Softmax BMA + `L1b` Online ACI/70W + `L2` Decoupled High-Pass Shadow `m2_slow` ($\alpha=0.80$) / Binomial / `5.0 K` + `L3a_v3_fixed` (`C_0=30000`, PR #2 tank inertia, vá fallback mát bit-exact) + lớp Hygiene tách riêng (`H1/H2/H3`).
  2. **Kết quả xác thực 100% đồng bộ SHA-256:**
     - **Public LB:** **`0.00920`** (dự báo trước `0.00912 - 0.00926`, `-3.46%` vs `nmindui_orig 0.00953`, `-2.75%` vs `alifeofavibecoder 0.00946` - gấp `4.7x` mức cải thiện LB của CMA-ES); mốc trung gian sạch `Sub #2 Clean` (`15_dirb_full_clean`, 0 `L3a`) đạt **`0.00941`** (dự báo `0.00935 - 0.00942`).
     - **`OOD-12` (12/12 SHA-256):** **`0.02476` (`-5.50%` vs gốc, `-5.96%` vs CMA-ES, `-3.60%` vs `Sub #2`, toàn thắng `12/12` trên cả 3 đối thủ, `p=0.0005`, `|z|=16.92`)**.
     - **`Stress-6` (6/6 SHA-256):** **`0.01530` (`-2.96%` vs gốc, `6/6` vs CMA-ES `-4.81%`, `|z|=14.79`, `P=99.5%`, Recall `17.5%`)**.
     - **`3-Seed Occ` (9 tập):** **`0.01683` (`-3.19%`, `9/9`, `Precision=99.942%`, `AftRecall=40.18%`, `SNR=21.97`)**.
     - **`NB4-6` & `0502` Canary:** **`-2.94%` (`6/6`, `dComf +0.00%`)** và **`-2.19%` (`dComf -4.52%`)**.
     - **Track 2 ($\ge 277.15\text{ K}$):** **`0.01540` (`-0.92%` vượt cả `nmindui_orig` tự do ban đêm)**.
  3. **Dừng hẳn tuning `v4` (`L3a` làm mát, `|change|=2`, đường cong OAR):** Vì lợi ích biên nhỏ (`~0.00010`), tăng bề mặt bị hỏi vặn khi bảo vệ và tốn công chạy lại toàn bộ bảng kiểm định; đẩy 2 khe vật lý này thành nội dung **Limitations & Future Work** có số giải phẫu định lượng (`l3=0` trên khí hậu nóng và `gtR` còn lại).
  4. **Không cần chạy lại để fill ô `---` của nhánh lịch sử (`v6`, `V27a`, `Phase A Sub #2`):** 4 mốc chính của bảng bài báo (`nmindui_orig`, `alifeofavibecoder`, `Sub #2 Clean`, `Sub #3 v3`) đã đủ 100% các cột (`LB + NB4-6 + OOD-12 + Stress-6 + 3-Seed`).
- **Từ chối:** Tiếp tục mở rộng `v4` hoặc chạy lại `OOD-12`/`Stress-6` cho các mốc lịch sử `v6`/`V27a`.
