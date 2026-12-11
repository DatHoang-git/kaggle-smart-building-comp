# Architectural Decision Records (ADRs)

Tài liệu này ghi nhận các quyết định kỹ thuật, kiến trúc và quy trình đã được chốt cho dự án **NeurIPS 2026 Smart Buildings Challenge (Round 2)** nhằm giúp các thành viên nắm rõ *chọn gì, vì sao chọn, đã loại gì và khi nào cần dừng/đổi hướng*.

---

## ADR-001: Chỉ xây dựng trên nền tảng vật lý sạch của Round 2 (Loại bỏ toàn bộ exploit Round 1)
- **Trạng thái:** Đã chốt (2026-11-27)
- **Bối cảnh:** Ngày 18/11/2026, ban tổ chức vá simulator bằng **PR #2** (cân bằng năng lượng bồn nước nóng thật) và **PR #3** (trộn khí hồi theo lưu lượng) rồi reset toàn bộ Leaderboard. Kiểm toán 11 notebook trong `survey/` cho thấy 5 notebook điểm cao nhất ở Round 1 (`0.00618 - 0.00884`) phụ thuộc vào lỗi kế toán gas = 0 khi hạ setpoint bồn nước thấp hơn nhiệt độ thực của bồn (*sawtooth / saturated hot loop*). Cụ thể, cùng lớp `SaturatedHotLoopPolicy` bị tụt điểm trên `building_train_1/atlanta_2` từ `-0.0018` (trước PR #2) xuống `-0.0027` (sau PR #2).
- **Quyết định:** Chỉ sử dụng các thành phần điều khiển hợp lệ về mặt vật lý trên simulator đã vá PR #2, PR #3 và PR #5.
- **Phương án bị từ chối:** Fork trực tiếp `hot-loop-full-nov14`, `hot-storage348-nov14`, `apex-sovereign-v8`, `beginner-friendly`, hoặc `sb-v3bugsaw` với cơ chế sawtooth.

---

## ADR-002: Chọn `smart-buildings-causal-adaptive-hvac.ipynb` làm codebase gốc tầng dưới + tái sử dụng linh kiện chọn lọc
- **Trạng thái:** Đã chốt (2026-11-27)
- **Bối cảnh:** Trong các notebook sạch, hai ứng viên mạnh nhất là `smart-buildings-causal-adaptive-hvac.ipynb` (~430 dòng phẳng, MIT, tích hợp Online RLS + ARX + CtrlX + empty-day consistent model) và nhánh `SmoothRefinedRecoveryPolicy` bên trong `smart-buildings-hot-loop-full-nov14.ipynb` (đạt `0.00982` sạch ở Round 1 nhưng nằm dưới chuỗi >30 lớp kế thừa chồng chéo dài ~2,200 dòng).
- **Quyết định:**
  1. Lấy [`survey/smart-buildings-causal-adaptive-hvac.ipynb`](../survey/smart-buildings-causal-adaptive-hvac.ipynb) làm **codebase gốc** để refactor thành module Python sạch cho tầng dưới.
  2. Giữ lớp `SmoothRefinedRecoveryPolicy` (đã cắt bỏ 4 lớp sawtooth/hot-loop ở đỉnh) làm **mốc đối chứng sạch thứ 2**, đồng thời chuyển chọn lọc các linh kiện vật lý sạch (`FullRecircGrid`, `DemandTrackingWater` + `ObservedWaterCoast`, `Smoothstep`, mã hóa hướng lên `float32`) sang codebase gốc.
  3. Tái sử dụng phương pháp sinh tập validation 60 tòa nhà và thiết kế mạng chia sẻ thực thể từ [`survey/yes-rl-can-run-a-building-residual-ppo.ipynb`](../survey/yes-rl-can-run-a-building-residual-ppo.ipynb).
- **Phương án bị từ chối:** Phát triển trực tiếp trên cây kế thừa 30+ lớp của `hot-loop-full-nov14` (quá khó bảo trì và tích hợp RL) hoặc dùng `probe-zt-best` làm tầng dưới (nền quá yếu, `0.0142`).

---

## ADR-003: Chốt kiến trúc nghiên cứu mục tiêu - Hướng A (Physics-Informed Supervisory Residual RL trên nền Online RLS Physics-MPC)
- **Trạng thái:** Đã thay thế bởi ADR-007 (2026-12-08) - giữ lại làm bối cảnh lịch sử thiết kế ban đầu.
- **Bối cảnh:**
  - `FACT`: Nhánh 2 (Online RLS + 1-Step Physics-Inversion MPC) có khả năng nhận dạng zero-shot và phân bổ cục bộ xuất sắc nhưng bị **cận thị 1 bước** (lịch sưởi sáng, giữ nhiệt bồn nước và đánh đổi chi phí theo giờ vẫn là luật cứng tay, trong khi 61-73% tổng loss tập trung vào khung 01:00-08:00).
  - `FACT`: Nhánh 1 (Residual PPO của Alex Chilton) học được chiến lược dài hạn nhưng xây trên nền Per-Zone PI yếu và chỉ thấy raw sensor, nên phải chạy 30-40M bước rollout.
  - `HYPOTHESIS`: Ghép tầng Supervisory Residual RL lên trên nền Online RLS Physics-MPC sẽ mở khóa khả năng lập kế hoạch dài hạn trên một điểm xuất phát mạnh hơn hẳn (~`0.0098` thay vì `0.0142`), đồng thời khai thác đặc trưng đã chuẩn hóa vật lý từ Online RLS để tăng hiệu quả mẫu học.
- **Quyết định:** Triển khai kiến trúc 2 tầng theo **Hướng A**: Tầng dưới = Online RLS Physics-Inversion MPC; Tầng trên = Entity-Shared Supervisory Residual RL (PPO).
- **Phương án bị từ chối (tạm thời / làm đối chứng):**
  - Pure / Scaled Deep RL từ đầu (Nhánh 3a): Nghẽn simulator CPU 97%, ROI thấp, nhiều biến thể kiến trúc (GAT, history 24h, privileged critic) đã chứng minh thất bại.
  - Value-Guided / Bellman MPC (Hướng B): Giữ làm phương án dự phòng kỹ thuật nếu cổng kiểm chứng Headroom hoặc chi phí chạy PPO gặp nút thắt.

---

## ADR-004: Quy chuẩn giao diện 2 tầng (Interface Seam) và Khóa an toàn OOD
- **Trạng thái:** Đã thay thế bởi ADR-007 (2026-12-08) - giữ lại nguyên tắc khóa an toàn OOD.
- **Bối cảnh:** `FACT` từ thực nghiệm Residual PPO cho thấy: (a) để RL cộng trực tiếp vào damper/valve sẽ bị tầng dưới triệt tiêu (*control fighting*); (b) để RL điều khiển trực tiếp công tắc bật/tắt (Bernoulli switch) khiến agent học tắt sưởi ở Fairbanks và làm nổ loss (`0.026 -> 0.560`).
- **Quyết định:**
  1. **Đầu vào tầng RL (Physics-Informed State):** Bao gồm các đại lượng do Online RLS của tầng dưới chiết xuất ($\hat{\theta}_t$, free drift $\hat{d}_t$, pre-fit forecast error $e_t$, `slow_temp`) kết hợp thông tin thời gian, OAT, occupancy và thống kê gộp của nhóm AHU.
  2. **Đầu ra tầng RL (Supervisory Levers Only):** Chỉ hiệu chỉnh có chặn các biến mục tiêu/trọng số chiến lược đầu vào của `_search()` (biên mục tiêu $(\Delta T_{\text{lo}}, \Delta T_{\text{hi}})$, trọng số đánh đổi chi phí $\Delta w_{\text{gas}}$, mục tiêu nhiệt độ bồn nước $\Delta T_{\text{water}}$ / tín hiệu pre-conditioning). Không đè trực tiếp lên damper, valve hay công tắc bật/tắt AHU/bơm.
  3. **Khóa an toàn:** Khởi tạo trọng số lớp cuối mạng RL bằng `0` (bước 0 bằng đúng baseline sạch); kẹp chặt miền tác động để không đẩy $T_{\text{lo}}$ xuống dưới biên tiện nghi trong giờ có người (tránh vực thẳm phạt bậc hai $> 5\text{ K}$).
- **Phương án bị từ chối:** Cộng phần dư trực tiếp vào hành động cơ cấu chấp hành sau `_search()` hoặc cho RL kiểm soát bit rời rạc bật/tắt AHU.

---

## ADR-005: Cổng kiểm chứng Headroom bắt buộc trước khi huấn luyện PPO quy mô lớn
- **Trạng thái:** Đã thay thế bởi ADR-007 (2026-12-08) - nguyên tắc kiểm chứng headroom được kế thừa sang cổng G4a (E4a) cho bộ lập lịch vật lý.
- **Bối cảnh:** 97% thời gian train PPO nằm ở simulator CPU (GPU không tăng tốc rollout). Việc chạy PPO dài ngày trước khi chứng minh các biến supervisory thực sự có dư địa giảm loss là rủi ro lãng phí tài nguyên rất cao.
- **Quyết định:** Bắt buộc hoàn thành **Headroom Probe (Falsification Test)** ở Pha 1: trên 2-3 kịch bản đại diện Round 2 (Fairbanks, Atlanta, Phoenix), đo trần giảm loss khả thi khi tối ưu hóa các đòn bẩy supervisory trên nền tầng dưới sạch.
- **Kill Criteria (Điều kiện dừng / chỉnh sửa):**
  - Nếu tổng trần cải thiện (headroom) của bộ đòn bẩy supervisory $< 2\text{-}3\%$ trên simulator Round 2 -> Phải thiết kế lại tập đòn bẩy giao diện (hoặc chuyển sang tối ưu tầng dưới / Hướng B) trước khi chạy PPO.
  - Nếu sau 2-3M bước PPO trên 300+ tòa nhà sinh ngẫu nhiên, mô hình Hướng A không thắng baseline tầng dưới sạch với $|z| > 2$ trên tập 30-60 tòa nhà hold-out (hoặc làm xấu Fairbanks) -> Dừng mở rộng quy mô, chẩn đoán lại state/reward/action bounds.

---

## ADR-006: Giao thức Validation chống Overfitting & Đảm bảo tái lập
- **Trạng thái:** Đã chốt (2026-11-27)
- **Bối cảnh:** `FACT` từ cuộc thi cho thấy chỉ giữ 1 tòa nhà train làm hold-out (`building_train_8`) dẫn đến chọn nhầm checkpoint overfit (thắng trên `building_train_8` nhưng thua trên LB ẩn). Đồng thời, bản chất chuyển mạch rời rạc tạo nhiễu nền $1\text{-}6\%$ giữa hai lần chạy gần như giống hệt nhau.
- **Quyết định:**
  1. Xây tập validation độc lập cố định gồm **30-60 tòa nhà sinh ngẫu nhiên** (đã vá seed lỗi theo PR #5), in checksum/hash danh sách tập train và val ở đầu mọi script chạy.
  2. Mọi thay đổi ở tầng dưới hoặc tầng RL phải qua kiểm định **z-score nhóm null** ($|z| > 2$) và cổng kiểm tra riêng kịch bản cực lạnh (**Fairbanks worst-case**).
  3. Khóa đơn luồng tính toán số học (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) khi benchmark chuẩn; log đầy đủ 4 thành phần (`comfort`, `electricity`, `gas`, `carbon`) và lưu action SHA256 khi refactor.
- **Phương án bị từ chối:** Chọn mô hình/siêu tham số chỉ bằng điểm trung bình trên `building_train_8` hoặc trên 1 kịch bản đơn lẻ `atlanta_2`.

---

## ADR-007: Dừng hẳn Hướng A (Supervisory Residual PPO) và chốt Câu chuyện Nghiên cứu 4 phần trên nền `nmindui` + 3 Trụ cột (H3/H4/H5)
- **Trạng thái:** Đã chốt (2026-12-08)
- **Bối cảnh:**
  - `FACT` (Rubric môn `INT3405E1`): Điểm Leaderboard chỉ chiếm **`5/30`**, trong khi ~**`25/30`** điểm nằm ở hiểu bản chất bài toán, tính thuyết phục của chuỗi giả thuyết và trình bày khoa học.
  - `FACT` (Thí nghiệm `00..06`, `V16`, `NB1`, `NB2`):
    - Toàn bộ nhánh tinh chỉnh nông và học trực tiếp/chuyên biệt tòa nhà đều thất bại OOD (`01_knob_sweeps`, `03_tou_and_band_shaping`, `02_es_residual_v16` thắng local `-1.7%` nhưng trượt LB `0.00994 -> 0.00998`, `05_large_buildings_zone_policy` `-7.31%` in-sample trên `0504` nhưng rớt `+4.65%` hold-out trên `0500`).
    - `NB1` chứng minh `HeatBalanceDispatchPolicy` (`nmindui`, `0.00953` LB) thắng `v6` **6/6 kịch bản 30 ngày** (`-1.90%` dScore, `3.51` vs `6.00 ms/step`) và dò rời phòng `OCC_ENABLED` thắng `11/11` (`-0.48%`, `p=0.0010`), kéo LB thật của nhóm lên `0.00975` (`ML-finale V27`).
    - `NB2 G3a` chứng minh `M3_rls2_kalman` cắt RMSE 12 bước `91.8%` (phòng nhỏ) và `90.7%` (phòng lớn) so với frozen prior, đồng thời phơi bày đánh đổi Bias-Variance theo quy mô phòng giữa `M3` (thắng phòng nhỏ `0.2529 K`) và `M2_hb_nmindui` (thắng phòng lớn `0.1416 K`).
    - `NB2 G4a` xác nhận headroom `-0.97%` đến `-4.81%` trên 4/4 kịch bản lạnh khả thi và phát hiện *Saturation Metric Trap* trên `fairbanks_1`.
- **Quyết định:**
  1. **Dừng hẳn Hướng A (Supervisory Residual PPO) và dừng micro-tuning public LB:** Chuyển tải toàn bộ tài nguyên sang đóng khung khoa học 4 phần (*Online Statistical Learning & Latent-State Inference under Cross-Building Distribution Shift*).
  2. **Nâng nền B0 lên `nmindui`** và triển khai 3 trụ cột qua 2 notebook tự chứa `NB3` và `NB4`:
     - **Trụ 1 (`E3b`):** `ScaleAdaptive2StatePolicy` (MAP-RLS 2 trạng thái điều chuẩn theo diện tích + Kalman 2x2 + Online BMA trọng số theo prequential MSE để dung hòa phòng nhỏ/lớn).
     - **Trụ 2 (`H5`):** Kiểm chứng đa seed (30 ngày x 3 seed occupancy độc lập) + đối chiếu phần dư Kalman vs `nmindui` + precision/recall dựa trên cache sự kiện sau bước.
     - **Trụ 3 (`E4b`):** `RecoveryScheduledPolicy` (bisection 2 trạng thái theo từng nhóm AHU với hàm mục tiêu gồm đủ comfort, cache 30 phút đạt `< 1 ms/bước`).
- **Phương án bị từ chối:** Huấn luyện PPO trên máy CPU hạn chế (`15 GiB RAM`) hoặc chạy micro-tuning leaderboard tốn kém thời gian.

---

## ADR-008: Hợp nhất hai mạch phát triển (`v6/V21-V31` & `nmindui/3-Pillars`), Phán quyết NB3/NB4 và Quy chuẩn Minh bạch Đóng góp
- **Trạng thái:** Đã chốt (2026-12-09)
- **Bối cảnh:**
  - `FACT`: Sau khi `NB3` (`5h 15m`, 0 lỗi) và `NB4` (`6h 34m`, 0 lỗi) hoàn tất, thành viên Nguyễn Hữu Cảnh đồng bộ gói `update_since_1205.zip` (commit `cc688ae`) chứa toàn bộ mạch tiến hóa bit-exact trên nền `v6` (`V21-V31`: `H2` LB `0.00983`, `V27a` LB `0.00975`, `V30/V31 OptStartPolicy` `-0.831%` held-out chưa nộp LB, cùng chuỗi bác bỏ `V21`, `V24 ES`, `V25` soft occ `+3.31%` / LB `0.01036`, `ret_flow`, `Plackett-Burman`, `rls_ff`, `bias_res_clip`).
  - `FACT` (Kiểm toán nguồn gốc & độ độc đáo): Điểm LB cao nhất của đội (`0.00946`) là fork Apache-2.0 của `elreyleon/alifeofavibecoder` V10 (`nmindui` giữ nguyên thuật toán + CMA-ES tuning 23 hằng số, tách 4 tham số `LEAD_*` tại `-16 °C`), còn `0.00953` là `nmindui_orig`. Ở mạch `v6`, `V27a` port `StrictSense` từ `nmindui` và `V30 OptStart` có ~85% tương đồng cấu trúc với `ApexCrownPolicy` (kèm `os_min_obs=20` chọn sau khi thấy tập train).
  - `FACT` (Độ trễ `num_occupants` & Lỗi NB4): Kiểm tra mã nguồn xác nhận `obs['num_occupants']` có **1 bước trễ vật lý** từ simulator (`E0`), và cả `nmindui._sense` lẫn `V25/V27` đệm thêm **1 bước phần mềm** (`N(c-1) - N(c-2)`) để khớp pha với sai số nhiệt $e(c)$ (= **2 bước trễ tổng**). Ngoài ra, `NB4` Cell 7 lọc `min_occ_margin_k >= -1.0` khiến danh sách `cand_aggr` bị rỗng và rơi về mặc định `"08_plus_p3_rec"`, làm [`submit_nb4_best_aggressive.py`](../research_plan/results/nb3_nb4/nb4/nb4_out/submit_nb4_best_aggressive.py) xuất nhầm biến thể thua cổng.
- **Quyết định:**
  1. **Hợp nhất thành một câu chuyện nghiên cứu 4 phần duy nhất:**
     - Giữ mạch `V21-V31` ở vai trò *Tiến hóa kỹ thuật nền `v6`, khung kiểm tra bit-exact và chuỗi bác bỏ thực nghiệm*; ghép `V25` (precision `0.94` -> `+3.31%`) vào **thang 4 tầng khả năng quan sát Occupancy** (`E0 -> V25 -> P2 Kalman -> M2 StrictSense`), và ghép `V30 OptStart` (`-0.831%`, hy sinh comfort nhẹ lấy carbon) làm **đối chứng Pareto trực tiếp** với Pillar 3 v1 (`-87.5%` phạt comfort, `+0.33%` tổng điểm).
  2. **Phán quyết đóng vòng NB3 & NB4:**
     - **GIỮ `07_plus_p2_occ`** (`nmindui + Pillar 1 Online BMA(M2,M3) + Pillar 2 M2-innovation decoupled`: `0.01550`, `-0.64%` vs `nmindui`, `-2.20%` vs `v6`, `6W/0T/0L`, `4.86 ms/st`) làm ứng viên nội bộ tốt nhất. Báo cáo trung thực cả kết quả NB3 7 kịch bản có `building_0502` (`p1_bma_2state` đạt `-0.22%`, giải thích trần bão hòa công suất trên `0502`) lẫn NB4 6 kịch bản (`-0.34%`).
     - **LOẠI Pillar 3 v1 (`08_plus_p3_rec`) khỏi bản nộp LB** do trượt cổng tổng điểm (`+0.33%`, `+8.86%` trên `0502`) và độ trễ scheduler (`1.83-3.80 ms/st > 1.0 ms/st`); giữ làm phát hiện khoa học về *Saturation Metric Trap*, *Pareto Comfort Rescue* và *Reward Misalignment*.
     - **KHÔNG submit `submit_nb4_best_aggressive.py`** (bị lỗi Cell 7); mọi đóng gói LB cho `07_plus_p2_occ` phải xuất riêng cấu hình đã kiểm chứng (`observer_mode="bma_2state", occ_enabled=True, occ_innov_source="m2", recovery_enabled=False`) và tiếp tục duy trì song song nhánh tuân thủ `>= 277 K` theo thread `765646`.
  3. **Quy chuẩn Minh bạch Đóng góp (Anti-Overclaim):** Mọi báo cáo/slide bắt buộc ghi rõ `v6`, `nmindui` (`0.00953`), `alifeofavibecoder` (`0.00946`), `StrictSense` (`V27a`) và `OptStart` (`V30`, ~85% `ApexCrown`) là nền/port công khai; 4 đóng góp gốc cần nhấn mạnh là: (i) Scale-Adaptive MAP-RLS 2-state + Online Prequential BMA giải Bias-Variance theo quy mô phòng; (ii) State-Absorption Trade-off + Thang 4 tầng Occupancy + Decoupled Dual-Observer đa seed; (iii) Saturation Metric Trap + Pareto Comfort/Reward Misalignment; (iv) Bảng ablation OOD `Spearman rho=1.0000` + sổ kết quả âm bit-exact.
  4. **Chuẩn hóa cách viết độ trễ `num_occupants`:** Dùng thống nhất "1 bước trễ simulator + 1 bước đệm khớp pha phần mềm = 2 bước tổng từ sự kiện rời phòng đến bước quy gán".
- **Phương án bị từ chối:** Tách rời hai báo cáo cho hai nhánh code, nhận vơ điểm LB của `alifeofavibecoder`/`nmindui` làm thuật toán mới, hoặc nộp trực tiếp `submit_nb4_best_aggressive.py`.

---

## ADR-009: Chốt Kiến trúc Direction B v3 (`0.00920` Public LB, 0 CMA-ES) & Khóa cứng Mã nguồn (Dừng tuning v4)
- **Trạng thái:** Đã chốt & KHÓA CỨNG (2026-12-11)
- **Bối cảnh:**
  - `FACT` (Kiểm toán & Phase A): Phát hiện 2 lỗi nền tảng ảnh hưởng lớn đến hiệu năng vòng kín: (i) `ridge_cond` ở Phase A là dead no-op 100% do kênh hằng số `x[:, 3] = 1.0` làm `theta[0]` bị trôi mỗi đêm và `x3/x4` cộng tuyến ban ngày; (ii) `SETBACK_COLD/WARM` là 100% dead code (`nmindui_orig` đã thả trôi ban đêm dưới `277 K`), bắt buộc đánh giá song song Nhánh 1 (tự do ban đêm) và Nhánh 2 (`>= 277.15 K`).
  - `FACT` (Direction B Wave 0 - Wave 3, toàn bộ lưu tại `research_plan/results/direction_b/`):
    - Các giả thuyết bị loại sạch theo cổng định lượng: `L1a` nhiệt cấp trễ ngoại sinh (`u_{t-1}` trượt cổng RMSE Wave 0 trên `0502 +1.14%` và vòng kín `-0.01%`), `L2b 7.0 K` (hòa `5.0 K` ở `-0.009%`), `L3a_v2` lỗi `L=0` (`+7.89%`, LB `0.00994`), và `23_aci_a007` (`-0.03%`, nhiễu).
    - **Mốc trung gian sạch `Sub #2 Clean` (`15_dirb_full_clean`: `L1-Fix` Joseph Selective-Channel MAP-RLS + Softmax BMA + `L1b` Online ACI/70W + `L2` `m2_slow`/Binomial/5K + Hygiene `H1/H2/H3`, 0 `L3a`, 0 CMA-ES):** đạt **`0.00941` Public LB** (dự báo `0.00935 - 0.00942`), `NB4-6` `-1.58%` (`6/6`), `OOD-12` `-1.97%` (`12/12`, `-2.45%` vs CMA-ES), `Stress-6` `-2.30%` (`6/6` vs CMA-ES `-4.16%`), `3-Seed` `-1.44%` (`9/9`, `99.937%` P).
    - **Mốc chốt cuối `Sub #3 v3` (`25_dirb_v3_combo`: thêm bộ lọc thông cao tách rời `occ_slow_disturbance_rate=0.80` + `L3a_v3_fixed` `C_0=30000` có quán tính bồn PR #2 & vá lỗi 2 dòng fallback làm mát bit-exact, 0 CMA-ES):**
      - **Public LB:** **`0.00920`** (dự báo đăng ký trước `0.00912 - 0.00926`, giảm **`-3.46%`** vs `nmindui_orig 0.00953`, vượt **`-2.75%`** vs `alifeofavibecoder 0.00946` - gấp `4.7x` mức cải thiện LB của CMA-ES).
      - **`OOD-12` (12/12 SHA-256):** **`0.02476`** (**`-5.50%`** vs gốc, **`-5.96%`** vs CMA-ES, **`-3.60%`** vs `Sub #2 Clean`, **toàn thắng `12W/0T/0L` trên cả 3 mốc**, `p = 0.0005`, `dComf -5.30%`, `|z| = 16.92 sigma_A0`, `6.44 ms/step`, Recall `6.5% -> 18.7%` tại `99.6%` P).
      - **`Stress-6` (6/6 SHA-256, `nz=21..78`):** **`0.01530`** (**`-2.96%`** vs gốc, **`6W/0T/0L` vs CMA-ES `-4.81%`**, `|z| = 14.79`, `P = 99.5%`, Recall `4.1% -> 17.5%`).
      - **`3-Seed Occ` (9 tập):** **`0.01683`** (**`-3.19%`**, **`9W/0T/0L`**, `p = 0.0039`, **`Precision = 99.942%`**, **`AftRecall = 40.18%`**, `SNR = 21.97`).
      - **`NB4-6` & `0502` Canary:** **`0.01509`** (**`-2.94%`**, `6/6`, `dComf +0.00%`) và **`0.05430`** (**`-2.19%`**, `dComf -4.52%`).
      - **Nhánh 2 tuân thủ sàn $\ge 277.15\text{ K}$ (`26_dirb_v3_combo_277`):** **`0.01540`** (**`-0.92%`** ngay cả khi so với `nmindui_orig` chạy tự do ban đêm, vượt luôn `alifeofavibecoder 0.01543` tự do!).
- **Quyết định:**
  1. **KHÓA CỨNG mã nguồn (`common/direction_b_policy.py`) và bộ số liệu tại mốc `0.00920` (`Sub #3 v3`) + `0.00941` (`Sub #2 Clean`).**
  2. **KHÔNG chạy thêm vòng tuning `v4`** (`L3a` chế độ làm mát, quy gán đa người `|change|=2`, đường cong OAR nước nóng) vì lợi ích biên nhỏ (`~0.00010`), tăng độ phức tạp kỹ thuật và bề mặt bị hỏi vặn khi bảo vệ, đồng thời làm mất thời gian chạy lại toàn bộ hệ thống bảng kiểm định. Đẩy hai khe vật lý này thành nội dung **Limitations & Future Work** có bằng chứng giải phẫu định lượng.
  3. **Bảng chính bài báo không cần fill các ô `---` của nhánh lịch sử (`v6`, `V27a`, `Phase A Sub #2`):** 4 mốc chính (`nmindui_orig`, `alifeofavibecoder`, `Sub #2 Clean`, `Sub #3 v3`) đã đủ 100% số liệu trên toàn bộ `Public LB + NB4-6 + OOD-12 + Stress-6 + 3-Seed`.
  4. **Chuyển 100% nguồn lực sang viết báo cáo chuẩn [`PAPER_WRITING_RULES.md`](PAPER_WRITING_RULES.md), vẽ 4 hình vector IEEE và luyện Q&A bảo vệ.**
- **Phương án bị từ chối:** Tiếp tục mở rộng `v4` (`L3a_cooling`, `|change|=2`, Nonlinear MPC) hoặc chạy lại `OOD-12`/`Stress-6` cho các nhánh lịch sử `v6`/`V27a`.
