# Kế Hoạch Thiết Kế Thực Nghiệm 2-3 Ngày (Chờ Duyệt - Chưa Chạy)

Tài liệu này trình bày toàn bộ thiết kế thực nghiệm, đối chứng mở rộng, kiểm toán mã nguồn trước khi chạy (Pre-Gate), lịch trình 3 ngày trên Kaggle CPU + Public Leaderboard và tiêu chí chứng minh / bác bỏ cho từng khối thí nghiệm. **Mọi thí nghiệm trong tài liệu này ở trạng thái đề xuất chờ thảo luận và phê duyệt - chưa chạy bất kỳ lượt nào.**

---

## 1. Mục tiêu Khoa học & Phạm vi Khóa cứng

Mọi thực nghiệm được thiết kế để phục vụ trực tiếp **1 đóng góp kiến trúc hợp nhất duy nhất** đã chốt trên nền `HeatBalanceDispatchPolicy`:
- **(A) Scale-Adaptive MAP-RLS 2-State + Online Prequential BMA (`M2`, `M3`):** giải quyết đánh đổi Bias-Variance theo quy mô phòng (phòng lớn tin `M2` ít tham số, phòng nhỏ tin `M3` 2 trạng thái).
- **(B) Decoupled Dual-Observer xuất phát từ hiện tượng State-Absorption / Innovation Masking:** tách nhánh điều khiển (`Online BMA`) khỏi nhánh cảm nhận rời phòng (`M2` chậm) để không hấp thụ xung nhiệt `70 W` vào trạng thái ẩn $T_m$.

Các thành phần phụ được đặt đúng vai trò:
- **Saturation Trap & Reward Misalignment:** chỉ làm tiểu mục *Error Analysis* ngắn (Pillar 3 đẩy xuống Phụ lục, không tinh chỉnh thêm).
- **Giao thức Đánh giá Hai chân (Public LB + `OOD-12` + Sàn nhiễu `A0` 0.01 Pa):** là chuẩn đo đạc công bằng và kiểm định ý nghĩa thống kê, không quảng cáo như đóng góp thuật toán mới.

---

## 2. Hiểu Sâu Hai Baseline Mạnh Nhất (`nmindui_orig` vs `alifeofavibecoder`)

Trước khi ghép hay đối chứng, ta phải giải phẫu chính xác điều gì khiến `alifeofavibecoder` (`0.00946` LB) thắng `nmindui_orig` (`0.00953` LB, chênh `-0.73%`). Kiểm toán mã nguồn xác nhận lõi `HeatBalanceDispatchPolicy` giữa hai notebook khác nhau **`0` dòng**; toàn bộ chênh lệch nằm ở lớp vỏ `RegimeHBD` với 23 hằng số tinh chỉnh bằng CMA-ES (`19/23` hằng số giống hệt nhau giữa `mild` và `cold`, chỉ `4/23` tham số `LEAD_*` tách tại ngưỡng `-16 °C`).

### 2.1. Phân rã 23 hằng số thành 5 nhóm cơ chế vật lý

| Nhóm | Số tham số | Biến đổi (`nmindui_orig` -> `alifeofavibecoder`) | Cơ chế vật lý & Rủi ro OOD cần kiểm chứng |
| :--- | :---: | :--- | :--- |
| **G1: Biên an toàn & Trọng số thưởng** | 5 | `BASE_MARGIN`: `0.06 -> 0.0`, `MARGIN_SIGMA`: `2.5 -> 1.373`, `MAX_MARGIN`: `0.50 -> 0.366`, `COMFORT_W_PER_K`: `30000 -> 34146`, `ELECTRIC_WEIGHT`: `1.9 -> 2.232` | `ELECTRIC_WEIGHT = 2.23` sát tỷ giá điện/gas thực tế mùa hè (`2.10-2.34`). Ngược lại, xóa `BASE_MARGIN = 0` và cắt gần nửa `MARGIN_SIGMA` bào năng lượng bằng cách áp sát mép tiện nghi -> nguy cơ nổ phạt bậc hai trên tòa nhà OOD có nhiễu cao. |
| **G2: Tốc độ Observer & Tiên nghiệm nhiệt** | 6 | `DISTURBANCE_RATE`: `0.50 -> 0.847` (`+69%`), `MASS_W_PER_M2K`: `8.0 -> 12.47` (`+56%`), `MASS_RATE`: `0.022 -> 0.026`, `ZONE_J`: `3620 -> 3892`, `GAIN_RATE`: `0.04 -> 0.0434`, `GAIN_STEP`: `8.0 -> 6.29` | Tăng đồng thời `DISTURBANCE_RATE` và `MASS_W_PER_M2K` khiến `M2` phản ứng rất gắt -> **nghi ngờ gây State-Absorption cục bộ ngay trong `M2`** (giảm SNR cảm biến rời phòng) và tăng phương sai trên phòng lớn OOD. |
| **G3: Nhả phòng & Xác nhận tòa nhà trống** | 3 | `EMPTY_CONFIRM_HOURS`: `1.0 -> 0.25 h`, `OCC_RELEASE_COLD`: `3.0 -> 7.15 K` (`+138%`), `OCC_RELEASE_WARM`: `10.0 -> 10.46 K` | Xác nhận ngày lễ sớm hơn 45 phút và thả lạnh vượt mốc bậc hai `5 K`. Chỉ an toàn nếu `precision = 100%`; nếu lệch dù 1% false-release ở seed khác sẽ nhân hơn 2x thiệt hại comfort. |
| **G4: Nước nóng & Setback đêm** | 5 | `HOT_WATER_ACTIVE`: `332 -> 319.85 K`, `HOT_WATER_IDLE`: `310 -> 313.51 K`, `HOT_WATER_BOOST`: `350` (giữ), `SETBACK_COLD`: `12.0 -> 13.20 K`, `SETBACK_WARM`: `10.0 -> 12.41 K` | Giảm nhiệt độ nước chạy nền 12 K để giảm tổn thất vòng tuần hoàn, giữ `BOOST = 350 K` khi bơm > 9 bar; hạ sâu setback đêm. |
| **G5: Khóa chế độ tiền sưởi `-16 °C`** | 4 | `cold` (`OAT_24h < -16 °C`): giữ nguyên (`0.20, 0.11, 0.50, 3.0`). `mild`: `LEAD_BASE=0.1378`, `LEAD_HOURS_PER_K=0.0`, `LEAD_MIN=0.7458`, `LEAD_MAX=4.128` | **Thoái hóa toán học đã chứng minh:** vì `LEAD_HOURS_PER_K = 0` và `lead_scale <= 4.0`, ta luôn có `0.13784 * lead_scale <= 0.5514 < 0.7458 = LEAD_MIN_HOURS`. Toàn bộ miền `mild` bị **khóa cứng đúng 44.75 phút**, vô hiệu hóa cả `gap` lẫn `lead_scale` -> nguy cơ trượt comfort sáng trên tòa nhà quán tính lớn ở miền $-15^\circ\text{C}$ đến $-5^\circ\text{C}$. |

### 2.2. Các biến thể giải phẫu hai baseline
- **Cộng từng nhóm (Additive Add-One-Group) lên `nmindui_orig` (`occ=True`):** `+G1`, `+G2`, `+G3`, `+G4`, `+G5` để biết chính xác nhóm nào đóng góp phần lớn mức giảm `0.00953 -> 0.00946`.
- **Kiểm chứng trực tiếp khóa `-16 °C`:** chạy `regime_noG5_19shared` (giữ 19 hằng số chung `G1..G4`, bỏ khóa 45 phút) và `regime_single_mild` (áp bộ `mild` cho cả khí hậu cực lạnh).
- **Xây nền `RegimeHBD_clean`:** chỉ giữ lại các nhóm vượt cổng OOD (không làm tăng comfort `> +0.05%`, không làm tụt SNR occupancy) để kiểm chứng tính cộng tính ở Ngày 3.

---

## 3. Kiểm Toán Mã Nguồn Trước Khi Chạy (Pre-Gate Bắt Buộc)

Quá trình kiểm toán kỹ thuật đối chiếu `common/pillars_policy.py` với log thực chạy `NB3/NB4` vừa phát hiện **5 lỗi / điểm nghẽn thật** PHẢI vá trước khi chạy bất kỳ kernel Kaggle nào (tạo phiên bản **`v2_fixed`**, giữ cờ `legacy_v1=True` để so đối chứng trực tiếp `v2_fixed` vs `v1_old`):

1. **Lỗi MRO `_decide()` khi ghép với `RegimeHBD` (CRITICAL):** `ScaleAdaptive2StatePolicy._decide()` ghi đè toàn bộ `_decide()` mà không gọi `super()._decide(obs)`, khiến `RegimeHBD._switch()` chết hoàn toàn (`switches = 0`) nếu kế thừa đa lớp ngây thơ. *Cách vá:* tách móc `_update_regime(obs)` gọi cộng tác đầu `_decide()` và kiểm tra `regime_switches > 0` trên unit-test 200 bước.
2. **BMA Floor Collapse (`pillars_policy.py:309-311`):** Sàn cộng `+ 1e-4` tương đương `RMSE = 0.01 K` áp đảo MSE thật ở phòng lớn yên tĩnh (`atlanta_2` large: `mse_m2 = 3.8e-5` vs `mse_m3 = 1.19e-4`, tệ gấp 3.1x nhưng `w3_large` vẫn bị ghim ở `0.419`), nén toàn bộ trọng số vào dải hẹp `0.42-0.59`. *Cách vá:* thay bằng **Exponential/Softmax Prequential BMA** (trọng số Hedge / log-likelihood bất biến thang đo trên sai số chuẩn hóa) để `w3` tách rõ theo quy mô phòng.
3. **Cross-Term Blending Bias (`pillars_policy.py:454-460`):** Trộn tuyến tính `g_eff` tách rời khỏi `tie_eff` và `pull_eff` tạo sai số chéo $w(1-w)(g_2\text{tie}_3 + g_3\text{tie}_2)$ (khi $g_2 \approx 2 g_3$, hệ số `M3` bị thổi phồng `+50%` và `M2` bị nén `-25%`). *Cách vá:* trộn đúng miền vật lý `tie_eff = ((1-w3)*g2*tie2 + w3*g3*tie3) / g_eff` và tương tự cho `pull_eff`.
4. **Lệch biên kẹp `g_prior` vs `gain0`, Rò `rls_ridge` & Rò `NaN` ở `rls_bias` (`L184/L238/L242-243/L251-252`):**
   - Đồng bộ biên clip hệ số độ lợi theo `0.25..3.5 * gain0` giữa bước fit RLS và bước dự báo.
   - Chỉ áp co hồi `rls_ridge` khi đủ kích thích (`xpx > rls_exc_thresh`) thay vì rút liên tục mọi bước (trước đây làm bán rã chỉ `14.4h` ở phòng lớn `scale_z=4.0`, khiến `rls2_adapt` thua `rls2_raw` trên phòng lớn `atlanta/singapore/phoenix`).
   - Giới hạn cập nhật `rls_bias` chỉ trên các zone có quan sát hữu hạn (`good`), chặn nguy cơ 1 bước `NaN` đầu độc cả episode.
5. **Sửa nền so sánh `occ=False` của NB4 cũ:** Trong NB4 cũ, hàng `05_nmindui_base` chạy `occ_enabled=False` chứ không phải `nmindui_orig` (`0.00953` LB, `occ=True`), làm phồng delta `-0.64%` của `07_plus_p2_occ` và lệch hiệu chuẩn `E1`. Mọi so sánh mới bắt buộc lấy **`nmindui_orig (occ=True)`** làm chuẩn gốc.

---

## 4. Các Phương Pháp Đối Chứng Mở Rộng Để Gia Cố Đóng Góp

### 4.1. Thang đối chứng đầy đủ cho Đóng góp (A) - Online Prequential BMA
Cố định cùng 2 mô hình thành phần (`M2`, `M3`) và cùng nhánh dò người `occ_innov_source="m2"`, chạy so sánh:
1. `m2_only` (`nmindui_orig`, `w3 = 0`)
2. `m3_raw_v2` (`w3 = ramp`, không điều chuẩn scale)
3. `m3_adapt_v2` (`w3 = ramp`, có scale-adaptive MAP-RLS)
4. **`static_50_50`** (`w3 = 0.5 * ramp`): chứng minh lợi ích không chỉ đến từ *trung bình hóa 2 mô hình ngây thơ*.
5. **`static_scaleprior`** (`w3 = 1/(1 + scale_z) * ramp`, khóa cập nhật MSE): tách rạch ròi giá trị của *học prequential trực tuyến* so với *tiên nghiệm hình học tĩnh*.
6. **`hard_size_switch`** (`area < median -> M3`, ngược lại `M2`): chứng minh ranh giới tối ưu giữa M2/M3 là liên tục và phụ thuộc vật liệu/tải ẩn, không cắt cứng theo trung vị diện tích được.
7. **`bma_v1_old`** (công thức `+1e-4` cũ) vs **`bma_v2_fixed`** (Exponential/Softmax Prequential BMA + trộn đúng vật lý).

### 4.2. Ma trận khớp nối 6 nhánh cho Đóng góp (B) - Decoupled Dual-Observer (Multi-Seed)
NB3 Block B mới so `M2->M2` với `M2->M3`, thiếu đối chứng quyết định **`Coupled BMA->BMA`** (cho chính phần dư trộn của BMA đi vào `_sense`). Ta chạy đủ ma trận 6 nhánh qua **3 seed occupancy độc lập (`17321`, `2026`, `99991`)**:
1. `Coupled M2 -> M2` (`nmindui_orig`): chuẩn đối chiếu.
2. `Coupled M3 -> M3` (`m3_adapt` ctrl + `kalman` occ): khớp nối thuần M3.
3. `BMA -> M3` (`bma_v2` ctrl + `kalman` occ): cố định bộ điều khiển = BMA để cách ly nguồn innovation.
4. **`Coupled BMA -> BMA`** (`bma_v2` ctrl + `bma` occ): kiểm chứng trực tiếp xem BMA có bị *State-Absorption bán phần* khi dùng chung observer hay không.
5. **`Decoupled BMA -> M2`** (`bma_v2` ctrl + `m2` occ): kiến trúc đề xuất.
6. **`RegimeHBD_fastM2`** (`alifeofavibecoder`, `DISTURBANCE_RATE=0.847`): kiểm tra chéo giả thuyết State-Absorption ngay trong `M2` khi bị CMA-ES tăng gain quá gắt.

### 4.3. Chỉ chạy 3 trục độ nhạy có nguyên lý (KHÔNG tuning mù)
- **Trục 1:** Độ sắc BMA (`bma_v1_old` vs `bma_v2_fixed` Softmax) để chứng minh khắc phục Floor Collapse.
- **Trục 2:** Tính cộng tính (Additivity) khi ghép `BMA_v2 + Decoupled M2` lên `nmindui_orig`, `RegimeHBD_clean` và `RegimeHBD_full` (nếu `DISTURBANCE_RATE=0.847` làm giảm SNR ở `NB6B`, nhánh cảm nhận giữ một bóng `M2` chậm `0.50` độc lập với chi phí `< 0.05 ms/bước`).
- **Trục 3:** Độ nhạy 10x của cường độ tiên nghiệm `rls_ridge_base in {0.0003, 0.0010, 0.0030}` để chứng minh vùng ổn định phẳng (plateau), không cherry-pick.
- **CẮT BỎ (ROI thấp / overfit):** KHÔNG grid-search 4 tham số Kalman (`Q, R, alpha_m, alpha_me`), KHÔNG quét `rls_lam`, KHÔNG chạy lại CMA-ES 23 tham số, KHÔNG sửa Pillar 3 v2.

---

## 5. Thực Tế Compute & Lịch Trình Phễu 2 Tầng Trong 3 Ngày

### 5.1. Định mức thời gian đo thực tế trên Kaggle 4-Core CPU (`WORKERS=4`)
Kiểm toán `nb3_results.jsonl` cho thấy **tòa nhà tự sinh `DEFAULT_RANGES` chậm gấp ~2.5x tòa train** do diện tích sàn lớn hơn 2-4x (lưới FD simulator chiếm 98% thời gian):
- Tòa train (`train_8` 30z: `12.9m/ep`, `train_1` 39z: `21.0m/ep`, `train_4` 54z: `28.6m/ep`) -> trung bình **`~6.0 min/ep` wall-time** ở `WORKERS=4`.
- Tòa tự sinh (`building_0502` 45z: **`51.3 min/ep` CPU**) -> ở `WORKERS=4`, **`OOD-12` 30 ngày tốn `~13.75 min/ep` wall-time (`~2.75 giờ` cho 1 arm 12 kịch bản, `~5.5 giờ` cho 2 arms = 24 kịch bản)**; ở 14 ngày tốn `~6.4 min/ep` (`~1.28 giờ/arm`).
- **Quy tắc chống Timeout 9h:** Mọi kernel 30 ngày trên `OOD-12` giới hạn cứng **`<= 24 episodes (~5.5 giờ)`**; chọn 12 seed tự sinh bằng vòng `try/except` + smoke 5 bước + phân tầng kích thước (không để lọt ngoại lệ `>100 zone` làm vỡ batch) và ghi checkpoint JSONL theo từng episode.

### 5.2. Lịch trình thực thi 3 ngày (8 kernel độc lập `4.8 - 6.4h` + 3-4 lượt Public LB)

| Ngày | Kernel / LB Slot | Phạm vi & Danh sách nhánh | Số lượt | Wall-time dự kiến |
| :--- | :--- | :--- | :---: | :---: |
| **Ngày 1** | **`NB5A`** *(Stage 1 trên `NB4-6` 30d)* | `nmindui_orig (occ=True)` [vá lỗi NB4], `alifeofavibecoder` [điểm #6 `E1`], `+G1..+G5`, `regime_noG5_19shared`, `bma_v1_old`, `bma_v2_fixed` (10 x 6). | 60 eps | **~6.0 h** |
| **Ngày 1** | **`NB5B`** *(Stage 1 trên `OOD-12` 14d)* | 12 tòa nhà mới (2/trạm x 6 trạm, dải chưa dùng) x 5 nhánh: `nmindui_orig`, `static_50_50`, `static_scaleprior`, `hard_size_switch`, `bma_v2_fixed`. | 60 eps | **~6.4 h** |
| **Ngày 1** | **LB Sub #1** | Nộp **`bma_v2_fixed` (`Decoupled M2`, 0 CMA-ES)** nếu thắng `v1_old` & `static_50_50` ở Stage 1. **Pre-registered `lb_pred`:** chốt từ hồi quy `E1` 6 điểm (dự kiến `0.00948-0.00950` vs `0.00953`). | 1 slot | ~6 h chấm LB |
| **Ngày 2** | **`NB6A`** *(Stage 1 trên `NB4-6` 30d)* | `m3_raw_v2`, `m3_adapt_v2`, `static_50_50`, `static_scaleprior`, `hard_size_switch`, `rls_ridge={0.0003, 0.0030}`, `RegimeHBD_clean + BMA_v2` (8 x 6, ghép cặp với `NB5A`). | 48 eps | **~4.8 h** |
| **Ngày 2** | **`NB6B`** *(Multi-Seed Coupling 30d)* | `3` kịch bản (`fairbanks_1, denver_2, singapore_7`) x `3` seed (`17321, 2026, 99991`) x `6` nhánh (`Coupled M2->M2`, `Coupled M3->M3`, `BMA->M3`, **`Coupled BMA->BMA`**, **`Decoupled BMA->M2`**, `RegimeHBD_fastM2`) = 54 eps + `bldg_700/minneapolis_1` x 3 seed (`Coupled BMA->BMA` vs `Decoupled BMA->M2`) = 6 eps. | 60 eps | **~6.0 h** |
| **Ngày 2** | **`NB6C`** *(Stage 2 `OOD-12` 30d - Batch 1)* | `nmindui_orig (occ=True)` + **`A0_null_001Pa`** (+0.01 Pa sàn nhiễu chuyển mạch) trên đủ 12 tòa nhà mới 30 ngày. | 24 eps | **~5.5 h** |
| **Ngày 2** | **LB Sub #2** | Nộp **`RegimeHBD_full + BMA_v2 + Decoupled_M2`** (giữ bóng M2 chậm nếu `NB6B` chứng minh `0.847` làm giảm SNR). **Pre-registered `lb_pred`: `0.00942-0.00944`** (vượt `0.00946`). | 1 slot | ~6 h chấm LB |
| **Ngày 3** | **`NB7A`** *(Stage 2 `OOD-12` 30d - Batch 2)* | `alifeofavibecoder` + `bma_v2_fixed (Decoupled M2)` trên đủ 12 tòa nhà mới 30 ngày (ghép cặp với `NB6C`). | 24 eps | **~5.5 h** |
| **Ngày 3** | **`NB7B`** *(Stage 2 `OOD-12` 30d - Batch 3)* | `RegimeHBD_clean + BMA_v2 + Decoupled_M2` + `RegimeHBD_full + BMA_v2 + Decoupled_M2` trên 12 tòa nhà mới 30 ngày. | 24 eps | **~5.5 h** |
| **Ngày 3** | **`NB7C`** *(Stage 2 `Stress-6` 30d)* | 6 tòa nhà cực đoan (`seeds 800..805`) x 4 nhánh: `nmindui_orig`, `alifeofavibecoder`, `RegimeHBD_clean + BMA_v2`, `BMA_v2 + floor_277K` (track tuân thủ luật 765646). | 24 eps | **~5.5 h** |
| **Ngày 3** | **LB Sub #3 (+ #4)** | Nộp `RegimeHBD_clean + BMA_v2 + Decoupled_M2` (ứng viên Private LB bền nhất; `lb_pred` chốt từ `NB7B`+`E1`) và tùy chọn `BMA_v2 + floor_277K` (phòng hộ luật). | 1-2 slots | ~6 h chấm LB |

---

## 6. Chứng Minh Tính Hợp Lý & Ma Trận Đánh Giá (Pass / Fail / Falsification)

Mọi thí nghiệm trong lịch trình trên đều trả lời một câu hỏi khoa học bắt buộc và **có giá trị bài báo ngay cả khi kết quả âm** (không có thí nghiệm "chạy cho vui"):

| Hạng mục | Vì sao bắt buộc phải chạy? | Chỉ số đánh giá cốt lõi | Tiêu chí PASS | Falsification & Hành động nếu FAIL |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-Gate `v2_fixed` vs `v1_old`** (`NB5A`) | Nếu không vá lỗi sàn `+1e-4` và cross-term bias, reviewer soi code sẽ bác bỏ ngay luận điểm "Online BMA tự tách trọng số". | `dScore%`, `rmse1_eff`, độ tách `w3_small - w3_large`, unit-test `regime_switches > 0`. | `v2_fixed <= v1_old` về điểm và `w3_small - w3_large >= 0.15` (thoát dải ghim `0.45-0.51`). | Tách kiểm tra từng bản vá trong 4 lỗi; giữ bắt buộc các bản vá an toàn (`MRO`, `NaN`, `cross-term`). |
| **`A0` Noise Floor & `E1` 6 điểm** (`NB5A`+`NB6C`) | Chưa đo `A0` thì mọi cải tiến `-0.2%..-0.4%` dễ bị bác bỏ là nhiễu chuyển mạch; sửa lỗi `occ=False` của NB4 để `Spearman` sạch. | `sigma_A0` (`std`, `max |dScore|`) trên `OOD-12`; Spearman `rho` trên 6 mốc LB thật. | `std(A0) < 0.08%`; `Spearman rho >= 0.94`, sai số dự báo LB `<= 2%`. | Nếu 1-2 tòa nhạy chuyển mạch làm `std > 0.15%`, báo cáo song song median + bootstrap CI và gắn cờ kịch bản hỗn loạn. |
| **Giải phẫu 5 nhóm `alifeofavibecoder`** (`NB5A`+`NB7A`) | Yêu cầu "hiểu rõ hai thằng tốt nhất, không chỉ dùng mù"; chứng minh khóa 45 phút ở `-16 °C` có lợi hay gây vỡ comfort OOD. | `dScore%`, `dComf%`, `worst%` từng nhóm `G1..G5` & `noG5`; `occ_snr` của `+G2`. | Định danh `<= 2-3` nhóm sinh `>= 80%` mức giảm `0.00953 -> 0.00946` và đánh giá công bằng rủi ro OOD trên `OOD-12`. | Nếu cả 5 nhóm đều bền trên `OOD-12` và `Stress-6`, công nhận `RegimeHBD_clean = RegimeHBD_full` một cách trung thực. |
| **Thang đối chứng BMA (A)** (`NB5B`+`NB6A`+`NB7A`) | Chứng minh Online Prequential BMA thực sự cần thiết hơn trộn tĩnh 50/50, tiên nghiệm tĩnh theo diện tích, và công tắc cứng. | `dScore%`, 95% Bootstrap CI, `W/T/L`, `worst%` trên `OOD-12` 30d vs `2 * sigma_A0`; `rmse1_eff` small/large. | `dScore <= -0.20%`, 95% CI `< 0`, `|dScore| > 2*sigma_A0`, thắng toàn bộ `M3_adapt`, `static_50_50`, `static_scaleprior`, `hard_size_switch`. | Nếu `static_50_50`/`scaleprior` hòa BMA (`|delta| <= sigma_A0`) -> thu hẹp tuyên bố về *Scale-Adaptive 2-State Hybridization* và phân tích nguyên nhân cửa sổ prequential. |
| **Ma trận khớp nối 6 nhánh (B)** (`NB6B`) | Chứng minh tách đôi observer không ad-hoc bằng cách kiểm chứng trực tiếp `Coupled BMA->BMA` và kiểm tra State-Absorption trong `RegimeHBD` (`0.847`). | `precision%`, `false_release%`, `occ_snr`, `aft_recall%`, `dScore%` qua 3 seed độc lập. | `Decoupled BMA->M2` đạt `precision >= 99.8%`, `SNR >= 12`, thắng cả `M2->M2`, `M3->M3`, `BMA->M3` lẫn `Coupled BMA->BMA`. | Nếu `Coupled BMA->BMA` giữ được precision ~100% -> khoanh gọn State-Absorption ở ranh giới `M3` thuần vs `M2`, vẫn chứng minh `Decoupled M2` sạch và bất biến nhất. |
| **Additivity, Ridge Plateau & `H10`** (`NB7B`+`NB7C`+LB) | Kiểm tra tính trực giao giữa *Online Structural Adaptation* và *Offline Calibration*, xác nhận không cherry-pick `rls_ridge` và kiểm soát đuôi rủi ro. | `dScore%` trên `OOD-12` 30d, `Stress-6` và Public LB; biến thiên across 10x `rls_ridge`; `ms/step <= 10 ms`. | Cộng thêm `<= -0.15%` trên `RegimeHBD_*`, phá mốc `0.00946` LB, `ridge` phẳng (`<= 0.10%`), `Stress-6` không lỗ `> 3%`, `dComf <= +0.05%`. | Nếu `BMA_v2` xung đột với `G2` (`0.847`) trong `RegimeHBD_full` -> chốt `RegimeHBD_clean + BMA_v2` làm ứng viên cuối và báo cáo xung đột vật lý đó làm phát hiện khoa học quan trọng. |
