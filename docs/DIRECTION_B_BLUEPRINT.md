# Bản Thiết Kế Tổng Thể Hướng B & Kiểm Toán Nền Tảng Phase A

> **Trạng thái:** Hội tụ đồng thuận 4/4 từ Swarm (`foundation-auditor`, `sota-surveyor`, `opt-architect`, `devil-advocate`) — **Chờ duyệt để triển khai Wave 0**. Không chạm vào các tệp Phase A chưa commit hiện có.

---

## 1. Kiểm Toán Nền Tảng Phase A (`v2_fixed`) — Các Lỗi Ẩn Bắt Buộc Vá Ở Wave 0

Kiểm toán trực tiếp [common/nmindui_base.py](/mnt/lamviec/PROJECTS/ML/common/nmindui_base.py), [common/pillars_policy.py](/mnt/lamviec/PROJECTS/ML/common/pillars_policy.py), [common/regime_hbd.py](/mnt/lamviec/PROJECTS/ML/common/regime_hbd.py), [tests/test_pillars_v2.py](/mnt/lamviec/PROJECTS/ML/tests/test_pillars_v2.py) và [notebook/build_phase_a_notebooks.py](/mnt/lamviec/PROJECTS/ML/notebook/build_phase_a_notebooks.py):

- **Tình trạng hiện tại:** `pytest tests/test_pillars_v2.py -v` đạt **12/12 PASSED (`10.46s`)**; cả 7 notebook Phase A đều khớp byte với `common/` và qua `ast.parse`. Độ trễ trên `60z / 4 AHU`: `nmindui_base` `0.80 ms` (max `2.42`), `bma_v2_fixed` `1.07 ms` (max `2.33`), `regime_bma_m2slow` `1.32 ms` (max `6.42`) — đạt chuẩn `<= 10 ms/step` (trong khi Pillar 3 v1 `RecoveryScheduledPolicy` vọt đỉnh **`34.74 ms`**).
- **4 phát hiện kỹ thuật nghiêm trọng cần khóa ở Wave 0:**
  1. **[CRITICAL] `ridge_cond` (Fix 4b) và Conditional Forgetting đang là NO-OP 100% ngoài thực tế (`pillars_policy.py:368-378`):**
     - Do kênh hằng số `x[:, 3] = 1.0` cùng `rls_lam = 0.996` giữ `P[3,3] = 0.13..0.41`, tổng kích thích `xpx >= 0.0087 >> max(rls_exc_thresh) = 0.0004`, khiến `excited == True` ở **100% số bước** (kể cả đêm không chạy HVAC!).
     - Hậu quả: `rls_ridge` vẫn rút hệ số độ lợi HVAC `theta[:, 0]` mỗi đêm (bán rã `14.4h` trên phòng lớn), đồng thời kênh `x_3 = 1.0` và `x_4 = mode_f = 1.0` cộng tuyến hoàn toàn suốt 156 bước ban ngày.
     - Ngoài ra, chỉ đặt $\lambda_U = 1$ cho kênh không kích thích **vẫn bị rò trôi (drift)** vào $\theta_{z,0}$ qua phần tử ngoài đường chéo $P_{z,0,3} \ne 0$.
     - **Giải pháp đã kiểm chứng số học (`L1-Fix` — Joseph-Form Selective-Channel MAP-RLS):** Dùng mặt nạ kích thích theo kênh $m_{z,j} \in \{0,1\}$ (khóa `j=4` chỉ mở quanh cửa sổ chuyển chế độ `changed`), công thức gain che mặt nạ + hiệp phương sai dạng Joseph đảm bảo **ma trận đối xứng bán xác định dương (PSD) tuyệt đối** và **`0.0` drift** trên `theta[0/5]` lẫn `P[0,0/5,5]` qua 500 bước đêm rỗi (`min_eig = 0.0041`, chi phí `< 0.03 ms/step`).
  2. **[HIGH] Time-guard `run_jobs` làm mất kết quả episode đã chạy xong (`build_phase_a_notebooks.py:808-811`):**
     - Khi chạm `TIME_BUDGET_HOURS`, lệnh `break` thoát khỏi `while in_flight:` khi vẫn còn `workers - 1` future đang chạy; `ProcessPoolExecutor.__exit__` vẫn phải chờ tối đa ~50 phút cho chúng xong nhưng **vứt bỏ kết quả mà không ghi vào JSONL**.
     - **Cách vá:** Ngừng nộp task mới nhưng xả (drain) sạch toàn bộ `in_flight` trước khi thoát.
  3. **[CRITICAL VỀ VẬT LÝ] `SETBACK_COLD` và `SETBACK_WARM` là 100% Dead Code (`nmindui_base.py:56-57, 385-386, 414, 430`):**
     - Mọi nhánh trả về ban đêm/tòa trống trong `_targets()` đều đặt `engaged = False`, và `_dispatch()` lập tức cắt ngắn `if cost_off <= 0.0 or not engaged: return off`.
     - Hệ quả: (a) `alifeofavibecoder` lãng phí `2/23` tham số CMA-ES; (b) `nmindui_orig` **vốn đã thả trôi nhiệt độ ban đêm xuống dưới `277 K` ở Fairbanks**, nên KHÔNG có khoản tiết kiệm miễn phí `282 -> 277 K` nào cả — trái lại, bật sàn chống đóng băng `standby_floor_k = 277.15 K` làm **tốn thêm `+3.48%` (`+6.56%` Fairbanks)**.
     - **Quy chuẩn bắt buộc:** Tách song song **Track 1 (Unconstrained / Free-Float Night — so trực tiếp với `nmindui_orig 0.00953` và `alifeofavibecoder 0.00946`)** và **Track 2 (`standby_floor_k = 277.15 K` — tuân thủ luật Thread `765646`, so với `nmindui_277`)**.
  4. **[CONFIRMED WASTE & MINOR]:**
     - Xác nhận 2 nguồn lãng phí có sẵn trong `nmindui_base.py`: tiền sưởi ép về đích sớm **15 phút (`05:45`)** bằng `max(gap)` toàn tòa nhà (`L405, L410`), và bước **`18:55`** dispatch mục tiêu cho `19:00` khi `comfort_mode_now` đã bằng `0` (`L380, L506-511`, trùng kết quả `-0.24%` của `v22_out`).
     - Các lỗi nhỏ: `ScaleAdaptive2StatePolicy.__init__` mặc định `occ_enabled=False` (`L77`); `_regime_reset()` (`regime_hbd.py:143`) chưa reset `self.regime = "mild"`; docstring `nb5b` ghi `>= 700` nhưng code dùng `start_seed = 600`.

---

## 2. Phân Rã Khoảng Cách SOTA (`0.00953 -> ~0.0086–0.0090`) & Nghĩa Địa Thất Bại

### 2.1. Bức tranh Round 2 sạch (đã vá PR #2, #3, #5)
- Miền bộ điều khiển sạch trung thực (theo tổng hợp của host `OpenReview ge2oYMt92x`): **`0.0090 – 0.0107`** (`Seventy Watts` `7Ccmt0hXsL` `0.00900–0.00916`, `CleanEdge` `VTtIuyqJVL` `0.00901`, `Prior or Memory?` `GuVaPsFUqY` `0.00915`, `Shieh & Fu` `2611.33656` / `#2 Jeffrey Li` `~0.0086x`). Các mức `0.0047–0.0077` là exploit bồn nước Round 1 (đã chết sau PR #2); `#1 susuky (0.00837)` bị nghi exploit seed/state.
- Các sàn vật lý cứng đã chứng minh không còn dư địa: sàn điện/làm mát Phoenix `0502/0504` (`ratio = 1.000`, SAT/recirc regret `0.000%`), kẹp cứng simulator (`recirc <= 0.70`, `damper >= 0.10`, `P >= 200 Pa`, `T_dis <= 308.15 K`), `TOU = 0.000%`, `band shaping` (`+1.05..+7.07%`), bồn nước sawtooth (`+-0.08%`).
- Các hướng đã thất bại dứt khoát (tuyệt đối không lặp lại): Pillar 3 v1 (`+0.33%` 6-scen, `+8.86%` trên `0502`, `34.74 ms`), `V31 OptStart` cold-start (`os_min_obs=0` -> `denver_6 +1.77%`), `V21 H=2` trên 1-state (`+0.01..+0.46%`), ES/CMA-ES overfit (`V16 0.00998`, `V24 +0.62%` holdout), `V7` hạ nhiệt nước `325/315 K` (`+5.95%/+20.08%` Fairbanks do quán tính bồn 1.5 m³), `V25` soft occupancy precision `94%` (`+3.31%` / `0.01036` LB — 1 FP ≈ `15-20x` 1 TP), `p1_rls2_raw` nổ phương sai trên `0502` (`+0.64%`), `margin=0` (`+0.65%/+5.22%`).

### 2.2. Mục tiêu thực tế của Hướng B
Với nền `nmindui_orig (0.00953)` -> Phase A (`~0.00949`) -> **Hướng B Tier 1 (Track 1 unconstrained)** có mục tiêu thực tế là **`-3.0% đến -5.5%` (`~0.00900 – 0.00925`)** — ngang hàng trực tiếp với `Seventy Watts` / `CleanEdge` mà **không dùng bất kỳ hằng số CMA-ES hay magic number theo tòa nhà nào**, đồng thời duy trì song song **Track 2 (`>= 277.15 K`)** và đường lùi sạch về Phase A.

---

## 3. Kiến Trúc Hợp Nhất Hướng B (Spec v2 — Đã Chốt Toán Học)

**Luận điểm học thuật hợp nhất (Chống cáo buộc "túi mẹo thi đấu"):**
> *"Online Multi-Timescale Selective-Channel Identification $\rightarrow$ Decoupled Latent Sensing $\rightarrow$ Arrival- & Uncertainty-Aware Minimum-Expected-Reward Dispatch."*

Để bảo vệ tính liêm chính học thuật, báo cáo tách rạch ròi **Kiến trúc Lõi 3 Trụ cột (Core Unified ML/Control)** khỏi **Lớp Vệ sinh Vật lý có Trích dẫn (Attributed Physics Hygiene)** trong bảng ablation.

### 3.1. Kiến trúc Lõi 3 Trụ cột (Core Unified Architecture)

#### Trụ 1 — Nhận dạng Đa thang thời gian Chọn kênh & Biên Bất định Conformal
1. **`L1-Fix` [BẮT BUỘC — Wave 0]: Joseph-Form Selective-Channel MAP-RLS**
   - Mặt nạ kích thích theo kênh $m_{z,j} \in \{0,1\}$: `j in {0, 1, 2, 5}` mở khi $|x_{z,j}| > \epsilon_j$; `j=3` (intercept) luôn mở, không ridge; `j=4` (`mode_f`) **chỉ mở tại cửa sổ chuyển chế độ (`changed` hoặc trong 6 bước sau chuyển)** để triệt tiêu cộng tuyến ban ngày `x_3/x_4`.
   - Cập nhật che mặt nạ dạng Joseph ($\tilde{x}_z = m_z \odot x_z$, $\tilde{p}_z = m_z \odot (P_z \tilde{x}_z)$, $K_z = \tilde{p}_z / (1 + \tilde{x}_z^\top \tilde{p}_z)$):
     $$\theta_z^+ = \theta_z + K_z\,\text{innov}_z - (m_z \odot \rho_z)\odot(\theta_z + K_z\,\text{innov}_z - \theta_{0,z})$$
     $$L_z = I - K_z \tilde{x}_z^\top, \quad P_z^{\text{post}} = L_z P_z L_z^\top + K_z K_z^\top, \quad P_z^+ = P_z^{\text{post}} + \operatorname{diag}\!\left(m_z \odot \frac{1-\lambda}{\lambda}\operatorname{diag}(P_z^{\text{post}})\right)$$
   - Đảm bảo toán học: PSD tuyệt đối mọi bước; kênh đóng băng có $\Delta\theta_{z,j} \equiv 0.0$ và $\Delta P_{z,j,j} \equiv 0.0$.
2. **`L1a` [TIER 1 CÓ ĐIỀU KIỆN — Cổng Offline Wave 0]: Nhiệt Cấp Trễ Trực giao Ngoại sinh ($u_{t-1}$)**
   - Lấy cảm hứng từ `CleanEdge` (`+6.8%` trên 1-state RLS) nhưng tránh đa cộng tuyến $(u_t, u_{t-1})$ và tránh nhiễu EIV từ `t_curr`:
     $$x_{z,5} = \frac{u_{z,t-1} - u_{z,t}^{\text{exog}}}{1000}, \quad u_{z,t-1} = G_{t-1}(T_{\text{sa},t-1} - T_{t-1}) + Q_{t-1}\text{ (dùng }\texttt{prev\_seen}\text{)}, \quad u_{z,t}^{\text{exog}} = G_t(T_{\text{sa},t} - \hat{T}_{a,\text{pre}}) + Q_t$$
   - Kẹp tỷ lệ đối xứng $\theta_{z,5} \in [-0.45\theta_{z,0}, +0.45\theta_{z,0}]$, dùng nhất quán $g_3 = \text{clip}((\theta_{z,0}-\theta_{z,5})/1000, 0.25 g_0, 3.5 g_0)$ ở cả `_m3_step_state` và `_effective_model_params`, gộp $q_{\text{lag}} = (\theta_{z,5}/1000) u_{\text{lag}}$ trực tiếp vào `pull3` $\Rightarrow$ **không phải sửa `_dispatch_eff`**.
   - **Cổng cắt cứng Wave 0:** Nếu replay offline trên `{F1, A2, 0502}` không giảm `RMSE_1 >= 10%` hoặc `RMSE_12 >= 5%` trên `>= 2/3` kịch bản (và `0502` phòng lớn `<= +2%`) $\Rightarrow$ **HỦY NGAY `L1a` và `L3c (H=2)`**, tiết kiệm 100% giờ Kaggle!
3. **`L1b` [TIER 1, kỳ vọng `-0.5% đến -1.0%`]: Online Adaptive Conformal (ACI) + Phương sai BMA + Bước 70 W Có hướng**
   - Thay thế biên heuristic (`0.06 + 2.5*noise`) và tránh rủi ro đuôi nặng của chuẩn Gaussian `1.645*sigma` bằng **Online Conformal Quantile (Gibbs & Candès 2021)** bất đối xứng $(q_z^{\text{lo}}, q_z^{\text{hi}})$ ($\alpha_q = 0.04$, $\eta_q = 0.015\text{ K}$, khởi tạo `0.08 K`), **chỉ cập nhật trên các bước có người chưa nhả phòng** (`now and not empty and not released[z]` để quá độ tiền sưởi sáng không làm phồng biên ban ngày):
     $$q_{z,t+1}^{\text{lo}} = \text{clip}\!\left(q_{z,t}^{\text{lo}} + \eta_q(\mathbb{I}(s_{z,t}^{\text{lo}} > q_{z,t}^{\text{lo}}) - \alpha_q),\; 0.0,\; 0.50\right), \quad s_t^{\text{lo}} = \max(0, -e_t^{\text{BMA}})$$
   - Kết hợp tổng độ cứng vật lý (cảm hứng `Seventy Watts`): $\Delta T_{\text{occ},z} = 70 / (1/g_{\text{eff},z} + \text{tie}_{\text{eff},z} + G_{\text{last},z})$, chia ranh giới sáng/chiều tại `0.5*(day_start + day_end)`:
     $$m_{z,\text{lo}} = \text{clip}\!\left(\max(q_z^{\text{lo}}, \sigma_{\text{BMA},z}) + \kappa_{\text{lo}}(t)\,\Delta T_{\text{occ},z},\; 0.02,\; 0.50\right)$$
     ($\kappa_{\text{lo}}/\kappa_{\text{hi}} = 0.25/0.50$ buổi sáng, $0.50/0.25$ buổi chiều).

#### Trụ 2 — Cảm nhận Biến ẩn Tách đôi (Bảo vệ & Khai thác Giá trị)
- **`L2-Inv` [BẤT BIẾN CỨNG]:** Khóa `occ_innov_source = "m2_slow"` (`~0.05 ms/step`) khi bất kỳ mô-đun Hướng B nào bật $\Rightarrow$ miễn nhiễm 100% với State-Absorption.
- **`L2a` [TIER 1]: Kiểm định Ngày lễ Nhị thức Chính xác (Binomial Sequential Test):**
  $$k_{\text{holiday}} = \text{clip}\!\left(\left\lceil \frac{\ln(10^{-3})}{N_{\text{est}}\ln(35/36)} \right\rceil,\; 6,\; 36\right), \quad N_{\text{est}} = \max(0.7 n_z, \text{round}(\text{peak}))$$
  (chốt sàn `6` bước = 30 phút, có bảo vệ Ngày 1 khi chưa quan sát `peak`).
- **`L2b` [TIER 1]: Nhả phòng Sát Ngưỡng Gãy Bậc hai:** Mặc định `OCC_RELEASE_COLD = 5.0 K` (đúng điểm gãy tuyến tính $\rightarrow$ bậc hai của hàm phạt simulator, tránh rủi ro nhân 4x đuôi phạt); chỉ nâng lên `7.0 K` nếu vượt cổng 3 seed `precision = 100.0%` và thắng `5.0 K` trên `2 * sigma_A0`.

#### Trụ 3 — Tối ưu Khởi động Muộn Theo Từng AHU Dựa Trên Xác suất Đến & Phần thưởng Chính xác (`L3a_v2`)
- **Đòn bẩy ROI cao nhất (`-1.2% đến -2.8%`):** Thay thế toàn bộ logic `max(gap)` toàn tòa nhà và đích sớm `05:45` của `nmindui`, đồng thời triệt tiêu tận gốc cả **Saturation Trap** của Pillar 3 v1 (`+8.86%` trên `0502`, đỉnh `34.74 ms`) lẫn **Cold-Start Bug** của `V30 OptStart` (`os_min_obs=20`):
  $$J_a(L, \text{mode}) = \sum_{t=0}^{H+W-1}\!\left(w_e P_{\text{fan},a}(t) + \sum_{z\in\mathcal{G}_a} Q_{\text{coil},z}(t)\right) + \sum_{m=0}^{W-1} P_{\text{any}}(m)\,C_{\text{comf}}(K, n_z) \sum_{z\in\mathcal{G}_a}\phi\!\left(T_{\text{comf,lo}} - T_{a,z}(H+m)\right)$$
  - **Xác suất kích hoạt phạt chính xác (bắt được lỗi lệch 29x trong quá trình phản biện):** Vì simulator chuẩn hóa `productivity_regret` theo số người **hiện có** $N(t) > 0$, xác suất hàm phạt `0.6` kích hoạt ở bước $m$ sau `06:00` là:
    $$P_{\text{any}}(m) = 1 - \left(\frac{35}{36}\right)^{(m+1) N_{\text{est}}} \quad (\text{vd. } 81.6\%\text{ ngay tại 06:00 khi }N=60)$$
  - **Hệ số quy đổi thưởng chính xác theo quy mô tòa nhà:** $C_{\text{comf}}(K, n_z) = C_0 \cdot (10 K / n_z)$ (với $C_0$ kiểm định sai phân hữu hạn chính xác tới `1%` trong Wave 0; vẫn giữ `30,000 W/K` trong `_dispatch_eff` ban ngày như nhân tử Lagrange chống trôi).
  - **Hàm phạt mảnh chính xác của simulator:** $\phi(\delta) = \mathbb{I}(\delta>0)[\min(\delta,5) + \mathbb{I}(\delta>5)(\delta-5)^2/5]$.
  - **Tìm kiếm 3 chế độ vector hóa `(3B, Z_a)`:** Đánh giá đồng thời `paced` (tuyến tính, quạt thấp), `mid_cap` (mục tiêu `comfort[0]`, áp suất `<= 800 Pa`), và `full_cap` (không kẹp áp suất tới `2000 Pa` để cứu phòng thiếu công suất như `0504 VAV_40/6`). Cửa sổ sau `06:00` mở rộng $W = 24$ bước (`06:00–08:00`), mở rộng biên thứ Hai lạnh `wait <= 4.5 h` khi `max(gap) > 10 K`. Lập lịch xen kẽ `(self.k + a) % 6 == 0` $\Rightarrow$ chi phí `< 0.08 ms/step` trung bình, `< 0.5 ms` đỉnh.

### 3.2. Lớp Vệ sinh Vật lý có Trích dẫn (Attributed Physics Hygiene — Bảng Ablation Riêng)
- **`H1` [TIER 1 Hygiene]:** `ELECTRIC_WEIGHT = 2.20` (tỷ lệ phạt điện/gas thực của simulator `2.10–2.34`, trích dẫn `alifeofavibecoder` G1).
- **`H2` [TIER 1 Hygiene]:** Cắt bước biên cuối ngày lệch pha `now and (day_end - hour) <= (1/12 + 1e-3)` khi `hour < day_end` (trích dẫn `V22`).
- **`H3` [NHÁNH CÔ LẬP TÙY CHỌN]:** Xả lạnh đêm theo từng phòng (`Night Free-Cooling Flush`) — chỉ bật khi ngày mai là ngày làm việc (`wait <= 4.0 h`), hôm trước là ngày làm mát ròng (`prev_chiller_wh > prev_reheat_wh`), `OAT < 304 K`, `min(T_a) > comfort_lo + 0.5 K`, `mean(T_a) - OAT > 3.22 K`, mở `damper = 1.0` **chỉ tại các zone** `T_z > comfort_lo + 1.0 K` (`0.10` cho zone còn lại), chạy nhánh riêng trong `_decide()` và ghi chính xác `(conductance, supply=outside[a], delivered=0)` vào `self.applied`.

### 3.3. Hạng mục Giáng cấp (Tier 2) & Loại bỏ (Dropped)
- **Tier 2 (Hoãn / Chỉ làm khi có điều kiện):** `L3b.1` Hạ nhiệt độ nước nóng bằng nghịch đảo coil (`+6–20%` rủi ro chết đói nhiệt ở Fairbanks do quán tính bồn 1.5 m³ so với lợi ích trần `~0.1%`), `L3c` Lookahead `H=2` (chỉ xây nếu `L1a` thắng áp đảo Wave 0), `L2b 7.0 K`.
- **Loại bỏ dứt khoát:** Mở rộng lưới SAT/làm mát (`ratio=1.000`), TOU/band shaping, Soft-Occ (`+3.31%`), ES/CMA-ES tuning.

**Tổng độ trễ dự kiến (`Tier 1 Full`):** `~1.7 ms/step` trung bình trên `60z`, `~3.4 ms/step` trên `120z`, đỉnh `< 7 ms <= 10 ms`. Mọi mô-đun đều có cờ `*_enabled = False` kiểm tra bit-exact (`np.array_equal` + SHA256) về `Phase A bma_v2_fixed`.

---

## 4. Ma Trận Thực Thi Song Song & Cổng Kiểm Chứng Cứng (Wave 0 – Wave 3)

Tận dụng năng lực chạy song song nhiều kernel (vẫn tuân thủ trần `<= 24 eps/kernel` trên `OOD-12` do `~51 min/ep` CPU):

| Wave | Phạm vi & Các nhánh chạy | Hạng mục | Tiêu chí PASS định lượng bắt buộc | Hành động KILL / Fallback nếu FAIL |
| :-: | :--- | :---: | :--- | :--- |
| **Wave 0** *(Local, ~15p)* | Vá `L1-Fix` (Joseph MAP-RLS) + Bug #2 (`run_jobs` drain) + đo sai phân hữu hạn `C_0` + trace `18:55` + kiểm tra độ trễ `120z` + kiểm tra bit-exact OFF SHA256 | **Prereq** | `max\|dtheta0\| == 0` & `max\|dP00\| == 0` qua 500 bước đêm rỗi; `min_eig > 0`; `120z` avg `<= 5 ms/st` (max `<= 10 ms/st`); `18:55` `dComf == 0`; bit-exact OFF PASS | Chặn Wave 1 tới khi toàn bộ unit gate xanh |
| **Wave 0** *(Local, ~5p)* | **Cổng Offline `L1a`:** Replay ngoại sinh $(u_{t-1}-u_t^{\text{exog}})$ trên dữ liệu log `{F1, A2, 0502}` | **Conditional Tier 1** | Giảm `RMSE_1 >= 10%` HOẶC `RMSE_12 >= 5%` trên `>= 2/3` kịch bản VÀ `0502` phòng lớn `RMSE_1 <= +2%` | **HỦY NGAY `L1a` + `L3c (H=2)`** (0 giờ Kaggle bị đốt) |
| **Wave 1** *(Song song)* | **K1A:** Phase A `bma_v2_fixed` + **`A0` (`+0.01 Pa`) trên `OOD-12` 30d** + `nmindui_orig (occ=True)`<br>**K1B:** Sàng **độc lập từng mô-đun** (`+L3a_v2` Track 1 & 2, `+L1b_ACI`, `+L1a` nếu qua W0, `+L2a_b 5K/7K`, `+H1/H2`, `+H3_NightFlush`) trên `NB4-6` 30d<br>**K1C:** Chim hoàng yến bão hòa `0502/F1` + **3-Seed Occ** (`17321, 2026, 99991`) | **Tier 1 Screen** | Khóa `sigma_A0`; từng mô-đun so với Phase A: `L3a_v2 <= -max(2*sigma_A0, 0.50%)`, các mô-đun khác `<= -max(2*sigma_A0, 0.20%)`; `0502 <= 0%`; `dComf <= +0.05%`; `m2_slow` precision `>= 99.8%` qua 3 seed (`7 K` chỉ qua nếu `100.0%` và thắng `5 K` `> 2*sigma_A0`) | **LOẠI BỎ** sạch mô-đun trượt bằng `*_enabled=False` |
| **Wave 2** *(Song song, `<=24 eps/k`)* | **Xác nhận Chốt (`OOD-12` 30d + `Stress-6` 30d):** `nmindui_orig`, `alifeofavibecoder`, `Phase A`, `DirB_Core` (3 Trụ), `DirB_Full` (Core + Hygiene đạt cổng), kèm song song **Track 2 (`277.15 K`)** vs `nmindui_277` | **Final Gate** | `95% CI < 0`, `\|dScore\| > 2*sigma_A0`, `dScore <= -1.5%` vs `nmindui_orig` (mục tiêu `-3.0%..-5.5%`), `worst station <= +1%`, `Stress-6 worst <= +3%`, `dComf <= +0.05%`, `<= 10 ms/st` | Lùi sạch về **Phase A `bma_v2_fixed + m2_slow`** (hoặc tập con Core tốt nhất đạt cổng) |
| **Wave 3** *(Pre-Reg LB)* | Nộp LB có đăng ký trước `lb_pred` từ `E1`: (1) Phase A Clean, (2) DirB Core, (3) DirB Core+Hygiene (mục tiêu `~0.00900–0.00925`), (4) DirB Compliant (`>= 277.15 K`) | **Release** | Giữ thứ tự xếp hạng với `OOD-12` (sai số `E1 <= 2%`) | Luôn có sẵn bản Track 2 `>= 277.15 K` nếu Thread `765646` cấm dưới `277 K` |
