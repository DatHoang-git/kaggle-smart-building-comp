# Project Context - NeurIPS 2026 Smart Buildings Challenge (Round 2)

Tài liệu này cung cấp đầy đủ bối cảnh kỹ thuật, định nghĩa bài toán, kiến trúc mục tiêu (**Online Statistical Learning & Latent-State Inference trên nền Physics Dispatch**, hợp nhất mạch `ADR-007 / NB1-NB4` trên `nmindui` với mạch tiến hóa `V21-V31` trên `v6` theo `ADR-008`) và quy chuẩn thực nghiệm để mọi thành viên trong nhóm làm việc đồng bộ trên cùng một nền tảng.

---

## 1. Bối cảnh cuộc thi & Bước ngoặt Round 2

- **Cuộc thi:** Kaggle [NeurIPS 2026 Smart Buildings Challenge](https://www.kaggle.com/competitions/neurips-2026-smart-buildings) (Starter Kit chính thức: `https://github.com/smart-buildings-2026/starter-kit`).
- **Mục tiêu:** Xây dựng **một chính sách điều khiển HVAC duy nhất** (`smart_buildings_inference_server.Policy`) điều khiển tòa nhà thương mại ở chu kỳ **5 phút/bước** trong **30 ngày liên tục** ($8{,}640$ bước/kịch bản), có khả năng tổng quát hóa sang **30 kịch bản ẩn hoàn toàn chưa từng thấy** (6 tòa nhà mới x 5 khí hậu mới).
- **Giới hạn hệ thống:** Notebook chạy offline (tắt Internet), giới hạn thời gian $\le 9$ giờ, mỗi kịch bản khởi tạo instance policy mới sạch (không truyền state giữa các kịch bản).

### Bước ngoặt Round 2 (18/11/2026) - Bắt buộc nắm rõ
Ban tổ chức đã phát hành bản vá simulator Round 2 và xóa sạch bảng xếp hạng cũ:
1. **PR #2 (Boiler Tank Energy Balance):** Vá lỗi Round 1 (tính gas = 0 khi `supply_water_temperature_setpoint <= return_water_temp` dù cuộn sưởi vẫn hút nhiệt từ bồn nóng). Các notebook Round 1 đạt `0.00618 - 0.00884` nhờ nhấp nhả setpoint hình răng cưa (*sawtooth* $350\text{ K} \leftrightarrow 310\text{ K}/290\text{ K}$) hoặc *saturated hot loop* đã mất hiệu lực.
2. **PR #3 (Mass-Flow Return-Air Mixing):** Vá lỗi trộn khí hồi AHU theo diện tích sàn sang trộn đúng theo lưu lượng khối khí.
3. **PR #5 (Generator Seed Fix):** Bỏ qua các seed sinh tòa nhà ngẫu nhiên bị crash do có phòng diện tích $< 20\text{ m}^2$.
4. **Mốc điểm tham chiếu sau reset (cập nhật 09/12/2026):** Đội hiện xếp `#217 / 863`, Best Public LB = **`0.00946`** (`alifeofavibecoder-dd626e V1`, fork Apache-2.0 của `elreyleon` V10 = `nmindui` + CMA-ES tuning 23 hằng số, 0 thay đổi thuật toán). Mốc sạch tái lập của nhóm là `0.00953` (`NB1` `nmindui_orig`), `0.00975` (`ML-finale V27`, `v6 + H2 + StrictSense`), `0.00983` (`ML-finale V23`, `v6 + H2`), và `0.00994` (`v6` gốc). Cụm top sạch dẫn đầu nằm ở `0.00859 - 0.00863` (`#1 susuky 0.00837`).

### 1.1 Quy ước độ trễ cảm biến & `num_occupants` (đã xác minh mã nguồn)
- **Cảm biến nhiệt độ phòng:** Trễ **1 hành động** ($T_{\text{meas}}(c)$ phản ánh hành động $u_{c-2}$; `causal_base.py` và `nmindui` đều roll-forward 1 bước với $u_{c-1}$ trước khi lập kế hoạch).
- **Kênh `num_occupants`:** `obs['num_occupants']` trả về số người thô từ simulator với **độ trễ vật lý 1 bước** (`E0`, tương quan `1.0000` ở lag 1 so với khoảng vừa mô phỏng). Tuy nhiên, cả `nmindui._sense` (`count_1 - count_2`) lẫn `V25/V27` (`N(c-1) - N(c-2)`) đều chủ động đệm thêm **1 bước phần mềm** để khớp thay đổi số người với sai số dự báo nhiệt $e(c)$ (vốn phản ánh khoảng $c-2 \to c-1$), tạo ra **tổng độ trễ 2 bước** từ sự kiện rời phòng thật đến bước quy gán.

---

## 2. Phát biểu bài toán (Trừu tượng & Cụ thể)

### 2.1. Khung trừu tượng (POMDP đa môi trường)
Ta có một họ các hệ động lực bị quan sát một phần (**POMDP**). Mỗi môi trường $e$ có tham số động lực ẩn $\psi_e$ và kích thước không gian trạng thái khác nhau. Tại mỗi bước $t$:
- Hệ thống cung cấp mô tả cấu trúc tĩnh $c_e$ ở $t=0$ và vector quan sát một phần $o_t$ (có trễ cảm biến 1 bước).
- Chính sách chọn hành động lai $a_t = (a_t^{\text{disc}}, a_t^{\text{cont}})$ nhằm tối thiểu hóa tổng chi phí kỳ vọng dài hạn $\sum_{t=1}^{T} \ell(s_t, a_t)$.

### 2.2. Đặc tả cụ thể trong Smart Buildings
- **Quy mô thay đổi theo tòa nhà:** 2-4 tầng, $V \in [30, 85]$ phòng (zone/VAV), $K \in [3, 9]$ bộ xử lý không khí (AHU, tối đa 10 zone/AHU), 1 hệ thống nước nóng trung tâm (HWS).
- **Không gian hành động:**
  - *Rời rạc* $\{0, 1\}^{K+1}$: bật/tắt từng AHU và bơm nước nóng.
  - *Liên tục* $[-1, 1]^{3K + 2 + 2V}$: SAT ($285\text{-}305\text{ K}$), áp suất tĩnh ($0\text{-}2000\text{ Pa}$), hồi lưu ($0\text{-}1$) cho mỗi AHU; nhiệt độ nước ($310\text{-}350\text{ K}$), chênh áp bơm ($0\text{-}20\text{ bar}$) cho HWS; damper ($0\text{-}1$) và van reheat ($0\text{-}1$) cho mỗi zone. *(Lưu ý: `0.0` là điểm giữa dải đo, không phải "tắt".)*
- **Ràng buộc vật lý cứng của simulator:**
  - Khi AHU bật: $\Delta P_{\text{static}} \ge 200\text{ Pa}$, hồi lưu $r \le 0.70$ (bắt buộc nạp $\ge 30\%$ gió tươi ngoài trời), damper $\theta \ge 0.10$, nhiệt độ khí thổi VAV $T_{\text{discharge}} \le 308.15\text{ K}$ ($35^\circ\text{C}$).
  - AHU chỉ làm lạnh được; sưởi ấm chỉ qua cuộn nước nóng VAV.
  - Cảm biến nhiệt độ phòng bị **trễ 1 bước**; cảm biến OAT gắn prefix AHU trả về **Kelvin thô** ($\approx 230\text{-}320\text{ K}$), không chuẩn hóa z-score.
- **Hàm mục tiêu & Giải phẫu chi phí (`FACT`):**
  $$r_t = 0.6 \cdot p_t - 0.2 \cdot c_t - 0.2 \cdot e_t \le 0, \qquad \text{Score} = -\frac{1}{|S|} \sum_{s \in S} \bar{r}_s \quad (\text{càng thấp càng tốt})$$
  - **Vực thẳm phạt bậc hai:** Sai lệch ngoài dải tiện nghi $\delta_z$ bị phạt tuyến tính $\delta_z / 5$ khi $\delta_z \le 5\text{ K}$ và **bậc hai không chặn trên** $1 + ((\delta_z - 5)/5)^2$ khi $\delta_z > 5\text{ K}$.
  - **Trọng số theo số người (`num_occupants`):** Khi tòa nhà trống (`num_occupants == 0`), $p_t = 0$. *(Ghi chú dữ liệu: `schedule.holidays` bị để trống trong `config.gin` nên ngày lễ Mỹ vẫn bật `comfort_mode_now = 1` dù không có người - phải phát hiện online từ `num_occupants`, không được dùng thông tin lịch sử ngoài luật).*
  - **Nơi tập trung phần lớn chi phí:**
    - Khí hậu cực lạnh (**Fairbanks**) chiếm **43-50% tổng loss** (riêng carbon từ đốt gas chiếm $2/3$ chi phí Fairbanks).
    - Khung giờ **sưởi sáng + giờ có người đầu tiên (01:00-08:00 ngày thường)** chiếm **61% tổng chi phí ở Fairbanks và 73% ở Atlanta** (42% gas Fairbanks đốt trong 04:00-06:59).
    - Định luật quạt $P_{\text{fan}} \propto \Delta P^{1.5}$ (chạy $2000\text{ Pa}$ tốn điện gấp $31.6\times$ so với sàn $200\text{ Pa}$).

---

## 3. Định vị Kiến trúc Hiện tại & Hợp nhất 2 Mạch phát triển (Cập nhật 09/12/2026 theo ADR-008)

Khảo sát và chuỗi thực nghiệm của nhóm (`00..07`, `E0`, `V21-V31` trong `update_since_1205.zip`, và `NB1-NB4`) cho thấy cộng đồng chia thành 3 hướng chính:
1. **Nhánh 1 (Residual RL / Black-box trên nền yếu hoặc đóng băng):** Ví dụ [`survey/yes-rl-can-run-a-building-residual-ppo.ipynb`](../survey/yes-rl-can-run-a-building-residual-ppo.ipynb) đạt `0.01109` R2, nhưng nghẽn simulator CPU 97% (cần 30-40M bước rollout) và các mở rộng phổ biến (GAT, history 24h, privileged critic) đều cho kết quả null/âm. Các phép thử trực tiếp trên `v6` của chính nhóm (`V16/V20` ES `0.00998`, `V24` ES train `-0.28%` / held-out `+0.62%` worst `+3.84%`, Plackett-Burman 9 tham số tệ hơn H2 ở `12/12` lượt) xác nhận tinh chỉnh black-box trên tầng dispatch đã cạn dư địa.
2. **Nhánh 2 (Online SysID + Heat-Balance Dispatch):** Gồm 2 mạch song song trong nội bộ nhóm:
   - **Mạch 2a (Hữu Cảnh - Tiến hóa bit-exact trên `v6`, `update_since_1205.zip`):** `v6` (`0.00994`) -> `H2 / V22-V23` (`0.00983`: `night_flush` + `evening_trim=1` + `wk_floor=268 K` + `wk_pre=12`) -> **`V27a`** (`0.00975`: port `StrictSense` của `nmindui`, `-0.547%` mean / `-0.299%` wt held-out, 6/2/0) -> **`V30/V31 OptStartPolicy`** (học tốc độ sưởi bão hòa EMA theo AHU, `os_cap=0.75, os_min_obs=20`: `-0.831%` mean / `-0.926%` wt held-out, 5/3/0, chưa nộp LB; lưu ý selection bias `os_min_obs=20` và trùng ~85% cấu trúc `ApexCrownPolicy`). Kèm sổ negative results đầy đủ (`V21 H=2`, `V25` soft occ `+3.31%` / LB `0.01036`, `ret_flow` `+0.635%` trên `denver_5`, `rls_ff`, `bias_res_clip`).
   - **Mạch 2b (Hoàng Đạt - 3 Trụ cột trên `nmindui`, `ADR-007` & `NB1-NB4`):** Nâng nền B0 lên `nmindui` (`0.00953`, thắng `v6` 6/6 ở `-1.90%` và nhanh hơn 1.7x), kiểm chứng 3 Trụ cột trên pool OOD 30 ngày + 3 seed occupancy độc lập, chốt ứng viên nội bộ thắng cổng **`07_plus_p2_occ`** (`0.01550`, `-0.64%` vs `nmindui`, `-2.20%` vs `v6`, 6W/0T/0L, `4.86 ms/st`).
3. **Hướng đã dừng (Hướng A cũ - Supervisory Residual PPO):** Do rubric đồ án `INT3405E1` chỉ tính `5/30` điểm LB (~`25/30` điểm ở hiểu bài toán, giả thuyết và trình bày) và chi phí rollout CPU quá lớn, theo **ADR-007**, nhóm dừng hẳn Hướng A RL để tập trung hợp nhất cả 2 mạch vào **câu chuyện nghiên cứu 4 phần**.

**3 Trụ cột trên nền `HeatBalanceDispatchPolicy` & Điểm giao thoa với Mạch `V21-V31`:**
1. **Trụ 1 - Học không gian trạng thái 2 trạng thái thích nghi quy mô (`ScaleAdaptive2StatePolicy` / `E3b`):** Giải quyết đánh đổi Bias-Variance giữa mô hình gọn `M2` (thắng phòng lớn `0.1416 K` open-loop / `0.0230 K` closed-loop) và mô hình 2 trạng thái `M3` (MAP-RLS + Kalman 2x2, thắng phòng nhỏ `0.2529 K` open-loop / `0.0330 K` closed-loop) bằng điều chuẩn MAP theo diện tích và **Online BMA** theo prequential MSE. Kết quả `NB3/NB4`: `p1_bma_2state` đạt `0` trận thua (`-0.22%` trên 7 kịch bản NB3 có `building_0502`; `-0.34%` trên 6 kịch bản NB4; tự chia `w3_small=0.5078` vs `w3_large=0.4493` và chặn lỗi nổ của `rls2_raw` trên `0502`).
2. **Trụ 2 - Bức tranh 4 tầng Quan sát biến ẩn Occupancy & Phát hiện State-Absorption (`H5` + `V25/V27`):** Hợp nhất `E0` (vòng PI nhiễu `0.25-0.33 K`, AUC `0.48-0.59`) -> `V25` (Bayesian soft occ đạt precision `0.94` vẫn làm tệ `+3.31%`, LB `0.01036`, chứng minh chi phí lệch pha 15-20x đòi hỏi precision `> 99%`) -> `P2 Kalman` (Kalman nhanh hấp thụ bước nhảy 70 W vào khối nhiệt ẩn, làm giảm nửa SNR `8.43-10.12` và tăng false-release `0.5-2.2%`) -> `M2 StrictSense` (`nmindui_orig`, thắng **9/9** qua 3 seed `17321/2026/99991`, `100.0%` precision, `0.0%` false-release trên `76,239` zone-step). Hệ quả là kiến trúc **Decoupled Dual-Observer** (`BMA(M2,M3)` để điều khiển, `M2` chậm để dò rời phòng).
3. **Trụ 3 - Lập lịch phục hồi năng lượng tối thiểu & Đối chứng Pareto với `V30 OptStart` (`E4b` vs `V31`):** `RecoveryScheduledPolicy` (`08_plus_p3_rec`) giải bisection 2 trạng thái + cache 30 phút với hàm mục tiêu đủ comfort -> cắt **`87.5%` phạt comfort** (`0.00014 -> 0.00002`, kéo `min_occ_margin` trên `0502` từ `-14.20 K` lên `-6.98 K`) nhưng **FAIL** cổng tổng điểm (`+0.33%` 6 kịch bản, `+8.86%` trên `0502`) và độ trễ (`1.83-3.80 ms/st > 1.0 ms/st`). Trái lại, `V30 OptStart` của Cảnh chấp nhận lùi comfort nhẹ (`+0.59/+1.38 pp` trên `F5/F7`) để tối ưu thời điểm bật theo EMA sưởi bão hòa và giảm `-0.831%` tổng điểm -> hai kết quả đối lập minh họa trực tiếp hiện tượng **Pareto Comfort-Energy & Reward Misalignment** dưới trọng số `0.6/0.2/0.2`.

### 3.1 Minh bạch Nguồn gốc & Đóng góp Độc đáo (Anti-Overclaim Guardrails)
- **Thành phần kế thừa / port / tuning từ công trình công khai (KHÔNG nhận là phát minh của nhóm):** Xương sống 1-step physics inversion (`v6` MIT, `nmindui` Apache-2.0); `alifeofavibecoder` (`0.00946` = `nmindui` giữ nguyên thuật toán + CMA-ES tuning 23 hằng số, tách 4 tham số `LEAD_*` tại `-16 °C`); bộ đếm `StrictSense` (`nmindui` & port sang `V27a`); `H2` (`night_flush`/`wk_floor 268K`/`wk_pre` từ `arXiv:2611.33656` & diễn đàn); và `V30 OptStart` (~85% tương đồng cấu trúc `ApexCrownPolicy` với `y_safety=0.75`).
- **4 đóng góp thật sự độc đáo của nhóm:**
  1. Phát hiện & giải quyết **đánh đổi Bias-Variance theo quy mô phòng** bằng Scale-Adaptive MAP-RLS 2 trạng thái + **Online Prequential BMA** (`0` trận thua OOD).
  2. Chứng minh **4 tầng khả năng quan sát Occupancy** + phát hiện **State-Absorption Trade-off** dẫn tới thiết kế **Decoupled Dual-Observer** (xác thực đa seed `occ_sha`).
  3. Phát hiện **Saturation Metric Trap** & **Pareto Comfort Rescue / Reward Misalignment** qua đối chứng Pillar 3 v1 với `V30 OptStart`.
  4. Bộ khung kiểm định OOD chuẩn hóa 8 dòng (`Spearman rho = 1.0000` trên 5 mốc R2 LB thật) kèm sổ kết quả âm bit-exact (`np.array_equal` + SHA256).

---

## 4. Kiến trúc hệ thống mục tiêu (3 Trụ cột trên nền `HeatBalanceDispatchPolicy`)

```mermaid
flowchart TD
    OBS["Quan sát o_t (cảm biến zone, AHU, plant, OAT, clock, num_occupants)"] --> SAN["Giải mã vật lý & Bù trễ 1 bước"]
    META["Metadata tĩnh c_e (zone_map, AHU-zone mapping, comfort window)"] --> OBSV["Trụ 1: Online Observer (M2 Heat-Balance + M3 2-State MAP-RLS & Kalman 2x2)"]
    SAN --> OBSV

    OBSV --> BMA["Online BMA theo prequential MSE (g_eff, tie_eff, pull_eff)"]
    OBSV --> SENSE["Trụ 2: AHU Common-Mode SNR Departure Sensing (M2 vs Kalman innovation)"]
    BMA --> REC["Trụ 3: Per-AHU 2-State Recovery Bisection (Cache 30p, comfort-inclusive)"]
    SENSE --> REC

    REC --> DISP["Closed-Form Fuel-Weighted Dispatch (SAT x P_static x Recirc + OFF + HWS)"]
    BMA --> DISP
    DISP --> ACT["SafePolicyWrapper -> Hành động vật lý hợp lệ"]
    ACT --> ENV["Simulator Round 2 (PR #2, #3, #5)"]
    ENV --> OBS
```

### Quy ước phân tách trách nhiệm giữa 3 Trụ cột
| Thành phần | Ai quyết định? | Lý do thiết kế |
| :--- | :--- | :--- |
| Nhận dạng tham số nhiệt & ước lượng khối nhiệt ẩn $T_m$ | **Trụ 1 (`M2 + M3 MAP-RLS/Kalman + BMA`)** | Kết hợp phương sai thấp của `M2` ở phòng lớn và độ chính xác 2 trạng thái của `M3` ở phòng nhỏ, hội tụ zero-shot không cần trọng số học trước. |
| Phát hiện phòng trống buổi chiều khi rời phòng | **Trụ 2 (`OccupancySense`)** | Chỉ nhả phòng khi khử common-mode AHU vượt cổng SNR theo tổng `num_occupants`, kiểm chứng qua 3 seed độc lập. |
| Chọn thời điểm bật & quỹ đạo sưởi sáng theo từng nhóm AHU | **Trụ 3 (`RecoveryScheduledPolicy`)** | Bisection 2 trạng thái khai thác luật cấp nhiệt khi lạnh, tránh sưởi sớm lãng phí nhưng vẫn cứu kịp phòng bão hòa công suất. |
| Chọn SAT, áp suất tĩnh quạt, hồi lưu, damper, van reheat, áp suất bơm | **Tầng Dispatch dạng đóng (`nmindui`)** | Giải chính xác bài toán khớp nối phi tuyến 1 bước trong ~`3.5 ms/step`, tuân thủ mọi ràng buộc sàn thông gió và trần $308.15\text{ K}$. |

---

## 5. Tài sản tái sử dụng từ thư mục `survey/`

| Vai trò trong dự án | File nguồn trong `survey/` | Phần sử dụng & Phần loại bỏ |
| :--- | :--- | :--- |
| **Codebase gốc tầng dưới** | [`survey/smart-buildings-causal-adaptive-hvac.ipynb`](../survey/smart-buildings-causal-adaptive-hvac.ipynb) | Dùng làm xương sống chính (~430 dòng phẳng, sạch R2, MIT, có sẵn Online RLS + ARX + CtrlX + log 4 thành phần). |
| **Kho linh kiện vật lý sạch & Mốc đối chứng #2** | [`survey/smart-buildings-hot-loop-full-nov14.ipynb`](../survey/smart-buildings-hot-loop-full-nov14.ipynb) | Chỉ dùng từ lớp `SmoothRefinedRecoveryPolicy` trở xuống (`FullRecircGrid`, `DemandTrackingWater`, `ObservedWaterCoast`, `Smoothstep`, `float32` upward quantization). **Cắt bỏ hoàn toàn 4 lớp cuối** (`StorageDispatch` -> `SaturatedHotLoop`). |
| **Tham khảo khung validation & kiến trúc RL** | [`survey/yes-rl-can-run-a-building-residual-ppo.ipynb`](../survey/yes-rl-can-run-a-building-residual-ppo.ipynb) | Mượn kiến trúc mạng chia sẻ thực thể (`ZoneNet`/`AHUNet`/`PlantNet`), quy trình sinh & chấm trên 60 tòa nhà hold-out, và bảng bài học thất bại. |
| **Không dùng làm gốc** | `beginner-friendly`, `apex-sovereign-v8`, `hot-storage348`, `sb-v3bugsaw`, `facilities-v56`, `probe-zt-best`, `cross-building`, `transferpolicy` | Hoặc chứa exploit Round 1 (đã chết sau PR #2), hoặc là phiên bản cũ/baseline cấp thấp hơn. *(Chỉ có thể tham khảo riêng logic tắt bơm standby khi `reheat < 1 W` từ `apex-sovereign-v8` và đường cong OAT 66h từ `sb-v3bugsaw`.)* |

---

## 6. Những hướng ĐÃ CHỨNG MINH THẤT BẠI (Cả nhóm không lặp lại)

Rút từ kiểm chứng thực nghiệm trong [`survey/yes-rl-can-run-a-building-residual-ppo.ipynb`](../survey/yes-rl-can-run-a-building-residual-ppo.ipynb) và [`survey/smart-buildings-probe-zt-best.ipynb`](../survey/smart-buildings-probe-zt-best.ipynb):
- **Không dùng Bernoulli switch để RL tự bật/tắt AHU/bơm:** RL học cách tắt sưởi ở Fairbanks làm loss nổ từ `0.026` lên `0.560`.
- **Không dùng Graph Attention (GAT) thay cho pooling đơn giản:** Chậm hơn và không cải thiện điểm.
- **Không tách Per-Zone Critic hay Privileged Weather Critic:** Tín hiệu năng lượng chung không tách được theo zone; kết quả bằng 0.
- **Không huấn luyện mạng chuyên gia riêng cho Fairbanks:** Không thắng mạng tổng quát đa khí hậu.
- **Không chọn checkpoint chỉ dựa trên `building_train_8`:** Dễ đảo ngược thứ hạng so với LB ẩn.
- **Không đẩy rollout PPO lên GPU với kỳ vọng tăng tốc:** 97% thời gian nằm ở simulator CPU; cần tối ưu song song hóa CPU workers và giữ RAM ổn định.

---

## 7. Quy chuẩn Validation & Tái lập thực nghiệm

Mọi thí nghiệm trước khi merge/chốt phải tuân thủ 5 quy tắc sau:
1. **Tập đánh giá độc lập:** Không chỉ chấm trên 6 tòa nhà train. Phải duy trì 1 bộ validation cố định gồm **30-60 tòa nhà sinh ngẫu nhiên chưa từng thấy** (có checksum/hash danh sách tập train và tập val để tránh lệch dữ liệu giữa máy các thành viên).
2. **Kiểm định nhiễu chuyển mạch (Null-group Z-score):** Vì chuyển mạch rời rạc khiến sai khác $0.01\text{ Pa}$ cũng có thể đổi điểm episode $1\text{-}6\%$, chỉ chấp nhận cải tiến vượt ngưỡng $|z| > 2$ trên đa kịch bản.
3. **Cổng kiểm soát đuôi rủi ro (Fairbanks Gate):** Mọi ứng viên/checkpoint phải kiểm tra riêng kịch bản cực lạnh (Fairbanks) để chặn trường hợp mean tốt lên nhẹ nhưng một kịch bản lạnh bị nổ phạt bậc hai.
4. **Tính xác định (Determinism):** Khóa `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` khi chấm chuẩn; kiểm tra SHA256 chuỗi hành động khi refactor.
5. **Log phân rã 4 thành phần:** Luôn ghi riêng `normalized_productivity_regret`, `electricity`, `gas`, `carbon` và phân bổ theo giờ trong ngày để biết cải tiến thực sự đến từ đâu.

---

## 8. Lộ trình triển khai thực tế (Đã cập nhật theo ADR-007)

| Pha | Mục tiêu cụ thể | Đầu ra (Deliverable) & Trạng thái |
| :--- | :--- | :--- |
| **Pha 0 & 1 (`NB1`, `NB2` - Đã xong)** | Benchmark `v6` vs `nmindui`, quét sàn H2 (`277/274/268/none`), kiểm chứng cổng mở vòng `G3a` (`M3_rls2_kalman`) & `G4a` (Headroom H4). | Chốt nền `nmindui`, qua cả `G3a` và `G4a`, phát hiện Bias-Variance theo quy mô phòng & *Saturation Metric Trap*. |
| **Pha 2 (`NB3` - Đã xong 09/12)** | Đóng vòng kín **Trụ 1 (`E3b`: `Online BMA`)** trên 7 kịch bản OOD gồm `0502`; kiểm chứng **Trụ 2 (`H5`)** trên 30 ngày x 3 seed (`17321/2026/99991`) + đối chiếu Kalman SNR. | **Hoàn tất (`5h 15m`, 0 lỗi):** `p1_bma_2state` 0 trận thua (`-0.22%` 7 kịch bản); `nmindui_orig` thắng **9/9** (`100%` precision, `-0.40%`), lộ **State-Absorption** ở Kalman -> tách đôi observer. |
| **Pha 3 (`NB4` - Đã xong 09/12)** | Đóng vòng kín **Trụ 3 (`E4b`: Bisection 2 trạng thái)**, kiểm tra nhánh tuân thủ `>= 277 K` và xuất **Bảng Ablation 8 hàng chuẩn hóa OOD**. | **Hoàn tất (`6h 34m`, 0 lỗi):** Chốt thắng cổng **`07_plus_p2_occ`** (`0.01550`, `-0.64%` vs `nmindui`, `-2.20%` vs `v6`, 6W/0T/0L); P3 v1 FAIL cổng điểm/độ trễ nhưng giữ phát hiện Pareto (`-87.5%` comfort); `Spearman rho=1.0000`. *(Không dùng `submit_nb4_best_aggressive.py` do lỗi filter Cell 7 xuất nhầm `08_plus_p3_rec`.)* |
| **Pha 4 (Đang làm - `ADR-008`)** | Hợp nhất mạch `V21-V31` (`update_since_1205.zip`) với `NB1-NB4`; đóng gói/nộp sạch `07_plus_p2_occ` (hoặc tùy chọn `NB5` gọn) và hoàn thiện báo cáo 4 phần. | Tài liệu repo & `MY_CONTEXT` đồng bộ hoàn toàn; bảng kết quả minh bạch nguồn gốc, sẵn sàng viết báo cáo LaTeX & submit ứng viên nội bộ sạch. |
