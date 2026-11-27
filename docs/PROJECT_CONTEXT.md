# Project Context - NeurIPS 2026 Smart Buildings Challenge (Round 2)

Tài liệu này cung cấp đầy đủ bối cảnh kỹ thuật, định nghĩa bài toán, kiến trúc mục tiêu (**Hướng A**) và quy chuẩn thực nghiệm để mọi thành viên trong nhóm làm việc đồng bộ trên cùng một nền tảng.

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
4. **Mốc điểm tham chiếu sau reset (26/11/2026):** Baseline `pid_water` đổi từ `0.06404` (R1) lên `0.07414` (R2). Top 5 Public LB Round 2 đang ở mức **`0.00867 - 0.00884`**, trong khi các giải pháp công khai sạch ở mức `~0.0098 - 0.0105`. Khoảng trống ~12-18% này là dư địa cải tiến thực sự (không exploit).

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

## 3. Tại sao chọn Hướng A? (Giao điểm giữa Nhánh 1 và Nhánh 2)

Khảo sát 11 notebook và 15 bài báo thắng Round 1 cho thấy cộng đồng chia thành 3 hướng chính:
1. **Nhánh 1 (Residual RL trên Rule đơn giản):** Ví dụ [`survey/yes-rl-can-run-a-building-residual-ppo.ipynb`](../survey/yes-rl-can-run-a-building-residual-ppo.ipynb) dùng PPO trên nền Per-Zone PI (`0.01420` -> `0.01053` trên hóa đơn trung thực). *Ưu điểm:* học được hành vi nhìn xa nhiều bước (kể cả tích nhiệt qua đêm). *Nhược điểm:* nền rule yếu, không có mô hình nhiệt từng phòng nên phải đốt 30-40M bước rollout CPU mới rút ngắn được khoảng cách.
2. **Nhánh 2 (Online SysID + Physics-Inversion 1-Step MPC):** Ví dụ [`survey/smart-buildings-causal-adaptive-hvac.ipynb`](../survey/smart-buildings-causal-adaptive-hvac.ipynb) và lớp `SmoothRefinedRecoveryPolicy` (`0.00982 - 0.00995` sạch). *Ưu điểm:* nhận dạng nhanh động lực từng phòng bằng Online RLS, giải chính xác phân bổ vật lý cục bộ, tổng quát hóa zero-shot rất mạnh. *Nhược điểm:* **cận thị 1 bước (myopic)**, lịch pre-conditioning, biên an toàn, nhiệt độ nước và trọng số gas vẫn dựa trên luật cố định.
3. **Nhánh 3 (Pure Deep RL / Meta-Learning):** Pure Deep RL bị nghẽn CPU simulator nặng và các mở rộng kiến trúc phổ biến (GAT, history 24h, privileged critic) đều đã cho kết quả null/âm.

**Giao điểm nghiên cứu đã chốt (Hướng A - Physics-Informed Supervisory Residual RL):**
Đặt **Nhánh 2 làm tầng dưới (Base Physics-MPC)** và **Nhánh 1 làm tầng trên (Supervisory Residual RL)**, nối với nhau qua hai cơ chế cốt lõi:
1. **Physics-Informed State Representation:** Tầng RL không chỉ đọc raw sensor mà đọc trực tiếp **đặc trưng vật lý đã nhận dạng online** từ RLS ($\hat{\theta}_t$, free drift $\hat{d}_t$, sai số dự báo $e_t$, trạng thái chậm $s_{\text{slow}}$) để giảm mạnh nhu cầu mẫu huấn luyện khi gặp tòa nhà lạ.
2. **Supervisory Residual Interface (không đè cơ cấu chấp hành):** Tầng RL chỉ học hiệu chỉnh các **biến mục tiêu chiến lược đa bước** đưa vào tầng dưới (biên mục tiêu từng phòng, thời điểm/độ dốc pre-conditioning, trọng số chi phí động, nhiệt độ bồn nước), còn tầng dưới lo toàn bộ tối ưu vật lý cục bộ và ràng buộc cứng.

---

## 4. Kiến trúc hệ thống mục tiêu (Hướng A)

```mermaid
flowchart TD
    OBS["Quan sát o_t (cảm biến zone, AHU, plant, OAT, clock, occupancy)"] --> SAN["Vệ sinh dữ liệu & Bù trễ 1 bước (Observer)"]
    META["Metadata tĩnh c_e (zone_map, AHU-zone mapping, bounds)"] --> RLS["Tầng nhận dạng trực tuyến (Online Bounded RLS + Pre-fit Error)"]
    SAN --> RLS

    RLS --> FEAT["Biểu diễn vật lý chuẩn hóa (theta_hat, free_drift, error, slow_temp, clock, OAT)"]
    FEAT --> RL["Tầng trên: Supervisory Residual RL (Entity-Shared ZoneNet / AHUNet / PlantNet, zero-init)"]

    RL --> SUP["Hiệu chỉnh chiến lược có chặn: delta T_lo, delta T_hi, delta w_gas, delta T_water"]
    SUP --> MPC["Tầng dưới: Physics-Inversion 1-Step MPC (Grid Search SAT x Recirc + OFF + Near-Min Pump)"]
    RLS --> MPC

    MPC --> ACT["Hành động vật lý hợp lệ (AHU/Pump on-off, SAT, P_static, Recirc, Damper, Reheat Valve, dP_water)"]
    ACT --> ENV["Simulator Round 2 (PR #2 & PR #3)"]
    ENV --> OBS
```

### Quy ước phân tách trách nhiệm hai tầng
| Thành phần | Ai quyết định? | Lý do thiết kế |
| :--- | :--- | :--- |
| Nhận dạng tham số nhiệt từng phòng, bù trễ 1 bước | **Tầng dưới (Online RLS)** | Hội tụ nhanh trong vài giờ trên tòa nhà chưa từng thấy, không cần trọng số học trước. |
| Chọn SAT, áp suất tĩnh quạt, hồi lưu, damper, van reheat, áp suất bơm, bật/tắt AHU | **Tầng dưới (Physics-Inversion Grid Search)** | Giải chính xác bài toán khớp nối phi tuyến 1 bước; tránh hiện tượng RL tự tắt sưởi ở Fairbanks hoặc đánh nhau với vòng điều khiển dưới. |
| Dịch chuyển biên nhiệt mục tiêu $(\Delta T_{\text{lo}, z}, \Delta T_{\text{hi}, z})$ trong giờ làm & trước giờ làm | **Tầng trên (Supervisory RL)** | Khắc phục tính cận thị 1 bước: học đường cong sưởi sáng tối ưu theo quán tính từng phòng và khai thác dải tiện nghi. |
| Điều chỉnh động trọng số gas / dự trữ nhiệt bồn nước $(\Delta w_{\text{gas}}, \Delta T_{\text{water}})$ | **Tầng trên (Supervisory RL)** | Học chiến lược tích trữ nhiệt qua đêm và cân bằng điện/gas theo biến thiên khí hậu. |
| Khởi tạo tại bước train 0 | **Lớp cuối mạng RL = 0** | Đảm bảo ở bước 0 hiệu năng bằng đúng baseline tầng dưới sạch, không phá hỏng tòa nhà trong giai đoạn đầu. |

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

## 8. Lộ trình triển khai theo 4 Pha

| Pha | Mục tiêu cụ thể | Đầu ra (Deliverable) & Điều kiện qua cổng (Gate) |
| :--- | :--- | :--- |
| **Pha 0: Nền tảng & Baseline sạch R2** | Cài `starter-kit` Round 2 (PR #2, #3, #5); dựng harness chạy song song nhiều CPU cores + sinh tập val 30-60 tòa nhà; chạy baseline `causal_adaptive` và `smooth_refined_recovery` (cắt sawtooth). | Bảng điểm chuẩn Round 2 (tách 4 thành phần + theo giờ) làm mốc 0 cho toàn nhóm. |
| **Pha 1: Cổng kiểm chứng Headroom & Nâng cấp tầng dưới** | 1. Ghép các mảnh vật lý sạch (`FullRecircGrid`, `DemandTrackingWater`, `Smoothstep`, `float32` upward quant) vào `causal_adaptive`.<br>2. Chạy **Headroom Probe** (tối ưu thử các đòn bẩy supervisory trên 2-3 kịch bản đại diện Fairbanks/Atlanta/Phoenix) để đo trần cải thiện thực tế trước khi train PPO. | **Gate bắt buộc:** Xác nhận đòn bẩy supervisory có trần cải thiện thực tế đủ lớn ($\ge 3\text{-}5\%$) trên simulator Round 2 và chọn đúng tập đòn bẩy mang lại hiệu quả cao nhất. |
| **Pha 2: Tích hợp Supervisory Residual PPO (Hướng A)** | Xây dựng wrapper môi trường xuất vector đặc trưng từ Online RLS; cài đặt mạng chia sẻ thực thể (`ZoneNet`/`AHUNet`/`PlantNet`, zero-init); huấn luyện PPO đa worker trên tập lớn tòa nhà sinh ngẫu nhiên (300-1,000+ tòa nhà). | Checkpoint ổn định vượt baseline Pha 1 trên tập 30-60 tòa nhà hold-out với $|z| > 2$ và không làm xấu Fairbanks. |
| **Pha 3: Ablation, Tối ưu hóa & Báo cáo** | Chạy ablation đầy đủ (PI vs MPC gốc vs MPC nâng cấp vs Hướng A; có/không có đặc trưng RLS trong state của RL); đóng gói submission Kaggle ($\le 9$ giờ) và hoàn thiện báo cáo môn học / paper track. | Bảng ablation hoàn chỉnh, submission hợp lệ trên Round 2 LB. |
