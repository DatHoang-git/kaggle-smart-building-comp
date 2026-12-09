# Project Context - NeurIPS 2026 Smart Buildings Challenge (Round 2)

Tài liệu này cung cấp đầy đủ bối cảnh kỹ thuật, định nghĩa bài toán, kiến trúc mục tiêu (**Online Statistical Learning & Latent-State Inference trên nền Physics Dispatch**, đã thay thế Hướng A Residual PPO theo `ADR-007`) và quy chuẩn thực nghiệm để mọi thành viên trong nhóm làm việc đồng bộ trên cùng một nền tảng.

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

## 3. Định vị Kiến trúc Hiện tại (Cập nhật 08/12/2026 theo ADR-007)

Khảo sát và chuỗi thí nghiệm của nhóm (`00..06`, `E0`, `NB1`, `NB2`) cho thấy cộng đồng chia thành 3 hướng chính:
1. **Nhánh 1 (Residual RL trên Rule đơn giản):** Ví dụ [`survey/yes-rl-can-run-a-building-residual-ppo.ipynb`](../survey/yes-rl-can-run-a-building-residual-ppo.ipynb) đạt `0.01053` R1 / `0.01109` R2, nhưng nghẽn simulator CPU 97% (cần 30-40M bước rollout) và các mở rộng phổ biến (GAT, history 24h, privileged critic) đều cho kết quả null/âm. Thử nghiệm `ES Residual V16` của chính nhóm thắng local `-1.7%` nhưng trượt LB (`0.00998` vs `0.00994`).
2. **Nhánh 2 (Online SysID + Heat-Balance Dispatch):** Nổi bật là `v6` (`AdaptiveHVACPolicy`, `0.00994`) và đặc biệt là `HeatBalanceDispatchPolicy` (`nmindui`, `0.00953` R2 LB). Nhóm đã xác nhận `nmindui` thắng `v6` 6/6 kịch bản 30 ngày (`-1.90%` dScore, nhanh hơn ~1.7x) và nâng `nmindui` làm nền B0 sạch.
3. **Hướng đã dừng (Hướng A cũ - Supervisory Residual PPO):** Do rubric đồ án `INT3405E1` chỉ tính `5/30` điểm LB (~`25/30` điểm ở hiểu bài toán, giả thuyết và trình bày) và chi phí rollout CPU quá lớn, theo **ADR-007**, nhóm dừng hẳn Hướng A RL để tập trung vào **3 Trụ cột Học thống kê Trực tuyến & Tối ưu Vật lý**.

**Kiến trúc 3 Trụ cột trên nền `HeatBalanceDispatchPolicy`:**
1. **Trụ 1 - Học không gian trạng thái 2 trạng thái thích nghi quy mô (`ScaleAdaptive2StatePolicy` / `E3b`):** Giải quyết đánh đổi Bias-Variance giữa mô hình gọn `M2` (thắng phòng lớn `0.1416 K`) và mô hình 2 trạng thái `M3` (Kalman 2x2 + Bounded RLS, thắng phòng nhỏ `0.2529 K`) bằng điều chuẩn MAP theo diện tích phòng và trộn mô hình trực tuyến **Online BMA** dựa trên prequential MSE.
2. **Trụ 2 - Giải mã Nghịch lý Quan sát biến ẩn Occupancy (`H5` đa seed + Kalman SNR):** Kiểm chứng bộ dò rời phòng theo phần dư nhiệt + khử common-mode AHU trên 30 ngày x 3 seed occupancy độc lập, đồng thời đo xem innovation từ Kalman 2 trạng thái có làm tăng SNR/precision so với `M2` hay không.
3. **Trụ 3 - Lập lịch phục hồi năng lượng tối thiểu theo nhóm AHU (`RecoveryScheduledPolicy` / `E4b`):** Khai thác luật cấp nhiệt khi lạnh bằng bisection trên mô hình 2 trạng thái (hàm mục tiêu tính đủ comfort để tránh *Saturation Metric Trap*, cache 30 phút để đạt độ trễ `< 1 ms/bước`).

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
| **Pha 2 (`NB3` - Đã lên lịch)** | Đóng vòng kín **Trụ 1 (`E3b`: Scale-Adaptive 2-State RLS + Kalman & Online BMA)** trên 30 ngày OOD + tòa sinh mới `0502`; kiểm chứng **Trụ 2 (`H5`)** trên 30 ngày x 3 seed occupancy độc lập + Kalman innovation SNR + precision/recall. | Khóa cấu hình observer tốt nhất và phán quyết dứt khoát cho H5 đa seed. |
| **Pha 3 (`NB4` - Đã lên lịch)** | Đóng vòng kín **Trụ 3 (`E4b`: Per-AHU Recovery Bisection)** có cache `< 1 ms/bước` + hàm mục tiêu đủ comfort; kiểm chứng tách biệt `nmindui + P3` và nhánh tuân thủ `>= 277 K`; xuất **Bảng Ablation 8 hàng chuẩn hóa OOD** (`csv/json/LaTeX booktabs`). | Hoàn thiện toàn bộ số liệu cho báo cáo 4 phần đồ án `INT3405E1` & 2 submission (`aggressive`/`compliant`). |
