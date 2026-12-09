# Cẩm Nang Khái Niệm & Onboarding Cho Đồng Đội (Teammate Concept Guide)

> **Dành cho ai?** Dành cho cả 3 thành viên (Đạt, Cảnh, Hùng) để nắm chắc toàn bộ các khái niệm Machine Learning và Điều khiển cốt lõi trong báo cáo cuối kỳ `INT3405E1` trước khi bắt đầu viết bài.
> **Cách trình bày:** Mỗi mô-đun trong 10 mô-đun dưới đây đi theo đúng 3 nấc: **(1) Trực giác đời thực** -> **(2) Công thức toán học gọn** -> **(3) Vai trò trong báo cáo & Lưu ý quan trọng**.

---

## Mô-đun 1: Zero-Shot Multi-Entity Hybrid POMDP & 4 Thách Thức C1-C4

### 1. Trực giác
Hãy tưởng tượng bạn là kỹ sư vận hành điều hòa (HVAC) được thả dù vào một tòa nhà văn phòng **hoàn toàn xa lạ** ở một thành phố có khí hậu bạn **chưa từng gặp** (từ Bắc Cực $-42^\circ\text{C}$ đến sa mạc $+46^\circ\text{C}$). Bạn không được luyện thử trước trên tòa nhà đó, không biết tường dày hay mỏng, không biết từng phòng đang có mấy người, nhiệt kế trong phòng báo chậm mất 5 phút, và cứ mỗi 5 phút bạn phải bấm đồng loạt hàng trăm nút bật/tắt máy lẫn vặn van gió và van nước nóng suốt 30 ngày liên tục.

Cụm từ **Zero-Shot Multi-Entity Hybrid POMDP** chính là cách gọi chuẩn xác của bài toán đó trong ML:
- **Zero-Shot:** Vào tập kiểm tra ẩn (6 tòa nhà mới x 5 khí hậu mới), bộ điều khiển bị xóa trắng trí nhớ ở $t = 0$, phải tự thích nghi ngay trong lúc vận hành.
- **Multi-Entity (Đa thực thể biến thiên):** Số phòng $V \in [30, 85]$ và số máy xử lý không khí AHU $K \in [3, 9]$ thay đổi theo từng tòa nhà; các phòng dùng chung AHU và chung 1 hệ thống nước nóng trung tâm.
- **Hybrid Action (Hành động lai):** Vừa có quyết định rời rạc (bật/tắt từng AHU và bơm nước nóng) vừa có quyết định liên tục (nhiệt độ gió cấp SAT, áp suất quạt, tỉ lệ hồi lưu, độ mở damper gió, độ mở van reheat, nhiệt độ và áp suất nước nóng).
- **POMDP (Quan sát một phần):** Ta chỉ nhận quan sát $o_t$ bị trễ và **thiếu 2 biến ẩn quan trọng nhất**: nhiệt độ khối tường/sàn bê tông ($T_m$) và số người đang ngồi trong từng phòng riêng lẻ.

### 2. Công thức toán học cốt lõi
Tại mỗi bước 5 phút ($\Delta t = 300\text{ s}$, tổng $T = 8{,}640$ bước/30 ngày), hành động $a_t = (a_t^{\text{disc}}, a_t^{\text{cont}})$ nhận phần thưởng $r_t \le 0$:
$$r_t = 0.6 \cdot p_t - 0.2 \cdot c_t - 0.2 \cdot e_t, \qquad \text{Score} = \frac{1}{|S|} \sum_{s \in S} \left| \frac{1}{T} \sum_{t=1}^{T} r_{s,t} \right| \quad (\text{càng thấp càng tốt})$$
Trong đó $p_t \le 0$ là phạt tiện nghi (chỉ tính trên phòng đang có người; bằng 0 khi tòa nhà trống), $c_t \ge 0$ là chi phí carbon, $e_t \ge 0$ là chi phí năng lượng (điện + gas). Sai lệch nhiệt độ ngoài dải tiện nghi $\delta_z$ chịu **vực thẳm phạt bậc hai không chặn trên**:
$$\text{shortfall}(\delta_z) = \begin{cases} 0, & \delta_z = 0 \\ \delta_z / 5, & 0 < \delta_z \le 5\text{ K} \\ 1 + \big((\delta_z - 5)/5\big)^2, & \delta_z > 5\text{ K} \end{cases}$$

### 3. 4 Thách thức cốt lõi (C1-C4) & Vai trò trong báo cáo
Dùng làm xương sống cho **Section 1 & Section 2**:
- **C1 (Dịch chuyển môi trường zero-shot):** Cấu trúc $(V, K)$, quán tính nhiệt và thời tiết thay đổi hoàn toàn giữa tập train và tập ẩn.
- **C2 (Quan sát một phần, biến ẩn & độ trễ):** Cảm biến nhiệt độ phòng trễ **1 hành động** ($T_{\text{meas}}(c)$ phản ánh hành động $u_{c-2}$); khối nhiệt tường $T_m$ không đo được; tổng số người toàn tòa nhà trễ **1 bước vật lý + 1 bước đồng bộ phần mềm = 2 bước tổng** và không tách theo phòng.
- **C3 (Chi phí bất đối xứng, ràng buộc cứng & nhiễu chuyển mạch):** Quạt tuân theo $P_{\text{fan}} \propto \Delta P^{1.5}$ (chạy $2000\text{ Pa}$ tốn gấp $31.6\times$ sàn $200\text{ Pa}$); bắt buộc nạp tối thiểu $30\%$ gió tươi ($r \le 0.70$); phạt lệch tiện nghi nặng gấp $15\text{-}20\times$ tiết kiệm năng lượng; chuyển mạch bật/tắt rời rạc tạo nhiễu hỗn loạn ($0.01\text{ Pa}$ cũng có thể làm lệch điểm $1\text{-}6\%$).
- **C4 (Trần tính toán trực tuyến chặt):** 30 kịch bản phải chạy offline CPU trong $\le 9$ giờ $\Rightarrow$ bộ điều khiển chỉ có ngân sách $\le 10\text{ ms/bước}$.

---

## Mô-đun 2: Kiến Trúc Điều Khiển 3 Tầng & 5 Hướng Tiếp Cận (Related Work)

### 1. Trực giác
Thay vì nhét toàn bộ bài toán vào một hộp đen, các giải pháp sạch hiệu quả nhất tách bộ điều khiển thành **3 tầng nối tiếp**:
1. **Tầng 1 - Bộ quan sát vật lý (Online System Identification):** Học trực tuyến độ nóng/lạnh nhanh chậm của từng phòng và bù trễ 1 bước cho nhiệt kế.
2. **Tầng 2 - Giám sát & Suy luận hiện diện (Latent Context Inference):** Xác định dải nhiệt mục tiêu từng phòng (tiền sưởi sáng, tắt ngày lễ, và nhận diện phòng nào buổi chiều đã trống người để nới lỏng biên nhiệt).
3. **Tầng 3 - Bộ phân bổ dạng đóng (Closed-Form Constrained Dispatch):** Với mô hình từ Tầng 1 và mục tiêu từ Tầng 2, duyệt lưới gọn $(P_{\text{static}}, T_{\text{sat}}, r)$ gồm $9 \times 10 \times 4 = 360$ điểm + phương án **TẮT (OFF)** cho từng AHU, giải **dạng đóng** lưu lượng damper và công suất cuộn sưởi từng phòng trong $< 5\text{ ms/bước}$ để cực tiểu hóa:
   $$J = w_{\text{elec}} \cdot (P_{\text{fan}} + P_{\text{chiller}}) + \sum_z Q_{\text{coil}, z} + w_{\text{comf}} \sum_z \text{miss}_z$$

### 2. Bản đồ 5 Hướng tiếp cận (5 Paradigms) cho Section 3 (Related Work)

| Hướng tiếp cận | Đại diện | Giải quyết 3 tầng ra sao? | Điểm gãy chính |
| :--- | :--- | :--- | :--- |
| **1. Phản hồi kinh điển (PI / RBC)** | `pid_water` (`0.07414`) | Bỏ qua Tầng 1-2, dùng luật phản hồi cục bộ | Dao động nhiệt lớn (`0.25-0.33 K`), không tối ưu khớp nối điện-gas. |
| **2. Model-Free / Residual RL** | Residual PPO (`0.01109` R2) | Học ngầm trong mạng neural thay cho mô hình vật lý | Nghẽn simulator CPU 97% (30-40M bước), sụp đổ ở công tắc rời rạc và tòa nhà mới (thua C1, C4). |
| **3. Black-Box Calibration (ES / CMA-ES)** | `V16/V24 ES`, `alifeofavibecoder` (`0.00946`) | Giữ nguyên công thức Tầng 1-3, dùng thuật toán tiến hóa dò 20-90 hằng số offline | Nguy cơ học tủ (overfit) vào tập dùng để dò hằng số; không nâng cấp cấu trúc mô hình. |
| **4. Hoạch định số (LP / Nonlinear MPC)** | Hourly LP-MPC, Differentiable MPC | Tối ưu nhiều bước tương lai cùng lúc | Quá chậm (`~2.8 s/lần`, phá trần 9h CPU) hoặc đòi hỏi simulator khả vi chuẩn. |
| **5. Online Grey-Box SysID + Physics-Inversion** | `v6` (`0.00994`), `nmindui` (`0.00953`), Shieh & Fu (`0.00863`), **Nhóm mình** | Học trực tuyến phương trình vật lý gọn + giải phân bổ dạng đóng trong `< 5 ms` | Giải trực tiếp C1 & C4, nhưng vướng **2 điểm mù**: Bias-Variance theo quy mô phòng và xung đột giữa thích nghi nhanh với dò sự kiện ẩn -> **Chính là nơi đóng góp của báo cáo đặt vào.** |

---

## Mô-đun 3: Mô Hình Cân Bằng Nhiệt Vật Lý (`M1`, `M2`, `M3`) & Khối Nhiệt Ẩn $T_m$

### 1. Trực giác
Tại sao khi trời $-30^\circ\text{C}$, tắt sưởi ban đêm rồi sáng bật lên không khí ấm rất nhanh, nhưng hễ tắt quạt là nhiệt độ phòng lại tụt mạnh? Bởi vì mỗi phòng có **2 kho chứa nhiệt**:
- **Không khí ($T_a$):** Nhẹ, nhiệt dung nhỏ, nóng/lạnh vù vù. Cảm biến trên tường chỉ đo được $T_a$.
- **Khối nhiệt kết cấu ($T_m$ - tường, sàn bê tông, bàn ghế):** Rất nặng, tích và tỏa nhiệt chậm hàng chục giờ. Simulator **không cấp cảm biến đo $T_m$** (nó là biến trạng thái ẩn - *latent state*), nhưng tường lạnh luôn kéo nhiệt độ không khí đi xuống.

So sánh 3 đời mô hình nhiệt trong dự án:
- **`M1` (`v6` RLS 1 trạng thái):** Hồi quy tuyến tính 6 tham số trên $\Delta T_a$, xấp xỉ tường bằng trung bình trượt đơn giản, không có hệ phương trình 2 trạng thái tường minh.
- **`M2` (Heat-Balance gọn của `nmindui`):** Rất gọn và "lì". Cố định hệ số gắn kết tường $\kappa_z$ theo diện tích sàn, cập nhật $T_m$ bằng trung bình trượt siêu chậm cố định (`0.022`), online chủ yếu chỉnh tải nhiễu $L_z$ và độ nhạy $g_z$ chậm. Ưu điểm: **cực vững trên phòng lớn**; nhược điểm: chậm thích nghi ở phòng nhỏ và không tách mất nhiệt trực tiếp ra ngoài trời.
- **`M3` (2 trạng thái MAP-RLS + Kalman 2x2 của nhóm):** Mô hình hóa đồng thời phương trình không khí $T_a$ (có đủ HVAC, tổn thất vỏ ra ngoài trời $T_{\text{oat}}$, trao đổi với tường $T_m$, và tải nền/ngày) lẫn phương trình tiến hóa khối nhiệt ẩn $T_m$.

### 2. Công thức toán học cốt lõi
**Mô hình `M2`:**
$$T_{a, t+1} = \frac{T_{a,t} + g_z \big(Q_{\text{coil},t} + G_{z,t} T_{\text{sa},t} + \kappa_z T_{m,t} + L_z(m_t)\big)}{1 + g_z (G_{z,t} + \kappa_z)}, \qquad T_{m, t+1} = T_{m,t} + 0.022\,(T_{a,t} - T_{m,t})$$

**Mô hình `M3`:**
$$T_{a, t+1} = \frac{T_{a,t} + g_z\big(G_{z,t} T_{\text{sa},t} + Q_{\text{coil},t}\big) + c_{\text{ext}}\, T_{\text{oat},t} + c_{\text{am}}\, T_{m,t} + q_{\text{base}}(m_t)}{1 + g_z G_{z,t} + c_{\text{ext}} + c_{\text{am}}}$$
$$T_{m, t+1} = (1 - \alpha_m - \alpha_{me})\, T_{m,t} + \alpha_m\, T_{a,t} + \alpha_{me}\, T_{\text{oat},t}$$
(với $\alpha_m = 0.018$, $\alpha_{me} = 0.0025$; $G_{z,t}$ là độ dẫn nhiệt luồng gió cấp; $m_t \in \{0, 1\}$ là cờ chế độ có người).

### 3. Vai trò trong báo cáo & Số liệu mở vòng (`NB2 G3a`)
Trên kiểm định mở vòng 12 bước (1 giờ tới, 7 kịch bản x 14 ngày): `M0` (không học) đạt RMSE **`2.5147 K`**; `M1` (`v6`) đạt **`0.3320 K`**; `M2` (`nmindui`) đạt **`0.2574 K`** (phòng nhỏ `0.3741 K`, **phòng lớn `0.1416 K`**); `M3` đạt **`0.2256 K`** (**phòng nhỏ `0.2529 K`**, phòng lớn `0.1915 K`, cắt >90% sai số so với `M0`). Chính kết quả lệch pha phòng nhỏ vs phòng lớn này là động lực trực tiếp cho Mô-đun 5!

---

## Mô-đun 4: MAP-RLS (5 Tham Số) + Bộ Lọc Kalman 2x2

### 1. Trực giác
Trong `M3`, ta cần ước lượng đồng thời hai thứ ngay khi tòa nhà đang chạy:
1. **5 hằng số vật lý đặc trưng của từng phòng ($\theta_z$):** Dùng **MAP-RLS** (Bình phương tối thiểu đệ quy có tiên nghiệm MAP) để cập nhật nhẹ nhàng sau mỗi bước 5 phút mà không cần lưu lịch sử lớn.
2. **Trạng thái tức thời của không khí và tường ($[T_a, T_m]$):** Dùng **Bộ lọc Kalman 2x2** theo nhịp *Dự đoán bằng vật lý -> Sửa lại bằng nhiệt kế*. Khi nhiệt kế đo thấy không khí lạnh hơn dự báo, thông qua độ tương quan chéo $P_{01}$, Kalman sửa luôn ước lượng nhiệt độ tường ẩn $T_m$.

**Vì sao cần Scale-Adaptive MAP-RLS thay vì RLS thô?**
Ở phòng rất lớn (diện tích rộng, nhiệt độ nhích chậm, tín hiệu kích thích yếu), RLS thô 5 tham số dễ bị phình phương sai và nhảy loạn theo nhiễu (thực tế trên tòa nhà lớn `building_0502`, `rls2_raw` nổ sai số lên `0.0806 K` làm tổng loss tệ đi `+0.64%`). Nhóm giải quyết bằng 4 khóa thích nghi theo quy mô diện tích $s_z = \text{clip}(A_z/100, 0.25, 4.0)$:
- Khởi tạo từ tiên nghiệm hình học mặt bằng ($\theta_{0,z}$).
- Ma trận bất định ban đầu co theo quy mô: $P_{0,z} = P_{\text{base}} / \sqrt{s_z}$ (phòng lớn tin tiên nghiệm hơn).
- **Quên có điều kiện (Conditional Forgetting):** chỉ dùng $\lambda = 0.996$ khi kích thích đủ mạnh ($x_z^T P_z x_z > 10^{-4} s_z$); khi phòng im ắng thì giữ $\lambda = 1.0$.
- **Co hồi MAP (Ridge Shrinkage về $\theta_{0,z}$)** có điều kiện kích thích + chặn hộp vật lý + khóa chuẩn $\|P\|_\infty \le 20$.

### 2. Công thức toán học cốt lõi
Vector 5 đặc trưng hồi quy và 5 tham số $\theta_z \in \mathbb{R}^5$:
$$x_{z,t} = \left[\frac{G_z(T_{\text{sa}} - T_{a,t}) + Q_{\text{coil}}}{1000},\; \frac{T_{\text{oat}} - T_{a,t}}{20},\; \frac{T_{m,t-1} - T_{a,t}}{5},\; 1,\; m_t \right]^T$$
$$\theta_z = \big[1000\,g_z,\; 20\,c_{\text{ext}},\; 5\,c_{\text{am}},\; q_0,\; q_{\text{mode}}\big]^T$$

Cập nhật MAP-RLS (với sai số $e_{\text{rls}} = \Delta T_a - b_z - x_z^T \theta_z$):
$$K_{\text{rls}} = \frac{P_z x_z}{\lambda_z + x_z^T P_z x_z}, \qquad \tilde{\theta}_z = \theta_z + K_{\text{rls}}\, e_{\text{rls}} - \rho_z (\tilde{\theta}_z - \theta_{0,z}), \qquad P_z \leftarrow \frac{P_z - K_{\text{rls}} (P_z x_z)^T}{\lambda_z}$$

Cập nhật Bộ lọc Kalman 2x2 cho $\mathbf{x}_t = [T_{a,t}, T_{m,t}]^T$ (quan sát $H = [1, 0]$):
$$K_{\text{kf}} = \frac{1}{P_{00}^- + R_{\text{kf}}} \begin{bmatrix} P_{00}^- \\ P_{01}^- \end{bmatrix}, \qquad \hat{\mathbf{x}}_{t|t} = \hat{\mathbf{x}}_{t|t-1} + K_{\text{kf}} \big(T_{\text{meas},t} - \hat{T}_{a, t|t-1}\big)$$

### 3. Vai trò trong báo cáo
Nằm ở **Section 4.2 & 6.2**: giải thích vì sao nhận dạng trực tuyến 2 trạng thái ngây thơ (`rls2_raw`) thất bại trên tòa nhà lớn lạ, còn điều chuẩn thích nghi quy mô (`rls2_adapt`) khống chế được độ nổ (`0.0806 K -> 0.0353 K`).

---

## Mô-đun 5: Đánh Đổi Bias-Variance Theo Quy Mô Phòng & Online Prequential BMA

### 1. Trực giác
Ngay cả khi đã điều chuẩn MAP-RLS, ta vẫn gặp **đánh đổi Bias-Variance kinh điển theo diện tích phòng**:
- **Phòng nhỏ:** Nhiệt độ nhạy, chịu ảnh hưởng mạnh của tường -> mô hình đơn giản `M2` bị **High Bias** (`0.0492 K`), còn `M3` thắng rõ (`0.0330 K`).
- **Phòng lớn:** Nhiệt độ đổi chậm, nhiễu tương đối cao -> mô hình 5 tham số `M3` dễ chịu **High Variance**, còn `M2` gọn nhẹ vững hơn (`0.0230 K` vs `rls2_raw 0.0279 K`).

**Giải pháp - Online Prequential Bayesian Model Averaging (BMA):** Cho cả `M2` và `M3` chạy song song như 2 chuyên gia. Trước khi biết kết quả bước mới (*prequential*), đo xem chuyên gia nào vừa dự đoán chuẩn hơn ở **chính phòng đó**, rồi cập nhật trọng số tin cậy $w_{3,z} \in [0.05, 0.95]$ liên tục. Không cần biết trước cấu trúc tòa nhà, BMA tự dồn trọng số về `M3` ở phòng nhỏ và về `M2` ở phòng lớn.

### 2. Công thức toán học cốt lõi
- **Khởi tạo theo quy mô phòng:** $w_{3,z}^{(0)} = \frac{1}{1 + s_z}$ (phòng nhỏ ưu tiên `M3`, phòng lớn ưu tiên `M2`).
- **Theo dõi sai số prequential nhân quả:** $\text{MSE}_{m,z}^{(t)} = 0.96\,\text{MSE}_{m,z}^{(t-1)} + 0.04\,\big(e_{m,z}^{(t)}\big)^2$ với $m \in \{2, 3\}$.
- **Cập nhật trọng số:**
  - *Phiên bản v1 (trong NB3/NB4):* tỷ số nghịch đảo có sàn làm mượt $w_{3,z}^{\text{raw}} = \frac{\text{MSE}_2 + 10^{-4}}{\text{MSE}_2 + \text{MSE}_3 + 2\cdot 10^{-4}}$ (kiểm toán kỹ thuật chỉ ra sàn $10^{-4}$ nén trọng số vào dải hẹp `0.45-0.51`).
  - *Phiên bản v2 nâng cấp (theo `EXPERIMENT_DESIGN_2_3_DAYS.md`):* **Exponential/Softmax Prequential BMA** (Hedge log-likelihood bất biến thang đo) giúp tách trọng số rõ ràng hơn theo cỡ phòng.
- **Trộn tham số hiệu dụng đúng miền vật lý đưa vào Dispatch:**
  $$g_{\text{eff}} = (1 - w_{3,z}) g_2 + w_{3,z} g_3, \qquad \text{tie}_{\text{eff}} = \frac{(1 - w_{3,z}) g_2 \text{tie}_2 + w_{3,z} g_3 \text{tie}_3}{g_{\text{eff}}}, \qquad \text{pull}_{\text{eff}} = \frac{(1 - w_{3,z}) g_2 \text{pull}_2 + w_{3,z} g_3 \text{pull}_3}{g_{\text{eff}}}$$

### 3. Vai trò trong báo cáo
Đây là **nửa đầu (A)** của đóng góp kiến trúc chính (**Section 4.3 & 6.2**). Trên NB3/NB4, `Online BMA` đạt `rmse1_eff = 0.0269 K` (thấp hơn cả `M2` `0.0348 K` và `M3` `0.0276 K`), đạt **0 trận thua** trên cả 7 kịch bản NB3 (`-0.22%`, 5W/2T/0L) lẫn 6 kịch bản NB4 (`-0.34%`, 5W/1T/0L), và sẽ được kiểm chứng tiếp trên 12 tòa nhà mới (`OOD-12`) trước các baseline `Static 50/50`, `Static ScalePrior` và `Hard Size-Switch`.

---

## Mô-đun 6: Cảm Nhận Rời Phòng Qua Tín Hiệu Nhiệt (Occupancy Departure Sensing)

### 1. Trực giác
Mỗi người ngồi trong phòng tỏa ra khoảng **$70\text{ W}$ nhiệt cảm** (như một bóng đèn sợi đốt). Ta không có cảm biến đếm người trong từng phòng, chỉ có đồng hồ đếm tổng số người toàn tòa nhà tại cửa chính. Khi tổng số người giảm đi 1 vào buổi chiều ($\Delta N = -1$), phòng có người vừa rời đi sẽ lập tức **mất đột ngột $70\text{ W}$**, khiến nhiệt độ thực tụt nhẹ khoảng **$0.06\text{-}0.07\text{ K}$** so với dự đoán vật lý! Nếu đếm đủ số người đã rời bằng sức chứa tối đa của phòng, ta **nhả phòng** (nới biên nhiệt) để tiết kiệm năng lượng phần còn lại của buổi chiều.

**Rủi ro bất đối xứng 15-20x:** Nếu đoán nhầm và tắt điều hòa phòng vẫn còn người, mức phạt tiện nghi đắt gấp **$15\text{-}20\times$** tiền tiết kiệm được khi thả đúng 1 phòng trống. Vì vậy mọi thuật toán đoán xác suất mềm (`V25`, precision `94%`) đều làm tổng điểm tệ đi **`+3.31%` đến `+6.23%`** (LB `0.01036`). Hệ thống bắt buộc phải đạt **precision $> 99\%$**.

### 2. Công thức toán học cốt lõi (5 bước Quy gán Chặt)
1. **Đồng bộ trễ 2 bước:** Tính $\Delta N = N(c-1) - N(c-2)$ để khớp pha với phần dư nhiệt $e_z(c)$ (phản ánh khoảng $c-2 \to c-1$).
2. **Quy đổi phần dư (Innovation) sang đơn vị số người:** $r_z = \text{sign}(\Delta N) \cdot \frac{e_z}{70 \cdot \text{sens}_z}$.
3. **Khử nhiễu đồng pha theo trung vị nhóm AHU:** Trừ trung vị của nhóm phòng dùng chung AHU ($s_z = r_z - \text{median}_{j \in \text{AHU}(z)}(r_j)$) để xóa sạch biến động nhiệt độ gió cấp hoặc thời tiết.
4. **Hiệu chuẩn chữ ký 1 người trực tuyến:** Ở các sự kiện đơn lẻ $|\Delta N| = 1$, chỉ nhận mẫu khi đỉnh lớn nhất vượt xa nhiễu nền ($\sigma_{\text{MAD}} = 1.4826 \cdot \text{median}|s_j|$, yêu cầu **SNR $> 8$** và gấp $> 3\times$ phòng đứng nhì).
5. **Quy gán chặt:** Sau $\ge 8$ mẫu, chuẩn hóa $p_z = s_z / \text{median}(\text{samples})$. **Từ chối cả bước** nếu nhiễu nền $> 0.30$, có phòng rơi vào vùng xám $(0.45, 0.62)$, tổng số người gán không khớp $|\Delta N|$, hoặc vượt sức chứa $\lceil N_{\text{peak}}/V \rceil$. Chỉ nhả phòng khi số lượt rời đạt sức chứa; nếu buổi chiều có người quay lại thì hủy thả cả ngày.

### 3. Thang 4 tầng Quan sát Hiện diện (Section 6.3)
1. **Tầng 1 (Vòng PI nhiễu - `E0`):** Nhiễu nhiệt `0.25-0.33 K` nuốt tín hiệu `0.06 K` $\Rightarrow$ `AUC 0.48-0.59` (bất khả quan sát).
2. **Tầng 2 (Suy luận xác suất mềm - `V25`):** Precision `0.94` vẫn gây `+3.31%` / LB `0.01036` do bất đối xứng phạt `15-20x`.
3. **Tầng 3 (Bộ lọc Kalman nhanh ghép cặp - `p2_kalman_occ`):** SNR tụt còn `8.43-10.12`, phát sinh `0.5-2.2%` thả nhầm.
4. **Tầng 4 (Bộ quan sát `M2` tách rời + Quy gán chặt):** SNR `12.04-17.60`, **`100.0%` precision / `0.0%` false-release** qua 9/9 lượt đa seed (`76,239` zone-step).

---

## Mô-đun 7: State-Absorption (Innovation Masking) & Decoupled Dual-Observer

### 1. Trực giác
Trực giác ban đầu ai cũng nghĩ: *"Vì `M3` (Kalman 2x2) dự báo nhiệt độ chuẩn hơn `M2`, đưa sai số của `M3` đi dò người rời phòng chắc chắn sẽ còn tốt hơn!"* **Thực tế chứng minh điều ngược lại hoàn toàn.**

Hãy tưởng tượng một chiếc cân dùng để phát hiện có ai vừa nhấc một quả táo 70 gam ra khỏi bàn:
- **`M2` giống chiếc cân cứng cố định:** Khi quả táo biến mất, kim cân giật mạnh -> tạo đỉnh phần dư nhọn, SNR cực cao (`12.04-17.60`).
- **`M3` (Kalman 2x2 + 5 tham số RLS) giống chiếc cân tự động cân chỉnh về 0 cực nhanh:** Vừa thấy phòng tụt nhiệt nhẹ, Kalman lập tức điều chỉnh biến tường ẩn $T_m$ và bias để "tự giải thích" độ lệch đó. Nó đã **hấp thụ mất tín hiệu 70 W vào trạng thái ẩn** - trong Lý thuyết Điều khiển & Phát hiện Lỗi (*Fault Detection*), đây là hiệu ứng kinh điển **State-Absorption / Innovation Masking** (đánh đổi giữa *bám trạng thái* và *phát hiện bất thường*).

**Giải pháp - Kiến trúc Decoupled Dual-Observer (Bộ quan sát Kép Tách rời):**
Không ép 1 bộ quan sát làm 2 việc mâu thuẫn nhau, mà tách thành 2 nhánh chạy song song từ cùng một dữ liệu cảm biến (chi phí thêm gần bằng `0` vì `M2` vốn đã chạy trong BMA):
$$\begin{cases}
\text{Nhánh Điều khiển:} & \text{Online BMA}(M_2, M_3) \;\longrightarrow\; (g_{\text{eff}}, \text{tie}_{\text{eff}}, \text{pull}_{\text{eff}}) \;\longrightarrow\; \text{Dispatch} \\
\text{Nhánh Cảm nhận:} & \text{Observer } M_2 \text{ chậm} \;\longrightarrow\; (e_{M2}, \text{sens}_{M2}) \;\longrightarrow\; \text{Strict Crediting} \;\longrightarrow\; \text{Release Mask}
\end{cases}$$

### 2. Vai trò trong báo cáo & Lưu ý quan trọng
Đây là **nửa sau (B)** gắn chặt với **(A)** thành 1 đóng góp kiến trúc hoàn chỉnh (**Section 4.4 & 6.3**). Trên kiểm định 3 seed độc lập (`NB3 Block B`), `M2` tách rời thắng **9/9** (`-0.40%` dScore, mean `-0.77%`, `p = 0.0039`, `100.0%` precision) trong khi `p2_kalman_occ` bị rớt còn `-0.17%` với `0.5-2.2%` false-release. *(Lưu ý: Trong bộ chạy sắp tới `NB6B`, ta sẽ kiểm chứng thêm đối chứng `Coupled BMA->BMA` để chứng minh tách đôi vượt trội ngay cả so với dùng chính phần dư BMA.)*

---

## Mô-đun 8: `alifeofavibecoder` / `RegimeHBD` & CMA-ES (5 Nhóm Vật Lý + Khóa 45 Phút)

### 1. Trực giác
Notebook giữ mốc LB `0.00946` hiện tại của đội (`alifeofavibecoder`) không hề đổi thuật toán của `nmindui`: dòng 1-581 giống hệt từng byte, chỉ bọc thêm lớp `RegimeHBD` dùng thuật toán tiến hóa hộp đen **CMA-ES** tinh chỉnh 23 hằng số và chia 2 miền `mild`/`cold` theo trung bình trượt 24 giờ của nhiệt độ ngoài trời tại ngưỡng **$-16^\circ\text{C}$** (hysteresis $4\text{ K}$).

### 2. Phát hiện giải phẫu quan trọng
- **19/23 hằng số giống hệt nhau** ở cả `mild` và `cold` (gom thành 4 nhóm: nén biên an toàn `BASE_MARGIN: 0.06 -> 0.0`, tăng tốc observer `DISTURBANCE_RATE: 0.50 -> 0.847`, nhả phòng sâu `3.0 -> 7.15 K` & xác nhận ngày trống trong 15 phút, tối ưu nước nóng `319.85 K` & trọng số điện `2.23`).
- **Chỉ 4 hằng số tiền sưởi (`LEAD_*`) khác nhau**, và trong miền `mild`, CMA-ES đặt `LEAD_HOURS_PER_K = 0.0`, `LEAD_BASE = 0.13784`, `LEAD_MIN = 0.7458 h`:
  $$(0.13784 + 0.0 \cdot \max(\text{gap}, 0)) \cdot s_{\text{lead}} \le 0.13784 \times 4.0 = 0.5514\text{ h} < 0.7458\text{ h} = \text{LEAD\_MIN}$$
  $\Rightarrow$ Trong toàn bộ miền `mild` ($> -16^\circ\text{C}$), thời gian tiền sưởi bị **khóa chết ở đúng 44.75 phút**, vô hiệu hóa hoàn toàn cả độ chênh nhiệt `gap` lẫn hệ số tự học `lead_scale`!

### 3. Vai trò trong báo cáo
Dùng trong **Section 3 (Related Work - Paradigm 3)**, **Section 6.1 (Offline Calibration vs Online Adaptation)** và **Appendix B**. Nhắc nhở quan trọng cho đồng đội: **tuyệt đối ghi rõ đây là công trình công khai được tái lập và kiểm toán**, không nhận vơ làm phương pháp của nhóm.

---

## Mô-đun 9: Saturation Trap & Reward Misalignment (Tiểu Mục Error Analysis)

### 1. Trực giác
Khi nhóm thử thêm bộ lập lịch sưởi sớm bằng thuật toán chia đôi *bisection* 2 trạng thái (**Pillar 3**), hai hiện tượng ngược trực giác xuất hiện:
1. **Saturation Metric Trap (Bẫy đo lường khi bão hòa):** Ở trời cực lạnh (`fairbanks_1`), cuộn sưởi chạm trần công suất. Bật sớm giúp cứu `1.26 K` tiện nghi, nhưng nếu hàm chấm mở vòng chỉ cộng năng lượng+carbon thì báo lỗi giả `+17.55%`!
2. **Reward Misalignment (Lệch pha hàm thưởng):** Trong vòng kín (`NB4`), bộ lập lịch cắt tới **`87.5%` phạt tiện nghi** (kéo biên xấu nhất của tòa nhà lớn `0502` từ `-14.20 K` lên `-6.98 K`), nhưng **tổng điểm cuộc thi lại tệ hơn** (`+0.33%` trên 6 kịch bản, `+8.86%` trên `0502`)! Ngược lại, chiến lược khởi động trễ (`V30 OptStart`) chấp nhận tăng nhẹ phạt tiện nghi (`+0.59/+1.38 pp`) để tiết kiệm carbon lại giảm tổng điểm `-0.831%`.

### 2. Công thức giải thích
$$\Delta L_{\text{total}} = \underbrace{0.6\,\Delta \ell^{\text{comf}}}_{< 0 \text{ (cứu 1-2 phòng góc)}} + \underbrace{0.2\,\Delta \ell^{\text{ener}} + 0.2\,\Delta \ell^{\text{carb}}}_{> 0 \text{ (chạy cả AHU 10 phòng + 30\% gió } -35^\circ\text{C)}}$$
Vì mỗi AHU cấp gió chung cho tối đa 10 phòng và bắt buộc nạp $30\%$ gió Bắc Cực, chi phí đốt gas để cứu vài phòng bão hòa lớn hơn phần phạt tiện nghi tiết kiệm được dưới trọng số `0.6 / 0.2 / 0.2`.

### 3. Vai trò trong báo cáo
**KHÔNG đặt là đóng góp mới chính.** Chỉ viết 1 tiểu mục ngắn ở **Section 7.1 (Error Analysis)** + **Fig. 4** (Pareto), đẩy toàn bộ thuật toán bisection xuống **Appendix C**.

---

## Mô-đun 10: Giao Thức Đánh Giá Hai Chân (Public LB + `OOD-12` + Sàn Nhiễu `A0`)

### 1. Trực giác & Vì sao phải có đủ 2 chân?
- **Chân 1 - Public Leaderboard (Kaggle):** Bắt buộc để so sánh công bằng với các đội khác trên cùng đề thi ẩn của ban tổ chức. Nhưng Kaggle chỉ trả về đúng 1 con số tổng, giấu toàn bộ log bên trong.
- **Chân 2 - Kiểm định nội bộ có kiểm soát (`OOD-12` + Đa seed + Sàn nhiễu `A0`):**
  - Sinh **12 tòa nhà hoàn toàn mới** chưa từng xuất hiện trong tập train, trải đều 6 khí hậu (30 ngày/kịch bản), khóa đơn luồng tính toán để tái lập tuyệt đối.
  - Kiểm định trên **3 seed hiện diện độc lập** (`17321`, `2026`, `99991`) vì ban tổ chức sẽ chạy lại bài cuối bằng seed mới.
  - **Sàn nhiễu chuyển mạch `A0` (`0.01 Pa`):** Cộng một nhiễu cực nhỏ vô nghĩa về vật lý (`0.01 Pa`) vào áp suất quạt để đo độ dao động nền $\sigma_{A0}$ do chuyển mạch bật/tắt gây ra. Cải tiến chỉ thật sự có nghĩa khi vượt $2\,\sigma_{A0}$.

### 2. Ba thước đo thống kê cốt lõi (Section 5)
Với mức cải thiện tương đối từng kịch bản $\Delta_i = \frac{L_i^{\text{cand}} - L_i^{\text{base}}}{L_i^{\text{base}}} \times 100\%$ (âm là tốt hơn):
1. **Paired Bootstrap 95% CI:** Lấy mẫu lặp lại có hoàn lại hàng nghìn lần để ước lượng khoảng tin cậy $[\text{CI}_{\text{lo}}, \text{CI}_{\text{hi}}]$ mà không cần giả định phân phối chuẩn. Đạt cổng khi $\text{CI}_{\text{hi}} < 0$.
2. **Two-Sided Sign Test ($p_{\text{sign}}$):** Đếm số kịch bản thắng $W$ trên tổng số kịch bản không hòa $n = W + L$ theo nhị thức $\text{Binomial}(n, 0.5)$:
   $$p_{\text{sign}} = 2 \sum_{k=W}^{n} \binom{n}{k} 0.5^n$$
   (Ví dụ: thắng `9/9` đa seed cho $p_{\text{sign}} = 0.0039 < 0.01$, chống "ăn may 1 kịch bản").
3. **Spearman Rank Correlation ($\rho$):** Đo xem thứ tự xếp hạng các bộ điều khiển trên tập kiểm định cục bộ có khớp với thứ tự Public LB hay không ($\rho = 1 - \frac{6\sum d_j^2}{M(M^2-1)}$). Mục tiêu đạt $\rho \ge 0.94$ trên đủ 6 mốc LB thật (bao gồm cả `nmindui_orig` `occ=True` và `alifeofavibecoder` `0.00946`).

*(Lưu ý khi đọc số liệu cũ NB4: bảng NB4 cũ lấy `05_nmindui_base` chạy `occ=False` nên mức `-0.64%` của `07_plus_p2_occ` đã bao gồm công của `occ=True`; bộ chạy `NB5-NB7` sắp tới sẽ lấy `nmindui_orig (occ=True)` làm gốc công bằng duy nhất để điền bảng chính thức của báo cáo.)*
