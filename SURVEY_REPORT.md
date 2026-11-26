# Báo Cáo Khảo Sát Toàn Diện: NeurIPS 2026 Smart Buildings Challenge

> **Phạm vi khảo sát:** Tổng hợp trực tiếp từ trang cuộc thi Kaggle (Overview, Data, Rules, Leaderboard sau reset Round 2, Top 20 Code, Top 17 Discussion, danh sách 15 bài báo thắng giải Round 1 — truy xuất ngày 26/11/2026) kết hợp với **kiểm toán mã nguồn chi tiết toàn bộ 11 notebook** trong thư mục [survey](file:///mnt/lamviec/PROJECTS/ML/survey).

> [!CAUTION]
> **CẢNH BÁO QUAN TRỌNG NHẤT TRƯỚC KHI BẮT ĐẦU (Bước ngoặt Round 2 — 18/11/2026):**
> Ban tổ chức vừa phát hành **bản vá simulator Round 2** (Starter-Kit **PR #2** & **PR #3**) và **xóa toàn bộ Leaderboard (LB) cũ**.
> - **Bug #1 (PR #2 — Boiler Tank Billing Exploit):** Simulator Round 1 tính tiền gas bằng $0$ khi `supply_water_temperature_setpoint <= return_water_temp`, trong khi cuộn sưởi VAV vẫn hút nhiệt từ nhiệt độ *thực* của bồn nước (chỉ suy giảm cố định $0.1\text{ K/phút}$). Nhấp nhả setpoint hình răng cưa (*sawtooth* $350\text{ K} \leftrightarrow 310\text{ K}$ hoặc $290\text{ K}$) tạo ra **~22% điểm ảo** (các notebook `0.00618 – 0.00770` ở Round 1). PR #2 đã sửa bồn nước thành cân bằng năng lượng thật và tính gas theo nhiệt đốt thực tế.
> - **Bug #2 (PR #3 — Return-Air Mixing Imbalance):** Simulator Round 1 trộn khí hồi AHU theo *diện tích sàn* thay vì *lưu lượng khối khí* ($\dot{m}$), gây sai lệch công suất hàng kW khi độ mở damper giữa các phòng khác nhau.
> - **Hệ quả trực tiếp đối với 11 notebook bạn đã tải:** **5/11 notebook** đạt điểm LB Round 1 cao nhất (`0.00618 – 0.00884`) **có chứa hoặc phụ thuộc nặng vào lỗi kế toán bồn nước Round 1** (chi tiết phân loại Sạch vs Lỗi thời ở Mục 4). Nếu không phát hiện điểm này, bạn sẽ mất nhiều tuần xây baseline trên một cơ chế đã bị vô hiệu hóa ở Round 2!

---

## 1. Bản Chất Bài Toán (Mục tiêu 1: Ta đang giải quyết cái gì?)

### 1.1. Định nghĩa bài toán dưới dạng POMDP đa tòa nhà (Zero-Shot / Online Adaptive Control)
Cuộc thi **NeurIPS 2026 Smart Buildings** (*The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale*, giấy nền tảng [arXiv:2410.03756](https://arxiv.org/abs/2410.03756) và [arXiv:2610.18511](https://arxiv.org/abs/2610.18511)) yêu cầu xây dựng **một chính sách điều khiển HVAC duy nhất** (`smart_buildings_inference_server.Policy`) có khả năng:
- Điều khiển hệ thống HVAC ở chu kỳ **5 phút/bước** trong suốt **30 ngày liên tục** ($T = 8{,}640$ bước/kịch bản).
- **Tổng quát hóa zero-shot hoặc thích nghi online** sang **30 kịch bản ẩn hoàn toàn mới** (**6 tòa nhà chưa từng thấy × 5 trạm khí hậu chưa từng thấy**), khác nhau về số tầng (2–4 tầng), số phòng/zone ($V \in [30, 85]$), số bộ xử lý không khí AHU ($K \in [3, 9]$, mỗi AHU phục vụ tối đa 10 zone), mặt bằng (`floor_plan.npy`, `zone_map.npy`), 6 tham số vật liệu tường/khối nhiệt, lịch hiện diện và khí hậu (từ Bắc Cực $-42^\circ\text{C}$ ở Fairbanks đến sa mạc $+46^\circ\text{C}$ ở Phoenix và nhiệt đới ẩm $80\%$ ở Singapore).
- **Không có file test CSV tĩnh:** Gateway gọi `__init__(building_meta_data, action_spec)` đầu mỗi kịch bản rồi gọi `get_action(obs)` từng bước 5 phút (giới hạn runtime $\le 9$ giờ, tắt Internet).

### 1.2. Cấu trúc Không gian Quan sát, Hành động và Ràng buộc Vật lý

| Thành phần | Quy mô / Kiểu | Các đại lượng cụ thể | Bẫy / Ràng buộc vật lý bắt buộc phải biết |
| :--- | :--- | :--- | :--- |
| **Static Metadata** (`building_meta_data`) | Cung cấp ở `t=0` | `observation_field_names`, `ahu_zone_assignments`, `zone_action_indices`, `zone_map`, `comfort_temp_window`, `eco_temp_window`, `morning_start_hour`, `evening_start_hour`, metadata chuẩn hóa | `zone_map` mã hóa `0=phòng, 1=tường, 2=ngoài trời`; thứ tự phòng là row-major của các thành phần liên thông 4 hướng. |
| **Observation** (`obs`) | Vector phẳng độ dài thay đổi ($d \approx 283\text{–}703$) | **Zone:** $T_z$, setpoint heat/cool, damper, reheat valve, max airflow.<br>**AHU:** SAT, áp suất tĩnh, lưu lượng, tỉ lệ hồi lưu, OAT, trạng thái quạt.<br>**Plant:** $T_{\text{water}}$ cảm biến & setpoint.<br>**Global:** `num_occupants`, `comfort_mode_now`, `comfort_mode_soon`, sin/cos giờ trong ngày & ngày trong tuần. | 1. **Trễ quan sát 1 bước (1-step delay):** cảm biến $T_z$ và setpoint phản ánh trạng thái sau hành động trước đó 1 bước.<br>2. **Quirk chuẩn hóa OAT:** cảm biến `outside_air_temperature_sensor` có prefix AHU không khớp bảng chuẩn hóa nên trả về **Kelvin thô** ($\approx 230\text{–}320\text{ K}$), không phải z-score! Nhiều baseline giải chuẩn hóa nhầm thành $\sim 3000\text{ K}$ làm hỏng hoàn toàn economizer. |
| **Discrete Action** | $\{0, 1\}^{K+1}$ | Bật/tắt từng AHU ($K$ bit) + bật/tắt bơm nước nóng trung tâm ($1$ bit) | Chuyển trạng thái bật/tắt gây hiệu ứng hỗn loạn (chỉ lệch $0.01\text{ Pa}$ cũng có thể đổi điểm episode $1\text{–}6\%$). |
| **Continuous Action** | $[-1, 1]^{3K + 2 + 2V}$ | **AHU:** SAT ($285\text{–}305\text{ K}$), áp suất tĩnh ($0\text{–}2000\text{ Pa}$), hồi lưu ($0\text{–}1$).<br>**Plant:** $T_{\text{water}}$ ($310\text{–}350\text{ K}$), chênh áp bơm $\Delta P_w$ ($0\text{–}20\text{ bar}$).<br>**Zone:** Damper ($0\text{–}1$), van sưởi lại ($0\text{–}1$). | 1. **Giá trị `0.0` là điểm giữa dải đo, KHÔNG phải "tắt"!**<br>2. AHU **chỉ làm lạnh được**, không sưởi được (sưởi chỉ qua cuộn nước nóng VAV).<br>3. Khi AHU chạy, simulator ép: $\Delta P_{\text{static}} \ge 200\text{ Pa}$, hồi lưu $r \le 0.70$ (**bắt buộc nạp $\ge 30\%$ gió tươi ngoài trời**), damper $\theta \ge 0.10$, nhiệt độ khí thổi VAV $T_{\text{discharge}} \le 308.15\text{ K}$ ($35^\circ\text{C}$). |

### 1.3. Giải phẫu Hàm Mục Tiêu & Bản Đồ "Chi phí nằm ở đâu?"

Tại mỗi bước 5 phút $t \in \{1, \dots, 8640\}$, phần thưởng $r_t \le 0$ là tổng trọng số 3 mục tiêu:
$$r_t = 0.6 \cdot p_t - 0.2 \cdot c_t - 0.2 \cdot e_t$$
Điểm trên Leaderboard (**càng thấp càng tốt**, lý tưởng là $0$) là trung bình sai số tuyệt đối trên 30 kịch bản ẩn:
$$\text{Score} = \frac{1}{|S|} \sum_{s \in S} \left| \frac{1}{8640} \sum_{t=1}^{8640} r_{s, t} \right|$$

Trong đó, **4 đặc tính toán học quyết định toàn bộ chiến lược thiết kế thuật toán**:
1. **Bất đối xứng cực đoan 3:1 và Vực thẳm bậc hai (Quadratic Comfort Cliff):**
   Sai lệch nhiệt độ ngoài dải tiện nghi $\delta_z = \max(T_z^{\text{heat}} - T_z,\, T_z - T_z^{\text{cool}},\, 0)$ bị phạt theo hàm:
   $$\text{shortfall}(\delta_z) = \begin{cases} 0 & \delta_z = 0 \\ \delta_z / 5 & 0 < \delta_z \le 5\text{ K} \\ 1 + \left((\delta_z - 5)/5\right)^2 & \delta_z > 5\text{ K} \end{cases}$$
   Vượt quá $5\text{ K}$, mức phạt **bùng nổ bậc hai không chặn trên**. Chỉ cần 1 phòng góc bị bỏ rơi sẽ phá hủy toàn bộ điểm 30 ngày.
2. **Trọng số theo số người hiện diện (`num_occupants`), KHÔNG theo diện tích:**
   Khi tòa nhà trống (`num_occupants == 0`), $p_t = 0$ tuyệt đối! Điều này bao gồm ban đêm, cuối tuần **và cả các ngày lễ liên bang Mỹ** (xem Mục 2 về bug lịch lễ trống).
3. **Các định luật công suất phi tuyến chi phối năng lượng & carbon:**
   - **Quạt gió (Fan Affinity Law):** $\dot{V}_z = \dot{V}_{\text{design}} \cdot \theta_z \sqrt{\Delta P / 2000}$ và $P_{\text{fan}} = \frac{\dot{V}_{\text{ahu}} \Delta P (2 - r)}{\eta_{\text{fan}}} \propto \Delta P^{1.5}$. Chạy ở $2000\text{ Pa}$ tốn điện gấp **$31.6\times$** so với sàn $200\text{ Pa}$!
   - **Ngưỡng hòa vốn Economizer (Free Cooling):** Dùng gió ngoài trời mát tiết kiệm chiller ($\text{COP} = 3.5$) nhưng tốn quạt thải, hòa vốn khi $T_{\text{return}} - T_{\text{oat}} > 0.00322 \cdot \Delta P_{\text{static}}$ (chỉ cần mát hơn $0.64\text{ K}$ ở $200\text{ Pa}$, nhưng phải mát hơn $6.44\text{ K}$ ở $2000\text{ Pa}$).
   - **Bơm thủy lực nước nóng:** $Q_{\text{coil}} \propto v_z \sqrt{\Delta P_w} (T_w - T_{\text{sa}})$ trong khi $P_{\text{pump}} \propto \Delta P_w \sum_z \dot{V}_{w,z}$. Mở rộng van $v_z \to 1$ để hạ $\Delta P_w \to P_{\min}$ giúp giảm mạnh điện bơm mà giữ nguyên lưu lượng nhiệt.
   - **Điểm chết AHU dưới $-6.8^\circ\text{C}$:** Với hồi lưu tối đa $0.70$, khi $T_{\text{oat}} < -6.8^\circ\text{C}$ (36% số giờ ở Fairbanks), khí trộn tự nhiên đã lạnh hơn ngưỡng SAT thấp nhất ($285\text{ K}$). Mọi bật AHU đều buộc phải sưởi nóng $30\%$ gió Bắc Cực bằng gas!
4. **Phân bổ mất mát thực tế (từ phân tích thực nghiệm trong [yes-rl-can-run-a-building-residual-ppo.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/yes-rl-can-run-a-building-residual-ppo.ipynb)):**
   - **Khí hậu cực lạnh (Fairbanks)** chiếm tới **43%–50% tổng loss** trên toàn bộ tập đánh giá (trong đó riêng carbon từ đốt gas chiếm $2/3$ chi phí Fairbanks).
   - **Giai đoạn sưởi ấm buổi sáng + giờ có người đầu tiên (01:00–08:00 ngày thường)** chiếm **61% tổng chi phí ở Fairbanks và 73% ở Atlanta** (42% tổng gas Fairbanks đốt trong khung 04:00–06:59).
   - **Quán tính nhiệt của vỏ bê tông** rất lớn ($\tau_{\text{envelope}} \approx 24.5\text{ giờ}$ so với nội thất $< 15\text{ phút}$), nên mọi bộ điều khiển phản ứng thụ động (chỉ bật lúc 06:00) đều bị sụt nhiệt buổi sáng nghiêm trọng.

---

## 2. Tổng Hợp Các Discussion Quan Trọng & Định Hướng Từ Cộng Đồng Kaggle

Dưới đây là các luồng thảo luận có tác động chiến lược lớn nhất trên diễn đàn Kaggle (đã kiểm chứng trực tiếp ngày 26/11/2026):

| Nhóm chủ đề | Thread ID & Tác giả | Phát hiện cốt lõi & Ý nghĩa định hướng cho nghiên cứu của bạn |
| :--- | :--- | :--- |
| **Reset Round 2 & Luật chơi** | `761628`, `757604`, `756890` (Judah Goldfeder, Ayush Rai — Hosts) | Simulator Round 2 đã vá PR #2 và PR #3, **xóa sạch LB cũ**. Baseline `pid_water` tăng loss từ `0.06404` (R1) lên `0.07414` (R2). Top 5 Public LB mới (26/11/2026) đang ở mức **`0.00867 – 0.00884`**. Bài báo Round 2 sẽ có nhiều track riêng và được gia hạn deadline; **chấm Paper Track độc lập với rank LB** (ưu tiên tính mới, thiết kế thuật toán, cơ sở lý thuyết, ablation trung thực). |
| **Lỗi Simulator #1 (PR #2)** | `749531` (Seong-Min Park), `752142` (Shamroze Nasir), `756702` (Elias Shieh) | Phát hiện lỗi kế toán bồn nước nóng (gas = 0 khi `T_sp <= T_return`). PR #2 thay bằng mô hình cân bằng năng lượng thật. **Định hướng:** Tuyệt đối bỏ qua mọi trick sawtooth/saturated-hot-loop trong các notebook ngày 14/11 trở về trước. |
| **Lỗi Simulator #2 (PR #3)** | `753804` (Kozzen), `756702` (Elias Shieh) | Lỗi trộn khí hồi theo diện tích sàn thay vì lưu lượng khí. PR #3 đã vá (làm đổi điểm ~0.5%). |
| **Lỗi dữ liệu & Cấu hình** | `758733` (qihuaz), `756702` (Elias Shieh) | 1. **Lịch ngày lễ trống (`schedule.holidays = []`):** Mô phỏng hiện diện theo lịch lễ liên bang Mỹ (`num_occupants = 0` vào ngày lễ), nhưng `comfort_mode_now` vẫn bật `1`! Phát hiện ngày lễ/ngày trống online từ `num_occupants` (không được tra cứu ngày lịch sử từ thời tiết — vi phạm luật!) giúp tiết kiệm lớn.<br>2. **Singapore timezone offset:** 9/12 tháng lệch UTC+7 so với UTC+8.<br>3. **Lỗi sinh tòa nhà ngẫu nhiên:** 28/100 seed (500–599) crash vì có phòng $< 20\text{ m}^2$ (đã có PR #5 bỏ qua seed lỗi). |
| **Giải phẫu Reward & Tầng giám sát** | `759104` (MorS — `CtrlX`), `759041` (Asterios Panoras) | `CtrlX` (`github.com/MorS1337/sb26-stop-heating`) thắng bộ điều khiển nền của Daniel Wu **5.9%** trên simulator đã vá PR #2/#3 nhờ: setback sâu ban đêm ($278\text{ K}$), ngừng sưởi sớm khi tòa nhà trống, biên an toàn co giãn theo diện tích/occupancy zone, và arrival lead-time ngắn. Panoras cho thấy **Optimal Start thích nghi online + reset áp suất tĩnh ASHRAE G36** tổng quát zero-shot tốt hơn thư viện hồ sơ thời tiết cố định. |
| **Dual-Max & Vật lý khí động** | `760468` (Rishabh Bafna) | Cảnh báo hiện tượng **Airflow Starvation** (đói gió đối lưu) khi trời cực lạnh nếu siết damper quá nhỏ làm nhiệt bị kẹt tại cuộn reheat. Đề xuất trình tự **ASHRAE Guideline 36 Dual-Maximum** và ép áp suất tĩnh sát sàn $200\text{ Pa}$. |
| **Kỹ thuật Validation & Leakage** | `760891` (Santiago Zazo), `760659` (Christoffer Thimsen) | Nhấn mạnh zero-lookahead tuyệt đối, buffer telemetry vector hóa bằng NumPy, không giữ state giữa các kịch bản (mỗi kịch bản khởi tạo policy mới sạch). |
| **15 Bài báo thắng giải Round 1** | `761614` (Host Announcement — NeurIPS Paris Workshop) | **Bản đồ vàng về hướng nghiên cứu học thuật SOTA!** Xem chi tiết các chủ đề chiến thắng ngay dưới đây: |

#### Chủ đề nổi bật của 15 bài báo thắng giải Round 1 (`discussion/761614`)
Chỉ riêng tiêu đề của 15 bài báo đoạt giải đã cho thấy rõ cộng đồng học thuật đang giải quyết những bài toán lõi nào:
1. **Nhận dạng hệ thống online thay thế/kết hợp tiên nghiệm mặt bằng:** *Online Identification Can Replace a Floor-Plan Prior on Unseen Buildings* (Giải Nhất — Elias T.-H. Shieh, Chun Fu), *Buildings That Commission Themselves: Zero-Shot Control from Shared Physics* (Giải Nhì — Haritosh Patel et al.), *Identify While Controlling* (#4), *The Floor Plan Is the Model* (#6), *A First-Principles HVAC Controller with Online Zone Identification* (#11).
2. **Suy luận trạng thái ẩn (hiện diện phòng & khối nhiệt ảo):** *Starting Late and Seeing Empty Rooms* (#8), *Thermal Inference of Room Occupancy* (#9), *CleanEdge: Per-Zone Departure Sensing* (#12), *Empty Rooms, Cool Nights and a Virtual Mass Sensor* (#13).
3. **Học có nhận thức vật lý & Tối ưu tại thời điểm suy luận:** *Critic-Free Pathwise Learning and Physics-Aware Inference-Time Allocation* (#7), *Float, Land, Learn* (#5), *Specialization Transfers* (#10).
4. **Kinh tế học biên tiện nghi & Giám sát cân bằng nhiệt:** *Seventy Watts: Supervisory HVAC Control from a Floor Plan and a Heat Balance* (Giải Ba — Serhii Dolhopolov), *Riding the Comfort Edge* (#14), *Every Kelvin Has a Price* (#15).

---

## 3. Hệ Thống Sơ Đồ Cây Quyết Định Theo Vấn Đề (Root = Các Vấn Đề Cốt Lõi)

Để phục vụ mục tiêu **bóc tách bài toán làm nền tảng đặt giả thuyết (hypothesis) cho nghiên cứu Học máy**, toàn bộ bức tranh SOTA được tổ chức thành **1 Cây tổng thể** và **6 Cây quyết định chuyên sâu**, trong đó **mỗi gốc (Root) là một bài toán con cụ thể cần giải quyết**.

### 3.1. Cây Tổng Thể: 6 Bài Toán Con Cốt Lõi Của Hệ Thống Điều Khiển HVAC Đa Tòa Nhà

```mermaid
flowchart TD
    ROOT["ROOT: Điều khiển HVAC tối ưu đa mục tiêu zero-shot trên tòa nhà & khí hậu chưa biết"]

    ROOT --> P1["Vấn đề 1: Khác biệt cấu trúc tòa nhà & Động lực nhiệt chưa biết"]
    ROOT --> P2["Vấn đề 2: Bài toán phân bổ đa cơ cấu chấp hành có khớp nối phi tuyến"]
    ROOT --> P3["Vấn đề 3: Quán tính nhiệt lớn, Sưởi sáng & Lệch lịch hiện diện"]
    ROOT --> P4["Vấn đề 4: Trễ cảm biến 1 bước, Nhiễu & Vực thẳm phạt bậc hai > 5 K"]
    ROOT --> P5["Vấn đề 5: Quản lý bồn nước nóng & Bơm thủy lực (Phân tách R2 vs Exploit R1)"]
    ROOT --> P6["Vấn đề 6: Validation quá khớp 6 tòa nhà & Nhiễu chuyển mạch hỗn loạn"]

    P1 --> S1["Tiên nghiệm mặt bằng + Nhận dạng online RLS/ARX + Mạng chia sẻ thực thể"]
    P2 --> S2["Nghịch đảo vật lý + Grid Search AHU / Per-Zone PI / Residual PPO"]
    P3 --> S3["Định hình đường cong Pre-conditioning + Phát hiện tòa nhà trống + MPC ngắn hạn"]
    P4 --> S4["Observer bù trễ 1 bước + Biên an toàn thích nghi theo sai số dự báo"]
    P5 --> S5["Reset nhiệt nước theo cầu/OAT + Giữ nhiệt có điều kiện + Tối ưu áp suất bơm"]
    P6 --> S6["Tập chấm 60+ tòa nhà sinh ngẫu nhiên + Z-score nhóm null + Chặn xấu nhất Fairbanks"]
```

---

### 3.2. Cây Quyết Định 1 — Vấn đề: Không biết động lực nhiệt & kích thước tòa nhà thay đổi (30–85 zone, 3–9 AHU)

```mermaid
flowchart TD
    R1["ROOT P1: Làm sao điều khiển & mô hình hóa tòa nhà chưa từng thấy với kích thước V, K thay đổi?"]

    R1 --> D1{"Có học tham số vật lý online trong episode không?"}

    D1 -- "Không (Chỉ dùng phản hồi tức thời)" --> M1A["Phân rã theo thực thể động từ metadata"]
    M1A --> M1A1["Per-zone PI độc lập (Malyshev ZT-Best: LB ~0.0142)"]
    M1A --> M1A2["Mạng nơ-ron chia sẻ trọng số: ZoneNet + AHUNet + PlantNet (Residual PPO: LB ~0.0105)"]
    M1A2 --> M1A2_NOTE["Lưu ý thực nghiệm: Mean/quantile pooling zone tốt hơn Graph Attention (GAT thất bại)"]

    D1 -- "Có (Xây mô hình nhiệt xám online)" --> D1B{"Khởi tạo ban đầu (t=0) thế nào?"}
    D1B --> M1B1["Trích xuất tiên nghiệm hình học từ zone_map.npy (BFS tìm diện tích A_z & chu vi tiếp xúc ngoài UA_z)"]
    D1B --> M1B2["Dùng nhận dạng online thay thế dần tiên nghiệm mặt bằng (Round 1 Winner #1)"]

    M1B1 --> D1C{"Chọn cấu trúc mô hình & phương pháp cập nhật online"}
    D1C -- "Chỉ cập nhật độ lệch nhiễu (Bias/Residual EMA)" --> M1C1["Daniel Wu gốc: giữ nguyên theta từ hình học, chỉ lọc EMA residual"]
    D1C -- "Cập nhật cả 6 hệ số cân bằng nhiệt (Online RLS)" --> M1C2["jazivxt V41-V56: Bounded RLS với hệ số quên lambda=0.997 + kẹp biên vật lý & norm ma trận P"]
    M1C2 --> D1D{"Có mô hình hóa quán tính tường/khối nhiệt 2 bậc (Storage) không?"}
    D1D -- "Mô hình 1 trạng thái chậm (slow_temp EMA 4h)" --> M1D1["CausalIdentifiedReservePolicy (Đo sai số dự báo TRƯỚC khi fit RLS)"]
    D1D -- "Mô hình ARX bậc 2 có công suất bước trước" --> M1D2["Gated Storage ARX (Chạy song song RLS chuẩn & ARX, chỉ kích hoạt ARX khi sai số pre-fit nhỏ hơn 0.9x chuẩn)"]
```

---

### 3.3. Cây Quyết Định 2 — Vấn đề: Phối hợp đa cơ cấu chấp hành khớp nối phi tuyến (AHU SAT, $\Delta P$, Recirc, VAV Damper/Reheat)

```mermaid
flowchart TD
    R2["ROOT P2: Làm sao chọn đồng thời hành động rời rạc (bật/tắt AHU) và liên tục (SAT, P, Recirc, Damper, Valve)?"]

    R2 --> D2{"Kiến trúc ra quyết định chính"}

    D2 -- "Nhánh A: Tối ưu trực tiếp bằng Nghịch đảo Vật lý + Grid Search (SOTA hiện tại)" --> A2["Bước 1: Quét lưới điểm vận hành AHU (SAT 285-305 K bước 0.5 K x Recirc 0.0-0.7) + 1 ứng viên TẮT AHU"]
    A2 --> A2_2["Bước 2: Với mỗi điểm lưới, nghịch đảo mô hình nhiệt tìm lưu lượng làm mát/sưởi tối thiểu từng zone (kẹp trần discharge 308.15 K & công suất nước)"]
    A2_2 --> A2_3["Bước 3: Suy ra áp suất tĩnh quạt tối thiểu từ zone cần nhiều gió nhất (P = 2000 * max_frac^2, kẹp [200, 2000] Pa)"]
    A2_3 --> A2_4["Bước 4: Tính tổng hàm mục tiêu vật lý = P_fan + P_chiller + w_gas*Q_reheat + w_comfort*penalty -> chọn argmin (kể cả phương án TẮT AHU)"]

    D2 -- "Nhánh B: Vòng lặp phản hồi cổ điển (PID / PI)" --> B2{"Cấp độ điều khiển?"}
    B2 -- "Chỉ PID ở cấp AHU + L6 Soft-Minimax" --> B2_1["PIPAC (LB 0.0908): Kém vì không triệt được dao động cục bộ từng phòng"]
    B2 -- "PI độc lập từng Zone + Tích phân có điều kiện" --> B2_2["Malyshev ZT-Best (LB 0.0142): Dập tắt dao động 2-4 K, dùng quantile cầu PI chọn SAT, giữ áp suất quạt ở min, giữ AHU làm mát chạy liên tục 24h (Cooling Hold)"]

    D2 -- "Nhánh C: Học tăng cường (Reinforcement Learning)" --> C2{"RL học từ đầu hay học phần dư?"}
    C2 -- "Pure RL / Full-authority sớm" --> C2_1["Thất bại: Mất hàng triệu bước làm đông cứng/nấu chín tòa nhà; Bernoulli switch tự tắt sưởi ở Fairbanks!"]
    C2 -- "Residual PPO trên nền rule tốt (Alex Chilton: LB 0.0105)" --> C2_2["action = clip(rule + net_out), khởi tạo lớp cuối = 0"]
    C2_2 --> C2_3["Đột phá quan trọng: Thêm đầu ra dịch chuyển target của vòng PI (+-1 K) để vòng PI hợp tác thay vì triệt tiêu hành động RL!"]
    C2_3 --> C2_4["Mở rộng quy mô: Mạng rộng hơn (d=128, 170k params) + 2700 tòa nhà sinh ngẫu nhiên + 12 worker/update + decay LR -> vượt xa rule gốc"]
```

---

### 3.4. Cây Quyết Định 3 — Vấn đề: Quán tính nhiệt, Sưởi buổi sáng (61–73% tổng loss) & Ngày/Giờ trống người

```mermaid
flowchart TD
    R3["ROOT P3: Làm sao giảm 61-73% chi phí sưởi sáng & triệt tiêu lãng phí khi tòa nhà trống mà không vi phạm tiện nghi?"]

    R3 --> D3A["Nhánh 3.1: Xử lý khung giờ KHÔNG có người (Đêm, Cuối tuần, Ngày lễ Mỹ)"]
    D3A --> S3A1["Setback sâu ban đêm/cuối tuần: Hạ sàn standby xuống 274-278 K (chỉ chống đóng băng)"]
    D3A --> S3A2["Phát hiện ngày trống / ngày lễ online: Kiểm tra num_occupants == 0 sau 30 phút - 2 giờ kể từ giờ mở cửa"]
    S3A2 --> S3A2_WARN["CỰC KỲ QUAN TRỌNG (EmptyDayConsistentPolicy): Khi nới lỏng dải nhiệt về standby, vẫn phải giữ schedule_mode = True trong mô hình dự báo nhiệt vì tải nhiệt nội sinh theo lịch vẫn chạy thật!"]
    D3A --> S3A3["Học suy luận hiện diện từng phòng (Round 1 Papers #8, #9, #12, #13): Phát hiện phòng trống/rời đi sớm qua cân bằng nhiệt"]

    R3 --> D3B["Nhánh 3.2: Tối ưu quá trình sưởi/làm mát trước giờ vào làm (Pre-conditioning)"]
    D3B --> S3B1["Định hình đường cong tăng nhiệt: Linear -> Smoothstep 3p^2 - 2p^3 (giảm overshoot đầu/cuối) hoặc Frontloaded p^0.5"]
    D3B --> S3B2["Khởi động sớm có điều kiện (State-Gated Early Start): Chỉ mở rộng cửa sổ lên 2h sớm cho nhóm AHU lạnh sâu (> 6 K dưới ngưỡng), nhóm ấm giữ nguyên 1h"]
    D3B --> S3B3["Arrival Lead co giãn theo diện tích phòng (CtrlX / arsen123): Phòng nhỏ có quán tính thấp khởi động muộn hơn, phòng lớn khởi động sớm hơn"]
    D3B --> S3B4["Cảnh báo thất bại (Residual PPO): Không giao thẳng giờ bật buổi sáng cho RL hay mở rộng thứ Hai sớm cố định 1-3h (chỉ dời thời điểm đốt gas, không giảm tổng gas)"]

    R3 --> D3C["Nhánh 3.3: Dự báo ngắn hạn & Bảo vệ 2 giờ đầu ca sáng"]
    D3C --> S3C1["RefinedForecastHeatPolicy (2-pass): Dùng mô hình ARX kiểm tra chéo quyết định của mô hình chuẩn trong 2h đầu ca; nếu ARX dự báo thiếu nhiệt > 0.03 K thì nâng nhẹ target tối đa +0.25 K"]
    D3C --> S3C2["Short-Horizon Rollout MPC (3 bước / 15 phút): Đánh giá chi phí tích lũy nạp nhiệt trước khi sưởi (hiệu quả rất nhạy sai số mô hình)"]
```

---

### 3.5. Cây Quyết Định 4 — Vấn đề: Trễ cảm biến, Nhiễu đo & Rủi ro phạt bậc hai bất đối xứng ($> 5\text{ K}$)

```mermaid
flowchart TD
    R4["ROOT P4: Làm sao bám sát rìa dải tiện nghi để tiết kiệm năng lượng mà không bị thủng biên và dính phạt bậc hai?"]

    R4 --> D4A["Bù trễ quan sát 1 bước (1-Step Delay Observer)"]
    D4A --> S4A1["T_now = (T_obs + drift + g*(G*T_sa + Q)) / (1 + g*G) dùng đúng hành động thực thi đã kẹp giới hạn ở bước trước"]
    D4A --> S4A2["Kẹp biên bù trễ: +-8 K (đủ rộng cho làm lạnh sâu Fairbanks; kẹp +-5 K gây lệch pha mùa đông)"]

    R4 --> D4B["Thiết kế Biên an toàn thích nghi (Adaptive Comfort Margin)"]
    D4B --> S4B1["Biên nền gọn (Lean Margin): Giảm từ 0.12 K xuống 0.08 K"]
    D4B --> S4B2["Dự trữ theo sai số dự báo nhân quả (Causal Error Reserve): Cộng thêm 0.5*clip(err - 0.08, 0, 0.25) tính từ sai số PRE-FIT"]
    D4B --> S4B3["Giảm nửa biên cho phòng ổn định (StableMargin): Hạ còn 0.04 K nếu err <= 0.01 K"]
    D4B --> S4B4["Co giãn biên theo kích thước phòng (CtrlX): (median_area / area)^0.5 (phòng nhỏ dao động nhanh cần biên lớn hơn)"]
    D4B --> S4B5["Dịch chuyển mục tiêu kinh tế (Economic Target Shift): Phòng hay nóng bám rìa trên, phòng hay lạnh bám rìa dưới (giữ cách rìa >= 0.3 K)"]

    R4 --> D4C["Vệ sinh cảm biến & Lượng tử hóa Float32"]
    D4C --> S4C1["Tự động nhận diện Kelvin thô (150 < v < 450) so với z-score cho OAT & Water sensor"]
    D4C --> S4C2["Mã hóa hướng lên (nextafter float32) cho áp suất bơm & van: tránh làm tròn float32 làm hụt công suất sưởi"]
```

---

### 3.6. Cây Quyết Định 5 — Vấn đề: Điều khiển Bồn Nước Nóng & Bơm Thủy Lực (Tách bạch Round 2 hợp lệ vs Exploit Round 1)

```mermaid
flowchart TD
    R5["ROOT P5: Làm sao vận hành nồi hơi (310-350 K) & bơm nước nóng (0-20 bar) tối ưu trong simulator Round 2 (PR #2)?"]

    R5 --> D5A["Nhánh HỢP LỆ CHO ROUND 2 (Cân bằng năng lượng thật)"]
    D5A --> S5A1["Tính nhiệt độ nước tối thiểu theo cầu thực (Demand-Sized Water): T_req = T_sa + Q_feasible / (Kv*sqrt(20)*0.95) + headroom"]
    D5A --> S5A2["Đường cong bù thời tiết (OAT Reset Curve): Ánh xạ EMA nhiệt độ ngoài trời 66h vào [316.6 K, 350 K] (giảm thất thoát nhiệt bồn mùa nhẹ)"]
    D5A --> S5A3["Giữ nhiệt có điều kiện (Demand-Aware Standby Hold): Giữ nóng 36-72h sau khi có mật độ nhiệt bền vững >= 1 W/m2, tránh tốn gas đun lại mỗi sáng; thả trôi (Observed Coast) khi hết hạn"]
    D5A --> S5A4["Tối ưu thủy lực bơm (NearMinimumPumpPressure): Hạ dP = P_min * 1.001, mở rộng van tỷ lệ nghịch sqrt(dP) để giữ nguyên Q, giảm ~7% điện bơm + tắt hẳn bơm khi trống & Q = 0"]

    R5 --> D5B["Nhánh LỖI THỜI / EXPLOIT ROUND 1 (TUYỆT ĐỐI KHÔNG DÙNG)"]
    D5B --> S5B1["Sawtooth Setpoint Decoupling (350 K <-> 310 K / 290 K): Khai thác lỗi gas = 0 khi T_sp < T_tank (HotStorage340/348, Apex v8, sb-v3bugsaw)"]
    D5B --> S5B2["SaturatedHotLoopPolicy: Bơm dư nước qua các cuộn đã bão hòa 35 C để gian lận công thức gas cũ (HotLoopFull, Beginner Friendly v12)"]
```

---

### 3.7. Cây Quyết Định 6 — Vấn đề: Chiến lược Validation, Chống Overfitting & Kiểm soát Nhiễu

```mermaid
flowchart TD
    R6["ROOT P6: Làm sao đánh giá & chọn mô hình tin cậy khi chỉ có 6 tòa nhà train và hệ thống hỗn loạn?"]

    R6 --> S6A["Chống quá khớp tập 6 tòa nhà: Xây tập validation độc lập 60+ tòa nhà sinh ngẫu nhiên (sửa crash seed PR #5) & hash danh sách tập train"]
    R6 --> S6B["Chống nhiễu chuyển mạch (1-6%): Tạo nhóm null (nhích nhiễu 0.01 Pa), chỉ chấp nhận thay đổi khi |z-score| > 2 trên đa kịch bản"]
    R6 --> S6C["Sàng lọc rủi ro đuôi (Worst-Climate Gate): Không chỉ xem mean score; kiểm tra riêng Fairbanks (từng nhảy vọt 0.027 -> 0.96 ở 1 checkpoint PPO!)"]
    R6 --> S6D["Tái lập xác định (Determinism): Khóa OMP/OPENBLAS/MKL_NUM_THREADS=1, log thành phần (comfort/elec/gas/carbon) & kiểm tra SHA256 chuỗi hành động"]
```

---

## 4. Kiểm Toán Chi Tiết 11 Notebook Đã Tải Về

Bảng dưới đây đối chiếu **toàn bộ 11 notebook** trong thư mục [survey](file:///mnt/lamviec/PROJECTS/ML/survey), phân loại rõ **dòng phương pháp**, **điểm thực tế**, và **tình trạng hợp lệ ở Round 2 (sau bản vá PR #2/#3)**.

| # | Notebook | Dòng phương pháp & Gia phả | Điểm Public LB (R1 / R2) | `atlanta_2` (trong output) | Tình trạng ở Round 2 | Giá trị cốt lõi để làm Baseline / Nghiên cứu |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | [transferpolicy-notebook.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/transferpolicy-notebook.ipynb) | Official Starter (hành động hằng số = 0 liên tục, 1 rời rạc) | — | `-0.3027` | Hợp lệ (Sàn) | Mẫu chuẩn giao diện API `SmartBuildingsInferenceServer`. |
| 2 | [cross-building-adaptive-thermodynamic-hvac-control.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/cross-building-adaptive-thermodynamic-hvac-control.ipynb) | **PIPAC**: AHU-level PID + $L_6$ soft-minimax + Economizer breakeven | `0.09078` (R1) | `-0.0331` | Hợp lệ (Yếu) | **EDA rất tốt** về 6 khí hậu, mặt bằng, hằng số thời gian vật liệu ($\tau = 24.5\text{ h}$) & định luật vật lý. *(Cảnh báo: biểu đồ rollout Mục 7 là dữ liệu giả lập `sin`, không phải log simulator thật).* |
| 3 | [smart-buildings-probe-zt-best.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/smart-buildings-probe-zt-best.ipynb) | **Per-Zone PI** (`malyshevdanil`): PI từng phòng + Cooling Hold 24h + Median SAT + Economic target shift + Min fan pressure | `0.01420` (R1) | `-0.0056` | **Hợp lệ (Sạch)** | **Baseline Rule-Based sạch tốt nhất** và là nền trực tiếp cho Residual PPO. Phương pháp thí nghiệm **z-score chống nhiễu** cực kỳ bài bản. |
| 4 | [yes-rl-can-run-a-building-residual-ppo.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/yes-rl-can-run-a-building-residual-ppo.ipynb) | **Residual PPO** (`Alex Chilton`, Silver 59 votes): Entity-shared MLP (Zone/AHU/Plant, 170k params) + Zone-target head + 2,700 tòa nhà sinh ngẫu nhiên | `0.01053` (R1, bản R2 đang chấm lại) | `-0.0040` | **Hợp lệ (SOTA RL)** | **Tài liệu giá trị nhất cho môn Học máy!** Huấn luyện trên hóa đơn trung thực (honest bill), chấm trên 60 tòa nhà ẩn, kèm bảng **35+ thí nghiệm thất bại** cực quý. |
| 5 | [smart-buildings-facilities-v56.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/smart-buildings-facilities-v56.ipynb) | **Physics-MPC + Online RLS** (`jazivxt`): Daniel Wu + Bounded RLS + Causal Error Reserve + 72h Water Hold + Empty-Day Consistent Model + Fine SAT 0.5K + Lean Margin 0.08K | `0.00995` (R1) | `-0.0029` | **Hợp lệ (Sạch)** | **Baseline Physics-MPC gọn gàng, sạch exploit**, dễ đọc, code chỉ ~860 dòng thuần NumPy. |
| 6 | [smart-buildings-causal-adaptive-hvac.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/smart-buildings-causal-adaptive-hvac.ipynb) | **Physics-MPC + CtrlX Supervision** (`arsen123`, MIT): Viết lại gọn sạch dòng Daniel Wu/jazivxt/Penguin + cơ chế `CtrlX` (cold-clip `-8 K`, biên & arrival lead co giãn theo diện tích phòng, khởi động sớm 2h chỉ cho nhóm AHU lạnh $>6\text{ K}$) | `0.00991` (R1 v2; v4/v6 sạch) | (Log 7 kịch bản đầy đủ) | **Hợp lệ (Sạch, SOTA công khai)** | **Ứng viên số 1 để làm Baseline Physics-MPC sạch cho Round 2!** Mã nguồn ngắn gọn (~430 dòng), MIT license, có cả nhánh ARX dự phòng và log tách đủ thành phần `comfort / elec / gas / carbon`. |
| 7 | [sb-v3bugsaw.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/sb-v3bugsaw.ipynb) | **Diagnostic Bug Probe** (`Paul Larmuseau`): `W_winter` (tối ưu SPSA + đường cong OAT 66h + phát hiện trống 20 phút) + **Sawtooth 290 K** | `0.00884` (R1) | `-0.0028` (R2) | **Cấm nộp (Bug test)** | Tác giả ghi rõ *"BUG TEST - not a candidate"*. Tuy nhiên phần **SPSA parameter search + OAT weather compensation curve** (khi bỏ sawtooth) là ý tưởng rất đáng tham khảo. |
| 8 | [smart-buildings-hot-storage348-nov14.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/smart-buildings-hot-storage348-nov14.ipynb) | **Full Penguin Physics-MPC + Tank Sawtooth 348–350 K**: Gồm toàn bộ chuỗi nâng cấp sạch (StableMargin, NearMinPump, ObservedCoast, Gated Storage ARX, Full Recirc Grid, RefinedForecastHeatGuard, Smoothstep) + **HotStorageReservePolicy (348–350 K)** | `0.00744` (R1) | `-0.0021` (R1) | **Nửa dưới Sạch, lớp đỉnh Lỗi thời** | Lớp `SmoothRefinedRecoveryPolicy` (`0.00982` R1 sạch!) nằm bên trong là **đỉnh cao kỹ thuật vật lý công khai**. Chỉ cần **cắt bỏ** 2 lớp cuối (`StorageDispatchPolicy`, `HotStorageReservePolicy`). |
| 9 | [smart-buildings-hot-loop-full-nov14.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/smart-buildings-hot-loop-full-nov14.ipynb) | Mở rộng #8 thêm `SaturatedHotLoopPolicy` (bơm thêm nước qua cuộn bão hòa $35^\circ\text{C}$ để hạ hóa đơn gas R1 về 0) | `0.00618` (R1) | `-0.0018` (R1) | **Lớp đỉnh Lỗi thời (Exploit R1)** | Tác giả (`penguin069`) minh bạch thừa nhận lợi ích đến từ lỗi kế toán bồn nước R1. Tương tự #8, giá trị thực nằm từ `SmoothRefinedRecoveryPolicy` trở xuống. |
| 10 | [smart-buildings-apex-sovereign-v8.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/smart-buildings-apex-sovereign-v8.ipynb) | Fork của `WideHotStorageReservePolicy` (340–350 K) + floor thích nghi theo OAT (335/338/339 K) + ngắt bơm standby ban đêm + lưới recirc thêm `0.65` + clamp PyTorch | `0.00986` (R2) | `-0.0028` (R2) | **Bị ảnh hưởng nặng bởi PR #2** | Lõi sawtooth mất tác dụng ở R2; điểm còn hữu ích là cơ chế **ngắt bơm khi trống & `reheat < 1 W`** và **saturation override (`valve > 0.88`)**. *(Lưu ý: phần "PyTorch Tensor Core acceleration" thực chất chỉ là `torch.clamp` vector hành động).* |
| 11 | [smart-buildings-competition-beginner-friendly.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/smart-buildings-competition-beginner-friendly.ipynb) | Bọc giao diện trình bày rất đẹp quanh **nguyên văn `SaturatedHotLoopPolicy`** của #9 (`class ApexUnifiedController(SaturatedHotLoopPolicy): pass`) | `0.01001` (R2) | `-0.0027` (R2) | **Lớp đỉnh Lỗi thời (Exploit R1)** | **Bằng chứng thực nghiệm rõ nhất về tác động của PR #2:** Cùng 1 dòng code `SaturatedHotLoopPolicy`, trên R1 (#9) đạt `-15.76` (`-0.0018`), chạy lại trên R2 (#11) rớt ngay xuống `-23.75` (`-0.0027`)! |

---

## 5. Các Công Cụ & Phương Pháp Hiệu Quả Cao Được Dùng Rộng Rãi (Mục tiêu 3)

### 5.1. Bốn trụ cột công cụ & thuật toán có kết quả cao nhất

| Hạng mục | Công cụ / Phương pháp cụ thể | Lý do đạt hiệu quả cao trong cuộc thi | Mức độ phổ biến & Kết quả |
| :--- | :--- | :--- | :--- |
| **1. Bộ khung Điều khiển (Control Backbone)** | **Physics-Inversion 1-Step MPC + Vectorized Grid Search** (thuần NumPy CPU, không cần GPU) | Tận dụng chính xác phương trình vật lý đã biết của AHU/VAV/bơm; mỗi bước chạy vài ms trên CPU; **chuyển giao zero-shot tuyệt đối** sang mọi kích thước tòa nhà ($V, K$ bất kỳ). | **Thống trị tuyệt đối Top LB** (`0.00982–0.00995` R1 sạch; nền tảng của hầu hết các đội top `0.00867–0.0089` ở R2). |
| **2. Nhận dạng hệ thống trực tuyến (Online SysID)** | **Per-Zone Bounded Recursive Least Squares (RLS)** ($\lambda \approx 0.997$) + **Gated Storage ARX** + **Causal Pre-fit Error Tracking** | Học được quán tính nhiệt, hệ số tổn thất vỏ $UA_z$, độ nhạy công suất $g_z$ của tòa nhà hoàn toàn mới ngay trong 2–6 giờ đầu tiên mà không cần dữ liệu lịch sử hay trọng số pre-trained. | Trụ cột của cả **Top LB** lẫn **Giải Nhất & Giải Nhì Paper Track Round 1**. |
| **3. Học tăng cường & Tối ưu hộp đen (ML/RL/BO)** | **Entity-Shared Residual PPO** (PyTorch CPU, 6–12 async workers) + **CMA-ES / SPSA** | Học trực tiếp phân bổ phi tuyến và tương tác dài hạn (như lưu trữ nhiệt qua đêm) trên nền rule an toàn; huấn luyện trên **720–2,700 tòa nhà sinh ngẫu nhiên** để chống quá khớp 6 tòa nhà mẫu. | **SOTA nhánh RL công khai** (`0.01053` R1 trên hóa đơn trung thực, 59 votes Silver); CMA-ES/SPSA dùng để tinh chỉnh tham số nền. |
| **4. Tầng Giám sát & Trạng thái ẩn (Supervisory Layer)** | **Occupancy-Aware Vacancy Detection** + **Size-Scaled Margin/Lead** (`CtrlX`) + **Smoothstep Pre-Warmup** + **Near-Min Pump/Fan Reset** | Nhắm đúng nơi chứa 61–73% loss (sưởi sáng, ngày lễ/phòng trống, điện quạt/bơm) mà không làm phá vỡ vòng điều khiển vật lý bên dưới. | Cải thiện **+5.9%** trên simulator đã vá PR #2/#3; chủ đề trọng tâm của nhiều bài báo thắng giải R1 (#3, #8, #9, #12, #13, #14). |

### 5.2. Bản đồ "Những thứ ĐÃ THỬ VÀ THẤT BẠI" (Tiết kiệm hàng tuần thử nghiệm!)
Tổng hợp từ bảng thí nghiệm kiểm chứng có đối chứng trong [yes-rl-can-run-a-building-residual-ppo.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/yes-rl-can-run-a-building-residual-ppo.ipynb) và [smart-buildings-probe-zt-best.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/smart-buildings-probe-zt-best.ipynb):

- **Graph Attention (GAT) giữa các zone cùng AHU:** Chậm hơn và không tốt hơn mạng MLP chia sẻ dùng mean/quantile pooling.
- **Per-zone Credit Assignment (critic riêng cho từng zone):** Không có tác dụng vì comfort = 0 ở hầu hết các bước, còn chi phí năng lượng dùng chung cho cả AHU/Plant không tách sạch theo zone được.
- **RL tự học công tắc bật/tắt (Bernoulli on/off switches):** Tín hiệu thưởng 5 phút quá nhiễu → RL học cách **tắt luôn hệ thống sưởi ở Fairbanks** làm điểm nổ từ `0.026` lên `0.560`!
- **Giữ hành động RL cố định theo giờ (1h decision interval):** Kém hơn nhiều so với phản ứng mỗi 5 phút.
- **Đưa dự báo thời tiết tương lai vào Critic (Privileged Critic) hoặc thêm lịch sử 1h/3h/24h mà không thêm đòn bẩy hành động mới:** Kết quả bằng 0 (trong mức nhiễu).
- **Huấn luyện chuyên gia riêng cho Fairbanks (Cold-only specialist):** Không tốt hơn mạng đa khí hậu chung!
- **Chỉ dùng 1 tòa nhà hold-out (`building_train_8`) để chọn checkpoint/siêu tham số:** Gây quá khớp ngược — mô hình thắng trên `building_train_8` lại **thua trên LB ẩn**!
- **Mở sưởi sớm cố định 1–3 giờ sáng thứ Hai:** Chỉ dịch chuyển thời điểm đốt gas do mất nhiệt cuối tuần, không giảm tổng năng lượng.
- **Tăng tốc RL bằng GPU:** **97% thời gian chạy nằm ở simulator CPU**, nên GPU không tăng tốc độ thu thập rollout (phải song song hóa nhiều CPU worker).

---

## 6. Lộ Trình Chọn Baseline & 5 Hướng Đặt Giả Thuyết (Hypothesis) Cho Nghiên Cứu Học Máy

Khoảng cách hiện tại trên **Round 2 Leaderboard** giữa các giải pháp công khai sạch (**`~0.0099–0.0105`**) và **Top 1 hiện tại (`0.00867`)** còn khoảng **12%–18% dư địa thực sự (không exploit)**.

### 6.1. Sơ đồ chọn điểm xuất phát (Baseline) theo hướng nghiên cứu

```mermaid
flowchart LR
    START["Mục tiêu môn Học máy của bạn"] --> Q{"Bạn muốn nhấn mạnh trụ cột ML nào?"}

    Q -- "1. Hybrid Physics + RL / Differentiable Control" --> B1["Baseline: SmoothRefinedRecoveryPolicy (từ hot-loop-full, cắt lớp sawtooth) hoặc causal-adaptive-hvac.ipynb + kết hợp kiến trúc Residual PPO của Alex Chilton"]
    Q -- "2. Online System ID / Grey-Box State-Space / Bayesian" --> B2["Baseline: smart-buildings-causal-adaptive-hvac.ipynb (MIT, gọn ~430 dòng) hoặc facilities-v56.ipynb"]
    Q -- "3. Pure / Structured Deep RL Foundation Model" --> B3["Baseline: yes-rl-can-run-a-building-residual-ppo.ipynb (đã có trainer + 60-building eval + 2700 generated buildings)"]
```

### 6.2. 5 Giả thuyết Nghiên cứu (Research Hypotheses) giàu tiềm năng nhất cho Round 2

> [!TIP]
> Các giả thuyết dưới đây nhắm đúng vào **những nút thắt chưa được giải quyết triệt để** trong bộ baseline công khai sạch, đồng thời bám sát xu hướng đã giúp các đội đạt `~0.00867` ở Round 2 và thắng giải Paper Track Round 1:

1. **Giả thuyết H1 — Residual RL trên nền Physics-Inversion MPC thay vì trên nền Per-Zone PI:**
   - *Hiện trạng:* Residual PPO của Alex Chilton (`0.01053`) mới chỉ chạy trên nền **Per-Zone PI** (`0.01420`) — vốn đã thua **Physics-Inversion MPC sạch** (`0.00982`) tới ~30%! Ngược lại, Physics-Inversion MPC mới chỉ tối ưu **tham lam 1 bước (myopic 1-step)**, chưa biết lên lịch đa bước (multi-step thermal storage / pre-cooling / pre-heating).
   - *Giả thuyết:* Đặt một **Supervisory Residual RL** (học **điều chỉnh dải mục tiêu $[T_{\text{lo}}, T_{\text{hi}}]$, trọng số $\text{gas\_cost\_ratio}$, và ngưỡng bật/tắt pre-conditioning**) ngay phía trên bộ tối ưu hóa vật lý 1 bước (`SmoothRefinedRecoveryPolicy` / `CausalAdaptiveHVAC`) sẽ giữ nguyên độ chính xác vật lý tầng thấp của MPC đồng thời mở khóa khả năng **lập kế hoạch dài hạn** (vượt qua điểm nghẽn 61–73% chi phí sưởi sáng).

2. **Giả thuyết H2 — Suy luận hiện diện cấp từng phòng (Per-Zone Occupancy / Thermal Heat-Gain Inference):**
   - *Hiện trạng:* Quan sát chỉ cho **tổng số người toàn tòa nhà** (`num_occupants`), không cho biết *phòng nào* có người! Các notebook công khai đối xử mọi phòng như nhau khi `num_occupants > 0`, trong khi hàm reward phạt comfort theo **số người thực tế ở từng phòng**.
   - *Giả thuyết:* Vì mỗi người sinh nhiệt nội sinh ($\approx 70\text{–}100\text{ W/người}$), thành phần nhiễu nhiệt dư $\hat{q}_{\text{internal}, z}(t)$ ước lượng từ **bộ lọc Kalman / RLS tách pha (occupied vs unoccupied baseline)** cho phép suy ra xác suất hiện diện theo từng zone $P(\text{occ}_z > 0 \mid \text{residuals})$ (tương tự ý tưởng Round 1 Papers #9, #12, #13), từ đó phân bổ biên an toàn và ưu tiên cấp nhiệt tập trung vào các phòng có người.

3. **Giả thuyết H3 — Mô hình Không gian Trạng thái Khối nhiệt 2 Nút (2R2C Kalman Filter / Virtual Mass Sensor) thay cho RLS 1 bậc + `slow_temp` cố định:**
   - *Hiện trạng:* Bộ điều khiển Daniel Wu / jazivxt dùng hằng số thời gian vỏ cố định `tau = 48 steps` (4 giờ) để tính `slow_temperature`, trong khi thực tế vật liệu tường ngoài các tòa nhà biến thiên rất mạnh (tỉ trọng từ $415$ đến $1967\text{ kg/m}^3$, $\tau$ từ vài giờ tới $>24$ giờ). Mô hình ARX của Penguin cải thiện dự báo nhưng phải gài gate bảo thủ vì dễ mất ổn định khi đảo chiều.
   - *Giả thuyết:* Thay `slow_temp` cố định bằng một **Extended/Unscented Kalman Filter (EKF) cho mạch nhiệt 2R2C** (trạng thái ẩn: nhiệt độ khối tường $T_{\text{wall}, z}$ và hệ số tổn thất $UA_z$, điện dung $C_{\text{air}, z}, C_{\text{wall}, z}$ được nhận dạng online) sẽ cải thiện mạnh độ chính xác dự báo đa bước (multi-step rollout 1–4 giờ) để tính **Optimal Pre-Start Time** chính xác cho từng tòa nhà thay vì dùng hằng số cứng 1h/2h.

4. **Giả thuyết H4 — Tối ưu hóa đa bước có ràng buộc cho Sưởi sáng (Receding-Horizon MPC / Critic-Free Pathwise Optimization):**
   - *Hiện trạng:* 42% gas ở Fairbanks đốt trong 04:00–06:59. Smoothstep/linear ramp chỉ là đường cong hình học cố định không tính đến chi phí biên phi tuyến giữa mất nhiệt qua vỏ (càng sưởi sớm càng mất nhiều nhiệt ra ngoài trời $-30^\circ\text{C}$) và giới hạn công suất tối đa của cuộn sưởi + điểm bão hòa $35^\circ\text{C}$.
   - *Giả thuyết:* Giải bài toán **tối ưu hóa quỹ đạo sưởi sáng ngược thời gian (Backward Reachability / Minimum-Energy Trajectory)** dựa trên mô hình 2R2C nhận dạng được (sưởi *muộn nhất có thể* nhưng vẫn đảm bảo đạt $T_{\text{comfort}}$ đúng 06:00 dưới ràng buộc trần công suất cuộn sưởi và xả khí $35^\circ\text{C}$) sẽ giảm trực tiếp lượng tổn thất nhiệt qua vỏ ở Fairbanks mà không cần tăng rủi ro tiện nghi.

5. **Giả thuyết H5 — Học Meta-Prior / Cross-Building Priors (Meta-Learning Initialization cho Online SysID & Hyperparameters):**
   - *Hiện trạng:* Hiện tại mọi tham số điều khiển (`comfort_margin`, `gas_cost_ratio`, `recovery_steps`, biên RLS) đều cố định chung cho mọi tòa nhà hoặc dùng hàm mũ đơn giản theo diện tích phòng (`CtrlX`).
   - *Giả thuyết:* Huấn luyện một **Meta-Encoder nhẹ** nhận đặc trưng tĩnh từ `zone_map.npy` (phân bố diện tích, tỉ lệ tường ngoài/sàn, số tầng, số zone/AHU) + thống kê khí hậu online 24h đầu để dự đoán **tham số khởi tạo cá thể hóa** (amortized initialization cho RLS prior, biên tiện nghi từng zone và trọng số gas/điện thích nghi theo nhiệt độ ngoài trời) trên tập 1,000+ tòa nhà sinh ngẫu nhiên bằng Evolution Strategies (CMA-ES) hoặc Gradient-free Meta-RL.

---

## 7. Checklist Triển Khai Thực Nghiệm Chuẩn Ngay Từ Ngày Đầu

1. **Thiết lập môi trường Round 2 sạch:** Clone `https://github.com/smart-buildings-2026/starter-kit` phiên bản mới nhất (đảm bảo đã có **PR #2** cân bằng năng lượng bồn nước, **PR #3** trộn khí hồi theo lưu lượng, **PR #5** bỏ qua seed lỗi).
2. **Xây dựng bộ Validation chuẩn (không dùng mỗi `building_train_8`):** Giữ riêng 30 kịch bản train (để chẩn đoán chi tiết từng thành phần `comfort / elec / gas / carbon` theo giờ) **và** sinh ít nhất **30–60 tòa nhà ngẫu nhiên chưa từng thấy** (hash cố định danh sách) để chọn mô hình.
3. **Dựng 2 Baseline đối chứng sạch ngay lập tức:**
   - *Baseline A (Physics-MPC sạch):* [smart-buildings-causal-adaptive-hvac.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/smart-buildings-causal-adaptive-hvac.ipynb) hoặc nhánh `SmoothRefinedRecoveryPolicy` (cắt lớp sawtooth từ [smart-buildings-hot-loop-full-nov14.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/smart-buildings-hot-loop-full-nov14.ipynb)).
   - *Baseline B (RL sạch):* [yes-rl-can-run-a-building-residual-ppo.ipynb](file:///mnt/lamviec/PROJECTS/ML/survey/yes-rl-can-run-a-building-residual-ppo.ipynb).
4. **Quy tắc đo lường khoa học:** Luôn khóa `OMP_NUM_THREADS=1`, chạy kiểm định nhiễu null-group (`|z| > 2`), kiểm tra riêng **Fairbanks worst-case**, và tuyệt đối không dùng các trick sawtooth/saturated-hot-loop của Round 1.
