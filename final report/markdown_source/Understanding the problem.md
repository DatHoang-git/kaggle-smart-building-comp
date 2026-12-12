---
created: 2026-12-09
tags:
category:
  - "[[Class]]"
subject:
  - "[[Class. Học máy + Machine learning|ML]]"
project:
  - "[[Kaggle Contest - Smart Buildings Competition]]"
---
Để bạn nắm trọn bức tranh trong luồng [The Story for ML (9/12)](/#/faed4230-5085-4c4e-a16d-fa7ed8c70148/e22a60de-8da4-4b1a-8a63-5e716e1eddac) mà không bị ngộp bởi thuật ngữ, mình tách mọi thứ ra thành **1 mạch thẳng 5 bước**: từ câu chuyện đời thực -> công thức bài toán -> 3 câu hỏi cốt lõi -> các khái niệm kỹ thuật nối với nhau ra sao -> và những điều bạn cần nắm chắc để tự tin nói về hướng đi này.

---

### Bước 1: Bài toán này thật ra là gì? (Mô hình hóa - Problem Formulation)

Nói bằng tiếng người: bạn viết một "bộ não tự động" điều khiển hệ thống điều hòa/sưởi (HVAC) cho một tòa nhà văn phòng. Cứ **5 phút một lần** (suốt 30 ngày = `8,640` bước), bộ não nhìn nhiệt độ các phòng, thời tiết bên ngoài, rồi vặn các nút điều khiển (quạt gió, nhiệt độ gió, van từng phòng, nồi hơi nước nóng) sao cho **3 thứ cùng thấp**: người trong phòng không bị nóng/lạnh quá (_Comfort_), ít tốn điện/gas (_Energy_), và ít phát thải (_Carbon_).

Trong ngôn ngữ Machine Learning, bài toán này được đóng khung thành công thức gọn sau:

- Mỗi kịch bản test là một môi trường `\(e = (\text{Tòa nhà}, \text{Thời tiết})\)` lấy từ tập **chưa từng gặp** `\(\mathcal{E}_{\text{unseen}}\)`.
- Ở mỗi bước thời gian `\(t\)`: bạn chỉ nhìn thấy một phần thông tin `\(o_t\)` (nhiệt độ phòng, thời tiết, tổng số người cả tòa nhà), chọn hành động `\(a_t\)`, và nhận điểm phạt tức thời:

    ```
    \[
    \ell_t = 0.6 \cdot \ell_{\text{comfort}} + 0.2 \cdot \ell_{\text{energy}} + 0.2 \cdot \ell_{\text{carbon}}
    \]
    ```
- Mục tiêu: Tìm chính sách (policy) `\(\pi\)` tối thiểu hóa tổng điểm phạt trung bình trên các tòa nhà mới:

    ```
    \[
    \min_{\pi} \; \mathbb{E}_{e \sim \mathcal{E}_{\text{unseen}}} \left[ \sum_{t=1}^{T} \ell(s_t, a_t) \right]
    \]
    ```


Cụm từ dài ngoằng **"Zero-Shot Multi-Entity Hybrid POMDP"** chỉ là ghép 4 đặc điểm của bài toán này lại:

1. **POMDP (Partially Observable MDP):** Quyết định bây giờ ảnh hưởng đến 5-60 phút sau (MDP), nhưng bạn **bị mù một phần** (Partially Observable): bạn không đo được nhiệt lượng đang tích trong tường/đồ đạc, và không biết chính xác **phòng nào** đang có người (chỉ biết tổng số người của cả tòa nhà, lại còn bị trễ).
2. **Multi-Entity (Đa thực thể khớp nối):** Tòa nhà có hàng chục phòng dùng chung vài máy cấp gió (AHU) và chung một hệ thống nước nóng -> chỉnh cho phòng A sẽ ảnh hưởng phòng B.
3. **Hybrid (Hành động lai):** Vừa có nút **bật/tắt rời rạc** (tắt máy hay chạy máy), vừa có nút **vặn liên tục** (mở van 30% hay 45%).
4. **Zero-Shot (Chạy thẳng không học trước):** Vào bài thi, gặp tòa nhà hoàn toàn mới, bộ nhớ bị xóa trắng ở `\(t=0\)`. Bạn phải tự thích nghi ngay trong lúc đang chạy.

Từ 4 đặc điểm đó rút ra đúng **4 thách thức cốt lõi (C1 - C4)** mà mọi đội thi đều phải đối mặt:

- **C1 (Dịch chuyển môi trường - Cross-Environment Shift):** Mỗi tòa nhà có kích thước phòng, cách nhiệt, thời tiết khác nhau -> "học tủ" ở tòa train sẽ sai khi sang tòa test.
- **C2 (Quan sát một phần & trễ - Partial Observability & Delay):** Không thấy nhiệt trong tường, không biết ai vừa rời phòng nào -> phải tự suy luận từ nhiệt độ đo được.
- **C3 (Chi phí lệch mạnh & điều khiển lai - Asymmetric Risk):** Để phòng có người bị lạnh/nóng quá bị phạt **nặng gấp 15-20 lần** tiền tiết kiệm điện (và vượt quá 5 độ là phạt tăng theo bình phương). Thêm nữa, vì có nút bật/tắt rời rạc nên chỉ cần đổi lệnh nhỏ cũng làm quỹ đạo nhảy loạn (**nhiễu chuyển mạch**).
- **C4 (Giới hạn thời gian tính toán - Compute Budget):** Chấm thi chạy CPU tối đa 9 tiếng cho 30 kịch bản -> mỗi bước 5 phút, code của bạn chỉ được phép nghĩ trong **vài mili-giây (`< 10 ms`)**.

---

### Bước 2: Muốn giải bài toán này thì tách thành 3 việc nối tiếp nhau

Thay vì nhét tất cả vào một mạng neural khổng lồ, hầu hết lời giải hiệu quả đều tách bộ não ra làm **3 tầng liên kết thành một dây chuyền**:

```
[Tầng 1: Học vật lý tại chỗ]     --->  [Tầng 2: Đoán phòng trống]     --->  [Tầng 3: Ra lệnh vặn van/quạt]
  (Online System ID)                     (Occupancy Inference)                (Constrained Dispatch)
  "Phòng này nóng/lạnh                   "Vừa có 1 người ra khỏi tòa,         "Vặn quạt & nước nóng thế nào
   nhanh cỡ nào?"                         cụ thể là phòng nào trống?"          để rẻ nhất trong vài ms?"
```

Đặt **5 hướng tiếp cận (Paradigm)** của cộng đồng và literature lên 3 tầng này, bạn sẽ thấy ngay bức tranh _Related Work_ (chứ không phải liệt kê paper rời rạc):

1. **Model-Free / Residual RL (Học tăng cường):** Bỏ qua vật lý, cho AI tự thử-sai hàng chục triệu bước. _Thất bại:_ Simulator chạy CPU quá chậm (nghẽn 97% thời gian), dễ sụp khi sang tòa mới (thua C1, C4).
2. **Black-Box Optimization (CMA-ES, Evolutionary Search):** Dùng sẵn khung vật lý nhưng chạy thuật toán tiến hóa dò ra 20-30 con số hằng số cho điểm cao nhất trên tập train. _Đại diện:_ Notebook điểm LB cao nhất hiện tại **`alifeofavibecoder` (`RegimeHBD`, `0.00946`)**. _Rủi ro:_ Dễ "học tủ" (overfit) vào tập dùng để dò hằng số.
3. **Fixed-Prior / Rule-Based (RBC):** Khóa cứng thông số vật lý từ bản vẽ + luật if-else. _Hạn chế:_ Phòng quá to hoặc quá nhỏ sẽ dự báo lệch có hệ thống.
4. **Online Grey-Box SysID + Physics-Inversion:** Dùng phương trình vật lý đơn giản (hộp trắng) kết hợp **cập nhật tham số trực tuyến** ngay khi đang chạy (hộp đen), rồi giải trực tiếp công thức để ra lệnh trong `< 5 ms`. _Đại diện:_ `nmindui` (`0.00953`), `Shieh & Fu` (`0.00863`), và **nhánh đóng góp của nhóm bạn**.
5. **Differentiable MPC / Learned Value:** Tối ưu nhìn xa nhiều bước bằng gradient. _Hạn chế:_ Quá nặng cho CPU / cần simulator khả vi (nên chỉ bàn để nối với literature rộng hơn).

---

### Bước 3: Giải mã đơn giản các khái niệm trong phương pháp của nhóm (liên kết thành 1 chuỗi nhân quả)

Đây là phần giải thích toàn bộ những thuật ngữ kỹ thuật vừa xuất hiện ở luồng chính, đi theo đúng mạch nhân quả để bạn thấy chúng **không rời rạc** mà móc xích với nhau:

#### 1. Tại sao cần `Online BMA(M2, M3)`? (Giải quyết C1 - Tầng 1)

Khi dự báo nhiệt độ 5 phút tới, nhóm thử 2 kiểu mô hình vật lý học trực tuyến:

- **`M2` (1 trạng thái, mặc định của `nmindui`):** Đơn giản, ít tham số, cập nhật nhiệt của tường rất chậm.
- **`M3` (Kalman 2 trạng thái):** Thông minh và nhạy hơn, ước lượng đồng thời cả nhiệt không khí lẫn nhiệt khối tường.

Khi đem đo thực tế, nhóm gặp đúng kinh điển **Bias-Variance Trade-off** trong ML:

- Ở **phòng lớn** (nhiệt độ đổi chậm, nhiều nhiễu đo): mô hình đơn giản `M2` thắng vì ít bị dao động theo nhiễu (_low variance_), còn `M3` hay bị "tưởng tượng quá đà" (_high variance_).
- Ở **phòng nhỏ** (nhiệt độ nhảy nhanh, bị ảnh hưởng mạnh bởi tường): `M2` quá chậm nên đoán sai (_high bias_), còn `M3` bám sát nên thắng.

-> **Giải pháp - Online BMA (Bayesian Model Averaging):** Thay vì chọn cứng `M2` hay `M3`, ta cho **cả hai cùng chạy song song**. Sau mỗi 5 phút, thấy nhiệt độ thật, mô hình nào vừa đoán chuẩn hơn thì được tăng trọng số (độ tin cậy) cho bước tiếp theo. Kết quả: nó **tự động** nghiêng về `M3` ở phòng nhỏ và nghiêng về `M2` ở phòng lớn, không cần chỉnh tay theo từng tòa nhà.

#### 2. `State-Absorption` là gì và tại sao phải làm `Decoupled Dual-Observer`? (Giải quyết C2 - Tầng 2)

Đây là phát hiện khoa học đắt giá và dễ hiểu nhất của nhóm:

- Mỗi người ngồi trong phòng tỏa ra khoảng `70 W` nhiệt (như một bóng đèn sợi đốt). Khi người đó rời đi, phòng bỗng lạnh hơn một chút so với dự báo. Độ lệch bất thường này gọi là **phần dư (innovation)**. Dựa vào cú nhảy bất thường này, ta suy ra phòng nào vừa trống để giảm điều hòa (gọi là **nhả phòng**).
- **Nghịch lý xảy ra:** Nếu bạn dùng mô hình thông minh `M3` (Kalman 2 trạng thái) để dò người rời phòng, nó lại **dò tệ hơn** `M2`! Tại sao? Vì `M3` quá nhạy: thấy phòng hơi lạnh đi, nó lập tức điều chỉnh biến "nhiệt độ tường ẩn" để tự giải thích sự tụt nhiệt đó. Nó đã **"hấp thụ" mất dấu vết 70 W của người rời phòng vào trạng thái ẩn** -> gọi là **State-Absorption (Hấp thụ trạng thái)**.
- Hậu quả: Tín hiệu người rời phòng so với nhiễu nền (**SNR** - Signal-to-Noise Ratio) bị tụt gần một nửa, làm hệ thống hay đoán nhầm phòng đang có người thành phòng trống (**False-Release**). Mà tắt nhầm điều hòa phòng có người thì bị phạt Comfort nặng gấp 15-20 lần!

-> **Giải pháp - Decoupled Dual-Observer (Kiến trúc Bộ quan sát Kép Tách rời):** Thay vì bắt 1 bộ quan sát làm cả 2 việc mâu thuẫn nhau, ta **tách đôi**:

- **Bộ quan sát 1 (`Online BMA(M2, M3)`):** Chỉ lo dự báo nhiệt độ thật chuẩn để **điều khiển (Tầng 3)**.
- **Bộ quan sát 2 (`M2` cập nhật chậm):** Giữ nguyên độ "lì" để không hấp thụ cú nhảy 70 W, chuyên dùng để **dò người rời phòng (Tầng 2)** -> đạt **100% precision (0 lần tắt nhầm)** qua nhiều seed ngẫu nhiên.

#### 3. `Saturation Trap` và `Reward Misalignment` là gì? (Liên hệ C3 - Tầng 3)

Nhóm từng làm **Pillar 3** (bộ lập lịch sưởi sớm trước giờ làm để phòng không bị lạnh). Kết quả rất bất ngờ:

- Nó cắt được tới **87.5%** lỗi khó chịu (_Comfort_) và cứu tòa nhà lạnh cực độ (`0502`) rất tốt.
- Nhưng **tổng điểm cuộc thi lại tệ đi!** Lý do: (i) ở trời quá lạnh, cuộn sưởi mở hết 100% công suất vẫn không đủ kéo nhiệt lên (**Saturation Trap - Bẫy bão hòa chấp hành**); và (ii) công thức thưởng `0.6/0.2/0.2` khiến việc đốt gas sưởi sớm nhiều khi đắt hơn là chấp nhận chịu phạt lạnh nhẹ (**Reward Misalignment - Lệch mục tiêu thưởng**).
- Vì thế, Pillar 3 **không đưa vào file nộp điểm**, mà dùng làm một phát hiện phân tích sâu về giới hạn của hàm mục tiêu trong báo cáo.

#### 4. `A0 Switching Noise Floor` (`0.01 Pa`) và `OOD-12` là gì? (Kỷ luật đo đạc khoa học)

- **Sàn nhiễu chuyển mạch (`A0`):** Vì tòa nhà có nút bật/tắt rời rạc, chỉ cần bạn cộng thêm một nhiễu cực nhỏ `0.01 Pa` (nhỏ như hạt bụi, hoàn toàn vô nghĩa về mặt vật lý) vào áp suất quạt, nó vẫn có thể đẩy một cái máy tắt sớm hoặc muộn hơn 1 bước 5 phút, kéo theo hiệu ứng domino làm tổng điểm cả tháng lệch đi vài phần nghìn đến vài phần trăm. Nếu cải tiến của bạn là `-0.3%` mà sàn nhiễu ngẫu nhiên `A0` đã là `±0.5%`, thì cải tiến đó **chưa chắc là thật** (cần vượt sàn nhiễu với chỉ số tin cậy `\(|z| > 2\)`).
- **`OOD-12` (Out-Of-Distribution 12 tòa nhà):** Tập kiểm tra gồm **12 tòa nhà mới tinh chưa từng xuất hiện trong tập train** (trải đều 6 vùng khí hậu). Nếu chỉ đo trên các tòa `building_train_*` quen mặt thì không thể nói là giải quyết được C1 (Zero-Shot).

---

### Bước 4: Câu chuyện tổng thể hiện tại đang đi theo hướng nào?

Gom toàn bộ lại, hướng đi mới được 3 agent ở luồng chính phản biện và chốt lại **không phải là "khoe tôi tune được điểm cao"**, mà là một câu hỏi nghiên cứu sòng phẳng giữa **2 triết lý đối lập** đặt trên cùng một nền `HeatBalanceDispatch`:

> **Offline Black-Box Calibration (`alifeofavibecoder` / `RegimeHBD`, LB `0.00946`)** _vs._ **Online Structural Adaptation (`Online BMA + Decoupled Dual-Observer` của nhóm)** _dưới dịch chuyển đa tòa nhà (`OOD-12`) và nhiễu chuyển mạch (`A0`)._

Tại sao đây là hướng có **ROI cao nhất** (thắng cả hai cửa)?

1. **Cửa 1 (Nếu bản ghép `RegimeHBD + BMA + Decoupled` thắng vượt sàn nhiễu `A0` trên `OOD-12`):** Bạn chứng minh được 2 triết lý bổ trợ trực giao cho nhau, vừa có bài báo sắc nét vừa có cơ hội **phá kỷ lục Public LB `< 0.00946`**.
2. **Cửa 2 (Nếu `RegimeHBD` tụt phong độ/nổ comfort trên 12 tòa mới vì học tủ 23 hằng số, còn `Online BMA + Decoupled` ổn định hơn - hoặc cả hai hòa trong sàn nhiễu `A0`):** Bạn vẫn có kết quả khoa học cực mạnh về _sự quá khớp của CMA-ES offline vs độ bền zero-shot của thích nghi online_ và _giới hạn nhiễu chuyển mạch của benchmark_. Nhớ rằng trong rubric môn học, điểm LB chỉ chiếm `5/30`, còn **phương pháp + phân tích khoa học chiếm `~25/30`**.

---

### Bước 5: 4 điều BẮT BUỘC phải biết trước khi đi tiếp (để không bị hỏi vặn)

1. **Minh bạch nguồn gốc (Anti-Overclaim):** Điểm LB `0.00946` hiện tại là fork nguyên văn của `alifeofavibecoder` (`nmindui` + 23 hằng số CMA-ES), **không phải thuật toán do nhóm phát minh**. Đóng góp gốc của nhóm nằm ở: (a) `Online BMA(M2, M3)` giải Bias-Variance phòng lớn/nhỏ, (b) phát hiện `State-Absorption` và kiến trúc `Decoupled Dual-Observer`, (c) phân tích `Saturation Trap / Reward Misalignment`, và (d) thực nghiệm đối chứng công bằng trên `OOD-12` có đo sàn nhiễu `A0`.
2. **Tại sao phải chạy thêm `NB5A + NB5B` chứ không viết báo cáo ngay?** Vì kiểm toán vừa phát hiện **3 lỗ hổng sống còn** trong bộ số liệu `NB4` cũ:
    - Bảng `NB4` cũ đã so sánh nhầm với `nmindui` tắt dò người (`occ=False`), làm con số cải thiện `-0.64%` bị phồng (lợi ích ròng thật của Trụ 1 là khoảng `-0.22%` đến `-0.34%`).
    - Tập 6 kịch bản của `NB4` cũ thực chất có **0 tòa nhà mới** (toàn là `building_train_1/4/8`).
    - Chưa đo sàn nhiễu `A0`, và chưa có điểm Public LB thật cho `07_plus_p2_occ` (cũng tuyệt đối không nộp file `submit_nb4_best_aggressive.py` vì bị lỗi code tự chọn nhầm sang Pillar 3).
3. **Vì sao cắt bỏ hết các nhánh phụ xuống Appendix?** Các nhánh cũ trên nền `v6` (`H2`, `V25`, `V27a`, `V30 OptStart`, `ES`, `PPO`, `ret_flow`, `Plackett-Burman`) không nằm trên trục chính `HeatBalanceDispatch`. Đẩy chúng xuống Appendix dưới dạng bảng đối chiếu và sổ kết quả âm giúp thân bài giữ được **1 mạch lập luận liền mạch duy nhất**.
4. **Bản tóm tắt 4 câu để bạn tự nói trôi chảy về hướng nghiên cứu này (Elevator Pitch):**
    
    > _"Bài toán điều khiển HVAC đa tòa nhà là một bài toán POMDP lai zero-shot với 4 thách thức: tòa nhà mới hoàn toàn (C1), biến ẩn như khối nhiệt tường và vị trí người rời phòng bị trễ (C2), phạt tiện nghi cực nặng kèm nhiễu bật/tắt rời rạc (C3), và ngân sách CPU vài mili-giây (C4). Thay vì đi theo RL chậm hay rule cố định, họ mô hình hộp xám học trực tuyến (Online Grey-Box SysID) giải trực tiếp C1 và C4. Trên nền đó, chúng tôi chỉ ra hai đánh đổi căn bản - Bias-Variance theo kích thước phòng và hiện tượng State-Absorption khi bộ lọc quá nhạy tự hấp thụ mất tín hiệu người rời phòng - từ đó đề xuất kiến trúc Bộ quan sát Kép Tách rời (`Online BMA` để điều khiển, `M2` chậm để dò người). Cuối cùng, chúng tôi đối chiếu trực tiếp hướng thích nghi trực tuyến này với hướng hiệu chỉnh hộp đen ngoại tuyến (`CMA-ES / RegimeHBD`, notebook điểm cao nhất hiện tại) trên 12 tòa nhà hoàn toàn mới và sàn nhiễu chuyển mạch `A0`."_
    

---

Bạn thấy mạch giải thích trên còn khái niệm nào vẫn hơi mơ hồ (ví dụ: cơ chế tính trọng số của BMA, cách `M2` khác `M3` ở phương trình nào, hay tại sao `0.01 Pa` lại sinh ra nhiễu) thì cứ chỉ đúng chỗ đó để mình mổ xẻ sâu thêm trước khi bạn quay lại luồng chính chốt chạy `NB5A/NB5B` nhé.