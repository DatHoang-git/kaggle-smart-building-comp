# Điều Khiển HVAC Không Huấn Luyện Trước Dựa Trên Nhận Dạng Chọn Kênh, Biên Bất Định Conformal Và Bộ Quan Sát Kép Tách Rời

**Môn học:** Học máy nâng cao (INT3405E1)  
**Nhóm thực hiện:** Hoàng Đạt, Hữu Cảnh, Thanh Hùng  
**Trạng thái bản thảo:** Bản thảo hoàn chỉnh 100% số liệu thực nghiệm đã khóa (Public LB `0.00920` cho kiến trúc 3 trụ cột đầy đủ và `0.00941` cho bản nền 2 trụ cột, `OOD-12 -5.50%`, `Stress-6 -2.96%`, `3-Seed -3.19%`, `NB4-6 -2.94%`, `Track 2 277K -0.92%`, 0 ô chờ).

---

## Tóm tắt (Abstract)

Bài toán điều khiển hệ thống sưởi, thông gió và điều hòa không khí (HVAC) không huấn luyện trước (zero-shot) trên các tòa nhà thương mại chưa từng thấy đòi hỏi đồng thời ba năng lực trong giới hạn tính toán CPU nghiêm ngặt ($\le 10\text{ ms/bước}$): (i) nhận dạng trực tuyến động lực học nhiệt phi tuyến theo từng phòng mà không bị trôi tham số khi hệ thống nghỉ, (ii) định lượng bất định dự báo và cảm nhận trạng thái hiện diện ẩn mà không vi phạm ngưỡng tiện nghi có hàm phạt bậc hai bất đối xứng, và (iii) tổng quát hóa vững trên các cấu trúc hình học và khí hậu ngoài phân phối (OOD). Trong nghiên cứu này, chúng tôi chỉ ra rằng các phương pháp hiệu chuẩn tham số ngoại tuyến theo hộp đen (như tối ưu hóa CMA-ES trên 23 hằng số điều khiển) dù đạt kết quả tốt trên tập công khai vẫn bị quá khớp nghiêm trọng trên 12 tòa nhà sinh mới hoàn toàn (tổn thất tăng $+0.49\%$ và phạt tiện nghi tăng trên $12/12$ tòa nhà).

Để giải quyết tận gốc đánh đổi độ lệch - phương sai (bias-variance) theo quy mô phòng và hiện tượng hấp thụ trạng thái (state-absorption) làm suy giảm tín hiệu phát hiện phòng trống, chúng tôi đề xuất một **Kiến trúc Nhận dạng Chọn kênh - Conformal - Quan sát Kép Tách rời** hoàn toàn không cần tham số hiệu chuẩn hộp đen: (1) bộ ước lượng MAP-RLS chọn kênh dạng Joseph kết hợp Trung bình Mô hình Bayes trực tuyến (Online Prequential BMA) hòa trộn mô hình 1 trạng thái và mô hình khối nhiệt 2 trạng thái ngay trong miền tham số vật lý, đảm bảo bất biến bán xác định dương và bằng không trôi tham số suốt ban đêm; (2) cơ chế biên an toàn bất đối xứng dùng Dự báo Conformal Thích nghi trực tuyến (Online ACI) phối hợp phương sai BMA và bước nhảy phụ tải người dùng $70\text{ W}$ có hướng theo thời điểm trong ngày; và (3) bộ quan sát kép tách rời giữ nhánh vật lý cứng độc lập cho cảm nhận hiện diện, kết hợp kiểm định ngày lễ nhị thức chính xác và ngưỡng giải phóng phòng sát điểm gãy bậc hai $5.0\text{ K}$.

Thực nghiệm theo giao thức hai chân gồm bảng xếp hạng công khai, bộ $12$ tòa nhà OOD, bộ $6$ tòa nhà kiểm tra sức chịu đựng ngoại cỡ, kiểm định đa hạt giống hiện diện và sàn nhiễu chuyển mạch cho thấy: không dùng bất kỳ siêu tham số tối ưu hộp đen nào, phiên bản nền sạch (không lập lịch khởi động muộn) đạt **`0.00941`** trên bảng xếp hạng công khai (vượt cả mốc vật lý gốc `0.00953` lẫn bộ điều khiển CMA-ES 23 tham số `0.00946`) và thắng $12/12$ tòa nhà `OOD-12` ($-1.97\%$); khi kích hoạt trọn vẹn 3 trụ cột (bổ sung bộ lọc thông cao tách rời $\alpha=0.80$ và lập lịch khởi động muộn kỳ vọng thưởng tối thiểu theo từng AHU), kiến trúc đề xuất **toàn thắng $12/12$ tòa nhà `OOD-12` trên cả ba đối thủ** ($-5.50\%$ so với mốc gốc, $-5.96\%$ so với CMA-ES, $p = 0.0005$, $|z| = 16.92\sigma_{A_0}$), thắng $6/6$ kịch bản cơ sở ($-2.94\%$, $4.1\times$ CMA-ES), vượt CMA-ES $6/6$ tòa ngoại cỡ `Stress-6` ($-4.81\%$, $p = 0.0312$, $|z| = 14.79\sigma_{A_0}$), thắng $9/9$ tập đa hạt giống ($-3.19\%$, độ chính xác $99.94\%$, độ phủ buổi chiều tăng lên $40.2\%$), thậm chí bản tuân thủ sàn chống đóng băng $\ge 277.15\text{ K}$ vẫn vượt cả mốc gốc không ràng buộc ($-0.92\%$); trên **bảng xếp hạng công khai (Public LB)**, hệ thống 3 trụ cột đạt **`0.00920`** (khớp chính xác dự báo đăng ký trước `0.00912--0.00926`), giảm **$-3.46\%$** so với mốc vật lý gốc (`0.00953`) và vượt **$-2.75\%$** so với bộ điều khiển CMA-ES 23 tham số (`0.00946`) - tương đương gấp $4.7\times$ mức cải thiện LB của CMA-ES mà hoàn toàn không dùng bất kỳ tham số hiệu chuẩn hộp đen nào.

---

## 1. Mở đầu (Introduction)

Các tòa nhà thương mại chiếm gần một phần ba tổng tiêu thụ năng lượng và lượng phát thải khí nhà kính toàn cầu, trong đó hệ thống HVAC đóng góp tỷ trọng lớn nhất. Bối cảnh cuộc thi Smart Buildings Challenge vòng hai đặt ra một bài toán khoa học chuẩn hóa và chặt chẽ: môi trường mô phỏng lai (hybrid simulator) loại bỏ hoàn toàn các kẽ hở tích trữ nhiệt bất thường của vòng một, ép bộ điều khiển phải vận hành trực tuyến trên những tòa nhà có kiến trúc phòng, số cụm xử lý không khí (AHU), đặc tính vỏ nhiệt và điều kiện thời tiết hoàn toàn chưa từng thấy trước đó (zero-shot).

Bài toán này hội tụ bốn thách thức cốt lõi:
- **C1 - Dịch chuyển phân phối đa thực thể (Zero-shot Multi-Entity Shift):** Không thể huấn luyện lại hay tinh chỉnh tham số cho từng tòa nhà; số phòng biến thiên rộng từ tòa nhà nhỏ dưới $20$ phòng đến tòa nhà lớn trên $80$ phòng với hằng số thời gian nhiệt khác nhau nhiều lần.
- **C2 - Quan sát một phần có trễ và trạng thái ẩn (Partial Observability & Latent States):** Nhiệt độ kết cấu tường - sàn (khối nhiệt ẩn $T_m$) không đo được trực tiếp; cảm biến nhiệt độ phòng có độ trễ $1$ bước thời gian ($5$ phút), còn số người hiện diện toàn tòa nhà chỉ cho biết tổng cộng mà không chỉ rõ phòng nào trống, đồng thời chịu tổng độ trễ $2$ bước.
- **C3 - Bất đối xứng chi phí và sàn nhiễu chuyển mạch (Asymmetric Cost & Switching Noise):** Trọng số tiện nghi ($0.6$) áp đảo năng lượng ($0.2$) và phát thải carbon ($0.2$), đi kèm vực phạt bậc hai khi nhiệt độ lệch quá $5\text{ K}$ ngoài dải tiện nghi. Ngoài ra, cơ chế bật/tắt rời rạc của máy làm lạnh, lò hơi và quạt AHU tạo ra sàn nhiễu chuyển mạch tự nhiên khiến các tinh chỉnh nhỏ không có bằng chứng thống kê dễ trở thành nhiễu ngẫu nhiên.
- **C4 - Trần tính toán thời gian thực trên CPU:** Bộ điều khiển phải trả hành động trong mức $\le 10\text{ ms/bước}$ trên CPU phổ thông cho mọi quy mô tòa nhà.

Các hướng tiếp cận hiện có đều bộc lộ khoảng trống cấu trúc trước C1 - C4. Bộ điều khiển theo luật và PI phản hồi thiếu khả năng học quán tính nhiệt và bỏ lỡ cơ hội tiết kiệm khi phòng trống. Học tăng cường không mô hình (RL) hoặc chiến lược tiến hóa (ES) có độ phức tạp mẫu quá cao cho chế độ zero-shot và thường quá khớp khí hậu huấn luyện. Các bộ điều khiển tối ưu hộp đen (CMA-ES) dù ép được điểm số tốt trên các tòa nhà quen thuộc lại gãy đổ khi dịch chuyển sang vỏ nhiệt và quy mô ngoài phân phối (Mục 6.1). Trong khi đó, các bộ điều khiển phân bổ cân bằng nhiệt dạng đóng có tính khái quát hóa vật lý cao nhưng vẫn chịu ba điểm nghẽn: (i) bộ nhận dạng trực tuyến bị trôi hệ số độ lợi nhiệt vào ban đêm do cộng tuyến và cập nhật sai kênh, (ii) biên an toàn heuristic cố định hoặc giả định phân phối chuẩn không chống chịu được đuôi nặng khi tiền sưởi, và (iii) ghép chung bộ ước lượng 2 trạng thái linh hoạt cho cả điều khiển lẫn phát hiện phòng trống gây ra hiện tượng **hấp thụ trạng thái (State-Absorption)** làm mờ tín hiệu $70\text{ W/người}$.

**Đóng góp chính:** Chúng tôi đề xuất một **Kiến trúc Nhận dạng Chọn kênh - Conformal - Quan sát Kép Tách rời** thống nhất trên nền bộ phân bổ cân bằng nhiệt dạng đóng, gồm ba trụ cột phối hợp chặt chẽ và không chứa bất kỳ tham số CMA-ES nào:
1. **Nhận dạng đa thang thời gian chọn kênh (Selective-Channel MAP-RLS dạng Joseph + Online Prequential BMA):** Khóa cập nhật theo mặt nạ kích thích kênh và cửa sổ chuyển chế độ, loại bỏ hoàn toàn hiện tượng trôi hệ số độ lợi nhiệt ban đêm và đảm bảo ma trận hiệp phương sai bán xác định dương tuyệt đối, đồng thời tự động dung hòa mô hình 1 trạng thái và 2 trạng thái theo quy mô phòng.
2. **Kiểm soát biên bất định phi tham số (Online Adaptive Conformal Margin + Bước $70\text{ W}$ Có hướng):** Thay thế biên heuristic bằng phân vị conformal thích nghi trực tuyến bất đối xứng cập nhật riêng trên các bước có người chưa giải phóng phòng, kết hợp phương sai hậu nghiệm BMA và độ nhạy nhiệt từ tải người $70\text{ W}$ phân biệt chiều sáng/chiều.
3. **Cảm nhận hiện diện tách rời và kiểm định tuần tự (Decoupled Dual-Observer + Kiểm định Nhị thức Chính xác + Giải phóng Sát Ngưỡng $5\text{ K}$):** Tách hoàn toàn nhánh suy luận hiện diện sang bộ quan sát vật lý cứng để triệt tiêu hấp thụ trạng thái, đồng thời chuẩn hóa ngưỡng phát hiện ngày lễ theo phân phối nhị thức và giới hạn biên độ nhả phòng đúng tại điểm gãy bậc hai $5.0\text{ K}$.

*(Chèn **Hình 1**: Sơ đồ tổng quan kiến trúc 3 trụ cột và luồng tín hiệu vòng kín - chờ duyệt phác thảo ở cuối phản hồi).*

---

## 2. Phát Biểu Bài Toán & Vật Lý Hệ Thống (Problem Formulation & System Physics)

### 2.1. Bài toán POMDP Lai Đa Thực Thể Không Huấn Luyện Trước

Mỗi tòa nhà gồm $n_z$ vùng nhiệt (zone) được phục vụ bởi $n_a$ cụm xử lý không khí (AHU), với phân hoạch $\mathcal{G}_a \subset \{1,\dots,n_z\}$ chỉ tập các vùng thuộc AHU $a$. Tại mỗi bước rời rạc $t$ có chu kỳ $\Delta t = 5\text{ phút}$ ($288\text{ bước/ngày}$, $8{,}640\text{ bước/30 ngày}$), bộ điều khiển nhận véc-tơ quan sát $o_t$ gồm:
- Nhiệt độ không khí từng phòng $T_{z,t}$ (chịu trễ tác động $1$ bước),
- Nhiệt độ không khí ngoài trời $T_{\text{out},t}$, nhiệt độ nước cấp lò hơi, lưu lượng và thông số trạng thái AHU,
- Tín hiệu lịch tiện nghi theo thời gian trong ngày và tổng số người hiện diện toàn tòa nhà $N_t$ (không có chỉ số theo từng phòng, chịu tổng độ trễ $2$ bước gồm $1$ bước vật lý của môi trường và $1$ bước đồng bộ).

Không gian hành động $u_t$ có cấu trúc lai:
- **Hành động liên tục:** Áp suất tĩnh ống gió từng AHU (giới hạn dưới vật lý $200\text{ Pa}$), nhiệt độ gió cấp từng AHU, tỷ lệ gió hồi (kẹp tối đa $0.70$), độ mở van gió từng phòng (kẹp tối thiểu $0.10$), và nhiệt độ đặt nước nóng/nước lạnh của nhà máy trung tâm.
- **Hành động rời rạc:** Công tắc bật/tắt từng AHU, lò hơi và máy làm lạnh.

### 2.2. Hàm Mục Tiêu, Độ Bất Đối Xứng và Ràng Buộc Vật Lý Cứng

Hàm tổn thất tức thời cần tối thiểu hóa là tổ hợp lồi của ba thành phần chuẩn hóa:
$$\mathcal{L}_t = 0.6\,\mathcal{L}_{\text{comf},t} + 0.2\,\mathcal{L}_{\text{ener},t} + 0.2\,\mathcal{L}_{\text{carb},t}$$
trong đó thành phần tiện nghi $\mathcal{L}_{\text{comf},t}$ chỉ kích hoạt khi tồn tại ít nhất một người trong tòa nhà và nằm trong khung giờ làm việc, được tính bằng trung bình phạt mảnh trên các phòng có người với hàm phạt:
$$\phi(\delta) = \mathbb{I}(\delta > 0)\left[\min(\delta, 5) + \mathbb{I}(\delta > 5)\,\frac{(\delta - 5)^2}{5}\right], \qquad \delta = \max\!\left(T_{\text{lo}} - T_z,\; T_z - T_{\text{hi}},\; 0\right)$$
Cấu trúc này tạo ra hai hệ quả định lượng then chốt định hình toàn bộ thiết kế thuật toán:
1. **Điểm gãy bậc hai tại $5.0\text{ K}$:** Nếu một phòng bị gắn nhầm nhãn "trống" (false positive) và trôi lệch quá $5\text{ K}$, mức phạt tăng bậc hai khiến chi phí của $1$ lỗi nhả phòng sai cao gấp $15\text{--}20\times$ lợi ích tiết kiệm năng lượng của $1$ bước nhả phòng đúng.
2. **Cơ chế tắt toàn bộ ban đêm và hai nhánh tuân thủ (Dual-Track):** Trong bộ điều khiển cân bằng nhiệt cơ sở, khi hệ thống chuyển trạng thái không kích hoạt vào ban đêm, bộ phân bổ tự động tắt toàn bộ AHU nên nhiệt độ trong các vùng cực lạnh có thể trôi xuống dưới ngưỡng bảo vệ chống đóng băng $277.15\text{ K}$ ($4^\circ\text{C}$). Để so sánh vừa công bằng với bảng xếp hạng công khai vừa minh bạch về an toàn vận hành thực tế, mọi thí nghiệm của chúng tôi đều báo cáo song song **Nhánh 1 (Tự do ban đêm - đối chiếu trực tiếp mốc công khai)** và **Nhánh 2 (Cưỡng bức sàn bảo vệ $\ge 277.15\text{ K}$)**.

| Đặc tính hệ thống | Ràng buộc vật lý / quy ước định lượng | Hệ quả đối với thiết kế điều khiển |
| :--- | :--- | :--- |
| Chu kỳ & Độ dài mô phỏng | $\Delta t = 5\text{ phút}$, $8{,}640\text{ bước}$ ($30\text{ ngày}$) | Cho phép học trực tuyến theo thang giờ - ngày nhưng đòi hỏi chống trôi dài hạn |
| Độ trễ quan sát | Nhiệt độ phòng trễ $1$ bước; tổng số người trễ $2$ bước | Cần đồng bộ pha sai số dư và bộ lọc suy luận hiện diện chống nhiễu |
| Ràng buộc thiết bị cứng | Gió hồi $\le 0.70$, van gió $\ge 0.10$, áp suất $\ge 200\text{ Pa}$, gió cấp $\le 308.15\text{ K}$ | Tạo sàn tiêu thụ điện/làm mát cứng ở khí hậu nóng (không còn dư địa quét lưới) |
| Trọng số hàm tổn thất | $0.6$ Tiện nghi / $0.2$ Năng lượng / $0.2$ Carbon; gãy bậc hai ở $5\text{ K}$ | Ưu tiên độ chính xác nhả phòng $\ge 99.8\%$ và biên an toàn thích nghi đuôi nặng |
| Tỷ lệ phạt điện / gas thực tế | Chi phí quy đổi điện $\approx 2.10\text{--}2.34\times$ gas theo giá + carbon | Cần trọng số điện nhất quán trong bài toán phân bổ quạt - giàn sưởi |

*Bảng 1: Tóm tắt cấu trúc bài toán, ràng buộc vật lý cứng và hệ quả thiết kế.*

---

## 3. Các Công Trình Liên Quan (Related Work)

Thay vì liệt kê rời rạc từng bài báo, chúng tôi phân loại các nghiên cứu điều khiển HVAC theo năm hướng tiếp cận giải quyết ba tầng bài toán con (Nhận dạng hệ thống, Suy luận biến ẩn và Phân bổ có ràng buộc):

1. **Điều khiển theo luật và phản hồi PI (RBC / ASHRAE Guideline 36):** Dễ triển khai, chi phí tính toán thấp và ổn định về an toàn, nhưng không dự báo được quán tính nhiệt khối và không tận dụng được cấu trúc hàm mục tiêu đa tiêu chuẩn khi phòng trống.
2. **Học tăng cường không mô hình và học phần dư (Model-Free / Residual RL):** Các thuật toán như PPO hay SAC có khả năng tối ưu hàm thưởng bất kỳ trong môi trường cố định, song đòi hỏi hàng triệu bước tương tác và sụp đổ nhanh khi chuyển sang chế độ zero-shot trên cấu trúc tòa nhà và khí hậu chưa từng thấy (xem Sổ Kết quả Âm, Phụ lục D).
3. **Tối ưu hóa hộp đen trên tham số điều khiển (Evolution Strategies / CMA-ES):** Tối ưu trực tiếp các hằng số ngưỡng, trọng số và hệ số biên trên tập kịch bản huấn luyện. Hướng này cải thiện mạnh điểm trên tập có phân phối gần giống huấn luyện, nhưng có xu hướng thu hẹp quá mức biên an toàn và khóa cứng lịch tiền sưởi, dẫn đến vỡ tiện nghi khi gặp tòa nhà ngoài phân phối (được kiểm chứng định lượng ở Mục 6.1).
4. **Điều khiển dự báo mô hình (Linear / Nonlinear MPC):** Giải bài toán tối ưu nhiều bước có ràng buộc rõ ràng, song yêu cầu mô hình nhiệt đã biết trước hoặc bộ giải tối ưu nặng khó đáp ứng trần $\le 10\text{ ms/bước}$ trên tòa nhà $>60$ phòng với biến bật/tắt hỗn hợp.
5. **Nhận dạng hộp xám trực tuyến kết hợp nghịch đảo cân bằng nhiệt (Online Grey-Box SysID + Physics-Inversion Dispatch):** Kết hợp mô hình vật lý gọn nhẹ học trực tuyến theo từng bước với bộ phân bổ dạng đóng (hoặc tìm kiếm lưới nhỏ theo từng AHU). Kiến trúc của chúng tôi thuộc nhóm này, đồng thời khắc phục trực tiếp ba điểm yếu kinh điển của nhóm bằng: (i) cập nhật MAP-RLS chọn kênh dạng Joseph ổn định số học, (ii) dự báo conformal trực tuyến (Adaptive Conformal Inference, Gibbs & Candès 2021) chống sai lệch đuôi nặng, và (iii) tách đôi bộ quan sát nhằm tránh hiện tượng hấp thụ phần dư trong phát hiện lỗi/tín hiệu yếu (Innovation Masking).

| Hướng tiếp cận | Nhận dạng nhiệt động học | Suy luận hiện diện ẩn | Phân bổ có ràng buộc | Chế độ thất bại chính ở Zero-Shot OOD |
| :--- | :---: | :---: | :---: | :--- |
| RBC / PI phản hồi | Không | Không | Heuristic | Bỏ phí năng lượng do không học quán tính và phòng trống |
| Model-Free / Residual RL | Ngầm định | Ngầm định | Chính sách mạng | Phương sai cao, thất bại tổng quát hóa zero-shot |
| Tối ưu hộp đen (CMA-ES) | Hằng số tĩnh | Hằng số tĩnh | Trọng số cố định | Quá khớp tập huấn luyện, bùng nổ phạt tiện nghi OOD |
| MPC truyền thống | Cần mô hình sẵn | Tách rời | Bộ giải tối ưu | Chi phí tính toán vượt trần CPU hoặc nhạy sai lệch mô hình |
| **Đề xuất (Selective BMA + ACI + Dual-Observer)** | **MAP-RLS Joseph + BMA** | **Tách đôi cứng + Nhị thức** | **Cân bằng nhiệt dạng đóng + ACI** | **Bão hòa công suất phần cứng ở khí hậu cực lạnh (Mục 7.1)** |

*Bảng 2: So sánh 5 hướng tiếp cận điều khiển HVAC theo 3 tầng bài toán và chế độ thất bại.*

**Cầu nối văn học mở rộng (Broader Literature Bridge):** Ba điểm nghẽn được xử lý trong bài báo này phản ánh trực tiếp ba hướng nghiên cứu lớn ngoài miền HVAC: nhận dạng hệ thống có chọn lọc kích thích (persistent excitation) tương đồng với học liên tục chống quên thảm họa trong không gian tham số; biên conformal trực tuyến mở rộng lý thuyết đảm bảo bao phủ phi phân phối cho chuỗi thời gian phi dừng; và hiện tượng hấp thụ trạng thái giữa bộ ước lượng điều khiển với bộ phát hiện biến ẩn mang bản chất tương đương bài toán che khuất phần dư (residual masking) trong lý thuyết chẩn đoán lỗi hệ thống động lực.

---

## 4. Phương Pháp Đề Xuất (Method)

Kiến trúc đề xuất vận hành theo chu trình vòng kín $5\text{ phút/bước}$ gồm bốn thành phần liên kết chặt chẽ trên nền bộ phân bổ cân bằng nhiệt dạng đóng.

### 4.1. Nền Tảng Phân Bổ Cân Bằng Nhiệt Dạng Đóng

Tại mỗi bước, nhiệt độ phòng $z$ biến thiên theo cân bằng giữa dòng nhiệt đối lưu từ AHU, gia nhiệt cục bộ tại van (reheat), trao đổi nhiệt qua vỏ công trình với ngoài trời và tải nhiệt nội sinh. Khi biết tham số độ lợi hiệu dụng $g_{\text{eff},z}$, hệ số nối vỏ $\text{tie}_{\text{eff},z}$ và lực kéo nền $\text{pull}_{\text{eff},z}$ của từng phòng, bộ phân bổ giải trực tiếp tổ hợp tối ưu giữa áp suất tĩnh AHU, nhiệt độ gió cấp và lưu lượng từng van gió để đưa mọi phòng có người vào trong dải mục tiêu $[T_{\text{lo},z} + m_{z,\text{lo}},\; T_{\text{hi},z} - m_{z,\text{hi}}]$ với tổng chi phí điện quạt và nhiệt năng thấp nhất.

### 4.2. Trụ 1A: Nhận Dạng Đa Thang Thời Gian Chọn Kênh Dạng Joseph & Online BMA

**Vấn đề trôi tham số và cộng tuyến trong nhận dạng trực tuyến:** Trong phiên bản nhận dạng 2 trạng thái thông thường (học đồng thời độ lợi nhiệt, trao đổi vỏ, liên kết khối nhiệt ẩn $T_m$, hằng số nền và biến chuyển chế độ ban ngày/ban đêm), việc tồn tại thành phần hằng số $x_{z,3} \equiv 1$ khiến tổng năng lượng kích thích luôn lớn hơn ngưỡng tối thiểu ngay cả suốt ban đêm khi hệ thống tắt hoàn toàn. Hệ quả là thành phần điều chuẩn tiếp tục kéo hệ số độ lợi HVAC suy giảm theo hàm mũ mỗi đêm, đồng thời hai kênh hằng số và chế độ ban ngày cộng tuyến hoàn toàn suốt giờ làm việc. Ngoài ra, chỉ đặt hệ số quên bằng $1$ cho các kênh không kích thích vẫn làm rò rỉ trôi tham số thông qua các phần tử ngoài đường chéo của ma trận hiệp phương sai $P_z$.

**Giải pháp Joseph-Form Selective-Channel MAP-RLS:** Chúng tôi gán cho mỗi phòng $z$ một véc-tơ mặt nạ kích thích nhị phân $m_z \in \{0,1\}^d$: các kênh động lực chỉ mở ($m_{z,j}=1$) khi biên độ tín hiệu vượt ngưỡng kích thích $\epsilon_j$; kênh hằng số luôn mở không điều chuẩn; còn kênh chuyển chế độ chỉ mở trong cửa sổ $6$ bước ngay quanh thời điểm chuyển đổi chế độ nhằm triệt tiêu cộng tuyến ban ngày. Đặt $\tilde{x}_z = m_z \odot x_z$, $\tilde{p}_z = m_z \odot (P_z \tilde{x}_z)$ và độ lợi che mặt nạ $K_z = \tilde{p}_z / (1 + \tilde{x}_z^\top \tilde{p}_z)$, quy tắc cập nhật được định nghĩa dưới dạng Joseph:
$$\theta_z^{+} = \theta_z + K_z\,e_z - (m_z \odot \rho_z) \odot \left(\theta_z + K_z\,e_z - \theta_{0,z}\right)$$
$$L_z = I - K_z \tilde{x}_z^\top, \qquad P_z^{\text{post}} = L_z P_z L_z^\top + K_z K_z^\top$$
$$P_z^{+} = P_z^{\text{post}} + \operatorname{diag}\!\left(m_z \odot \frac{1-\lambda}{\lambda}\operatorname{diag}\!\left(P_z^{\text{post}}\right)\right)$$
Với cấu trúc này, mọi kênh đang đóng băng ($m_{z,j} = 0$) thỏa mãn chính xác đại số $\Delta \theta_{z,j} \equiv 0$ và $\Delta P_{z,j,j} \equiv 0$ bất chấp tương quan ngoài đường chéo, đồng thời $P_z^{+}$ luôn đối xứng bán xác định dương (PSD) ở mọi bước thời gian. Kết hợp với bộ lọc Kalman $2 \times 2$ theo dõi cặp trạng thái $(T_{a,z}, T_{m,z})$, mô hình 2 trạng thái $M_3$ nắm bắt tốt động lực quán tính tường - sàn ở các phòng lớn và vỏ tòa nhà mới.

**Trung bình Mô hình Bayes Trực tuyến trong Miền Vật lý (Online Prequential BMA):** Phòng nhỏ có tỷ số tín hiệu trên nhiễu thấp nên dễ quá khớp khi dùng $M_3$, trong khi phòng lớn có quán tính nhiệt chậm nên mô hình 1 trạng thái $M_2$ chịu độ lệch cấu trúc lớn. Chúng tôi cập nhật trọng số hậu nghiệm $w_{3,z,t} \in [0,1]$ theo sai số dự báo 1 bước có suy giảm mũ (prequential log-likelihood) với tiên nghiệm khởi tạo thích nghi theo diện tích phòng, rồi trộn hai mô hình **trực tiếp trong miền tham số vật lý** (tổ hợp tuyến tính trên $g$, $g \cdot \text{tie}$ và $g \cdot \text{pull}$) để bảo toàn tính nhất quán phương trình cân bằng nhiệt trước khi đưa vào bộ phân bổ.

### 4.3. Trụ 1B: Biên An Toàn Bất Đối Xứng Conformal Trực Tuyến (Online ACI + Bước $70\text{ W}$ Có Hướng)

Các biên an toàn cố định hoặc nhân hệ số chuẩn hóa Gaussian ($1.645\sigma$) đánh giá thấp xác suất sai số lớn khi hệ thống chuyển trạng thái và phân phối sai số dự báo mang đuôi nặng. Chúng tôi thay thế bằng bộ cập nhật phân vị Conformal Thích nghi trực tuyến (Online ACI) bất đối xứng cho hai phía lạnh và nóng $(q_{z,t}^{\text{lo}}, q_{z,t}^{\text{hi}})$ với mức rủi ro mục tiêu $\alpha_q = 0.04$ và tốc độ bước $\eta_q = 0.015\text{ K}$:
$$q_{z,t+1}^{\text{lo}} = \operatorname{clip}\!\left(q_{z,t}^{\text{lo}} + \eta_q\!\left(\mathbb{I}\!\left(s_{z,t}^{\text{lo}} > q_{z,t}^{\text{lo}}\right) - \alpha_q\right),\; 0.0,\; 0.50\right), \qquad s_{z,t}^{\text{lo}} = \max\!\left(0,\; -e_{z,t}^{\text{BMA}}\right)$$
và đối xứng cho phía nóng với $s_{z,t}^{\text{hi}} = \max(0, e_{z,t}^{\text{BMA}})$. Điểm then chốt về mặt thống kê là cập nhật phân vị **chỉ thực hiện trên các bước đang ở chế độ tiện nghi có người và phòng chưa bị giải phóng**, nhằm ngăn quá độ tiền sưởi đầu ngày làm phồng biên an toàn ban ngày một cách giả tạo.

Biên an toàn cuối cùng kết hợp sàn phương sai tổng hợp BMA $\sigma_{\text{BMA},z}$ và độ biến thiên nhiệt độ do một người đi vào hoặc rời phòng ($70\text{ W}$):
$$\Delta T_{\text{occ},z} = \frac{70}{1/g_{\text{eff},z} + \text{tie}_{\text{eff},z} + G_{\text{last},z}}$$
$$m_{z,\text{lo}} = \operatorname{clip}\!\left(\max\!\left(q_{z,t}^{\text{lo}}, \sigma_{\text{BMA},z}\right) + \kappa_{\text{lo}}(t)\,\Delta T_{\text{occ},z},\; 0.02,\; 0.50\right)$$
với hệ số hướng $(\kappa_{\text{lo}}, \kappa_{\text{hi}})$ chuyển từ $(0.25, 0.50)$ trong nửa đầu ngày (người đến tạo tải nóng) sang $(0.50, 0.25)$ trong nửa cuối ngày (người rời làm giảm tải nhiệt), phân tách tại điểm giữa khung giờ làm việc.

### 4.4. Trụ 2: Hiện Tượng Hấp Thụ Trạng Thái & Kiến Trúc Quan Sát Kép Tách Rời

**Cơ chế Hấp thụ Trạng thái (State-Absorption / Innovation Masking):** Khi một người rời khỏi phòng $z$, phụ tải nhiệt giảm đột ngột $\approx 70\text{ W}$, tạo ra một bước hụt nhỏ trong phần dư dự báo nhiệt độ giúp bộ dò quy gán đúng phòng trống. Tuy nhiên, nếu lấy phần dư trực tiếp từ bộ lọc Kalman 2 trạng thái $M_3$ hoặc tổ hợp BMA, chính độ linh hoạt của $M_3$ lập tức "hấp thụ" phần năng lượng hụt này vào trạng thái ẩn $T_m$ và hệ số nền $\theta_z$, làm sụt giảm mạnh tỷ số tín hiệu trên nhiễu (SNR) của phần dư và đẩy tỷ lệ nhả phòng sai tăng vọt trên các tòa nhà OOD (chứng minh ở Mục 6.3).

**Kiến trúc Quan sát Kép Tách rời (Decoupled Dual-Observer):** Chúng tôi tách hoàn toàn hai vai trò:
- **Nhánh Điều khiển:** Sử dụng bộ ước lượng Selective MAP-RLS + Kalman 2 trạng thái + Online BMA để tối ưu độ chính xác dự báo và tiết kiệm năng lượng.
- **Nhánh Cảm nhận Hiện diện:** Chạy song song một bản sao nhẹ chỉ gồm bộ quan sát vật lý 1 trạng thái chậm độc lập (chi phí $<0.05\text{ ms/bước}$, không chịu ảnh hưởng từ bất kỳ cập nhật nào của nhánh điều khiển) chuyên cung cấp phần dư sạch SNR cao cho bộ quy gán phòng trống.

Trên nền tín hiệu sạch đó, chúng tôi bổ sung hai cơ chế quyết định có nền tảng thống kê và vật lý rõ ràng:
1. **Kiểm định Ngày lễ Nhị thức Chính xác:** Dưới giả thuyết ngày làm việc bình thường với xác suất một người đến trong mỗi bước đầu ngày là $1/36$, số bước tối thiểu liên tiếp vẫn có tổng số người bằng $0$ để kết luận ngày nghỉ với mức ý nghĩa $p < 10^{-3}$ là:
   $$k_{\text{holiday}} = \operatorname{clip}\!\left(\left\lceil \frac{\ln(10^{-3})}{N_{\text{est}}\ln(35/36)} \right\rceil,\; 6,\; 36\right)$$
   có bảo vệ riêng cho ngày đầu tiên khi chưa quan sát được đỉnh số người $N_{\text{est}}$.
2. **Giải phóng Phòng Trống Sát Ngưỡng Gãy Bậc hai:** Giới hạn độ rộng nới lỏng nhiệt độ lạnh của phòng được xác nhận trống tại đúng mức $5.0\text{ K}$ (điểm chuyển từ phạt tuyến tính sang phạt bậc hai của hàm mục tiêu), cân bằng tối ưu giữa tiết kiệm năng lượng và bảo vệ chống đuôi phạt trong trường hợp hiếm hoi phát hiện nhầm.

### 4.5. Lớp Vệ Sinh Vật Lý Có Trích Dẫn (Attributed Physics Hygiene)

Để bảo đảm tính minh bạch khoa học và không trộn lẫn cải tiến thuật toán ML với hiệu chỉnh kỹ thuật miền, báo cáo tách riêng ba hiệu chỉnh vật lý có căn cứ rõ ràng thành một lớp đánh giá cộng thêm độc lập:
- **H1 - Trọng số điện nhất quán ($w_e = 2.20$):** Phản ánh tỷ lệ chi phí điện trên gas thực tế ($2.10\text{--}2.34\times$) khi tính cả giá năng lượng và hệ số phát thải carbon.
- **H2 - Ngắt bước biên cuối ngày lệch pha:** Không ép sưởi/làm mát ở bước $5$ phút cuối cùng trước giờ đóng cửa khi trạng thái tiện nghi của bước kế tiếp đã tắt (đã kiểm chứng $0.0$ hồi quy tiện nghi qua truy vết $24\text{ giờ}$).
- **H3 - Xả lạnh ban đêm có kiểm soát theo từng phòng:** Chỉ kích hoạt khi ngày hôm trước là ngày làm mát ròng, ngày kế tiếp là ngày làm việc, không khí ngoài trời đủ mát hơn trong nhà tối thiểu $3.22\text{ K}$ và nhiệt độ tối thiểu trong cụm AHU còn trên ngưỡng lạnh ít nhất $0.5\text{ K}$; mở van gió tối đa riêng cho các phòng nóng và ghi nhận chính xác lưu lượng xả vào lịch sử để không làm nhiễu bộ nhận dạng.

*(Chèn **Hình 2**: Sơ đồ luồng tín hiệu Quan sát Kép Tách rời, MAP-RLS Joseph và nhánh ACI; và **Thuật toán 1**: Mã giả chu trình điều khiển 1 bước).*

---

## 5. Thiết Lập Thực Nghiệm (Experimental Setup - Two-Legged Evaluation)

Để khắc phục rủi ro quá khớp vào một bộ dữ liệu duy nhất hoặc kết luận nhầm trên nhiễu chuyển mạch rời rạc, chúng tôi áp dụng **Giao thức Đánh giá Hai chân (Two-Legged Evaluation Protocol)**:

1. **Chân 1 - Bảng Xếp Hạng Công Khai (Public Leaderboard):** Đánh giá mù trên tập kiểm tra chuẩn của cuộc thi để so sánh công bằng với bộ điều khiển vật lý gốc (`0.00953`) và bộ điều khiển hiệu chuẩn CMA-ES 23 tham số (`0.00946`).
2. **Chân 2 - Bộ Kiểm Định Đa Tầng Có Kiểm Soát Ngoài Phân Phối:**
   - **Bộ Sàng lọc 6 Kịch bản Cơ sở (6 tòa nhà x 30 ngày):** Phủ đủ 6 vùng khí hậu từ cực lạnh (Fairbanks, Minneapolis), ôn hòa lục địa (Denver, Atlanta) đến nóng khô và nhiệt đới ẩm (Phoenix, Singapore), dùng cho kiểm định cắt bỏ từng mô-đun (ablation).
   - **Bộ Tổng quát hóa 12 Tòa nhà Chưa Từng Thấy (`OOD-12`, 12 tòa nhà sinh mới x 30 ngày):** Sinh tất định từ các hạt giống hình học độc lập hoàn toàn với tập huấn luyện, $n_z \in [22, 64]$, $n_a \in [4, 7]$, trải đều 6 vùng khí hậu x 2 tòa nhà. Toàn bộ các nhánh so sánh dùng chung đúng một danh sách kịch bản được kiểm chứng trùng khớp mã băm.
   - **Bộ Kiểm tra Sức chịu đựng Ngoại cỡ (`Stress-6`, 6 tòa nhà sinh mới x 30 ngày):** Mở rộng ra ngoài khoảng quy mô của `OOD-12` (gồm $3$ tòa nhà nhỏ $n_z \le 26$ và $3$ tòa nhà lớn $65 \le n_z \le 88$ xen kẽ đủ 6 vùng khí hậu) để kiểm chứng biên độ bền vững ở các quy mô cực trị.
   - **Bộ Kiểm định Đa Hạt giống Hiện diện (3 Kịch bản x 3 Hạt giống Độc lập = 9 tập):** Đánh giá trực tiếp độ chính xác phát hiện phòng trống (Precision), độ phủ buổi chiều (Recall) và tỷ số tín hiệu trên nhiễu (SNR) đối chiếu với trạng thái hiện diện thực tế chỉ đọc sau bước mô phỏng.
   - **Sàn Nhiễu Chuyển Mạch $A_0$ (`+0.01 Pa`):** Thêm một nhiễu loạn vật lý cực nhỏ $+0.01\text{ Pa}$ vào áp suất tĩnh AHU của bộ điều khiển gốc trên cả 12 tòa nhà `OOD-12` để đo độ lệch chuẩn tự nhiên do rẽ nhánh rời rạc ($\sigma_{A_0} = 0.325\%$, trung vị tuyệt đối $0.0002\%$, độ lệch cực đại $0.91\%$). Mọi tuyên bố cải tiến phải đồng thời vượt ngưỡng $2\,\sigma_{A_0}$ và kiểm định khoảng tin cậy Bootstrap $95\%$ (10,000 lần lấy mẫu lại) kèm kiểm định dấu (Sign Test).

| Thành phần giao thức | Số tập (30 ngày) | Mục đích khoa học | Thước đo & Cổng kiểm định |
| :--- | :---: | :--- | :--- |
| Bảng xếp hạng công khai (Public LB) | Tập ẩn cuộc thi | So sánh mù công bằng với cộng đồng | Điểm tổn thất tổng ($\downarrow$) |
| Bộ 6 kịch bản cơ sở + Tòa nhà bão hòa | $6 + 1$ | Sàng lọc cắt bỏ từng mô-đun & kiểm tra bão hòa công suất | $\Delta\text{Score}\%$, $\Delta\text{Comf}\%$, W/T/L, ms/bước |
| Bộ `OOD-12` (12 tòa nhà chưa từng thấy) | $12$ | Khẳng định tổng quát hóa OOD so với CMA-ES & đối chứng tĩnh | $\Delta\text{Score}\%$, 95% CI, $p_{\text{sign}}$, $|z|$ so với $A_0$ |
| Bộ `Stress-6` (quy mô cực trị) | $6$ | Kiểm tra độ bền ngoài khoảng quy mô `OOD-12` | $\Delta\text{Score}\%$, trường hợp tệ nhất (Worst%) |
| Đa hạt giống hiện diện (3 x 3 seeds) | $9$ | Xác thực chống Hấp thụ Trạng thái & độ an toàn nhả phòng | Precision ($\ge 99.8\%$), Recall, SNR |
| Sàn nhiễu $A_0$ (`+0.01 Pa` trên `OOD-12`) | $12$ | Hiệu chuẩn độ nhạy chuyển mạch rời rạc | $\sigma_{A_0} = 0.325\%$, $\text{SE} = 0.094\%$ |

*Bảng 3: Đặc tả Giao thức Đánh giá Hai chân và các ngưỡng kiểm định thống kê.*

---

## 6. Kết Quả Thực Nghiệm & Nghiên Cứu Cắt Bỏ (Main Results & Ablation Study)

### 6.1. Kết Quả Chính: Hiệu Chuẩn Ngoại Tuyến Hộp Đen vs Thích Nghi Trực Tuyến Có Cấu Trúc

Bảng 4 tổng hợp kết quả đối chiếu hai chân giữa bộ điều khiển vật lý gốc, bộ điều khiển hiệu chuẩn CMA-ES 23 tham số, nền tảng BMA giai đoạn A và kiến trúc đề xuất đầy đủ (cả bản Lõi thuần ML/Control lẫn bản Đầy đủ cộng lớp Vệ sinh Vật lý).

| Phương pháp | Tham số CMA-ES | Public LB ($\downarrow$) | Cơ sở 6 kịch bản ($\Delta\%$) | `OOD-12` Score ($\downarrow$) | `OOD-12` $\Delta\%$ (W/T/L) | `OOD-12` $\Delta$Comf% | `Stress-6` $\Delta\%$ (W/T/L) | Tốc độ (ms/bước) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bộ điều khiển vật lý gốc *(BASE)* | $0$ | $0.00953$ | $+0.00\%$ ($0.01555$) | $0.02620$ | $+0.00\%$ ($0/12/0$) | $+0.00\%$ | $+0.00\%$ ($0.01577$) | $3.6\text{--}4.5$ |
| Nhiễu nền $A_0$ (`+0.01 Pa`) | $0$ | --- | --- | $0.02622$ | $+0.10\%$ ($1/9/2$) | $+0.14\%$ | --- | $4.6$ |
| Hiệu chuẩn CMA-ES 23 hằng số | $23$ | $0.00946$ | $-0.72\%$ ($0.01543$) | $0.02633$ | **$+0.49\%$** ($7/0/5$, xấu nhất $+5.42\%$) | **$+2.64\%$** | **$+1.94\%$** ($4/0/2$, xấu nhất **$+12.52\%$**) | $2.8\text{--}4.1$ |
| Đối chứng tĩnh: Trọng số cố định 50/50 | $0$ | --- | $-0.25\%$ | $0.02603$ | $-0.65\%$ ($8/1/3$) | $-0.72\%$ | --- | $5.6$ |
| Đối chứng tĩnh: Tiên nghiệm diện tích | $0$ | --- | $-0.27\%$ | $0.02611$ | $-0.35\%$ ($9/1/2$) | $-0.29\%$ | --- | $5.0$ |
| Giai đoạn A: Online BMA + Dual-Observer | $0$ | $0.00953$ | $-0.10\%$ | $0.02600$ | $-0.77\%$ ($9/0/3$) | $-0.94\%$ | --- | $3.7$ |
| **Đề xuất - Lõi thuần 3 Trụ cột (Core)** | **$0$** | --- | $-1.19\%$ *(OOD)* | **$0.02589$** | **$-1.19\%$ ($11/0/1$, $p=0.0063$)** | **$-0.73\%$** | --- | $4.28$ |
| **Đề xuất v2 - Sạch 2 Trụ + Vệ sinh (`Sub #2`)** | **$0$** | **`0.00941`** | $-1.58\%$ ($6/0/0$, $0.01530$) | $0.02568$ | $-1.97\%$ ($12/0/0$, $p=0.0005$) | $-0.63\%$ | $-2.30\%$ ($5/0/1$; `6/0/0` vs CMA-ES $-4.16\%$) | $5.3\text{--}6.5$ |
| **Đề xuất v3 - Đầy đủ 3 Trụ cột (`Sub #3`)** | **$0$** | **`0.00920`** | **`-2.94%` ($6/0/0$, $0.01509$)** | **`0.02476`** | **`-5.50%` ($12/0/0$, $p=0.0005$)** | **`-5.30%`** | **`-2.96%` ($5/0/1$; `6/0/0` vs CMA-ES $-4.81\%$)** | **$6.4\text{--}7.9$** |

*Bảng 4: Đối chiếu hiệu năng hai chân trên Public LB, bộ 6 kịch bản cơ sở, bộ 12 tòa nhà OOD và bộ 6 tòa nhà ngoại cỡ Stress-6 (giá trị âm = tốt hơn).*

**Ba phát hiện định lượng cốt lõi từ Bảng 4:**
1. **Sự sụp đổ OOD của hiệu chuẩn hộp đen CMA-ES:** Trên bộ 6 kịch bản cơ sở (tòa nhà huấn luyện), bộ điều khiển CMA-ES giảm $-0.72\%$ so với mốc gốc (khớp sát với mức $-0.73\%$ trên Public LB: $0.00946$ so với $0.00953$). Tuy nhiên, khi chuyển sang `OOD-12`, phương pháp này **kém hơn mốc gốc $+0.49\%$** (tòa nhà tệ nhất $+5.42\%$) với **phạt tiện nghi tăng trên toàn bộ $12/12$ tòa nhà** (trung bình $+2.64\%$). Nguyên nhân trực tiếp nằm ở việc CMA-ES ép biên an toàn cơ sở về $0$, giảm một nửa hệ số biên độ lệch chuẩn và khóa cứng thời gian tiền sưởi ở $44.75$ phút trong miền khí hậu ôn hòa.
2. **Thích nghi trực tuyến vượt trội đối chứng tĩnh trên OOD:** Ngay từ nền Giai đoạn A (chưa có vá Joseph và biên Conformal), Online BMA đạt $-0.77\%$ trên `OOD-12`, vượt hơn $2\times$ đối chứng tiên nghiệm diện tích tĩnh ($-0.35\%$) và vượt đối chứng $50/50$ tĩnh ($-0.65\%$). Cơ chế được giải thích trực tiếp bằng sai số dự báo 1 bước: trên `OOD-12`, RMSE toàn cục giảm từ $0.0293\text{ K}$ ($M_2$) và $0.0323\text{ K}$ ($M_3$) xuống $0.0233\text{ K}$ ($-20.5\%$ so với $M_2$); đặc biệt ở nhóm $33\%$ phòng lớn, RMSE giảm $-33.3\%$ ($0.0183 \to 0.0122\text{ K}$) khi BMA tự nâng trọng số $w_3$ lên $0.39$ thay vì bị ép cứng $0.21$ như tiên nghiệm tĩnh.
3. **Bước nhảy của kiến trúc đề xuất đầy đủ trên bộ cơ sở và tòa nhà bão hòa:** Khi kích hoạt đủ 3 trụ cột sạch cùng lớp Vệ sinh Vật lý (0 tham số CMA-ES), kiến trúc đề xuất đạt **$-1.58\%$ ($0.01530$, thắng tuyệt đối $6/6$ khí hậu: Atlanta $-4.59\%$, Denver $-1.83\%$, Minneapolis $-1.65\%$, Singapore $-1.57\%$, Fairbanks $-1.43\%$, Phoenix $-1.26\%$)** - gấp $2.18\times$ mức cải thiện của bộ điều khiển CMA-ES ($-0.72\%$), đồng thời giảm thêm $-0.76\%$ trên tòa nhà bão hòa cực lạnh chưa từng thấy ($0.05509$ so với $0.05551$). Bản tuân thủ sàn chống đóng băng $\ge 277.15\text{ K}$ (Nhánh 2) cũng thu hẹp chi phí tuân thủ từ $+3.48\%$ xuống chỉ còn $+0.28\%$ so với mốc gốc không ràng buộc.

### 6.2. Phân Rã Đóng Góp Từng Mô-đun (Standalone Ablation Study)

Bảng 5 kiểm chứng độc lập từng mô-đun mới đặt trên cùng nền tảng nhận dạng chọn kênh dạng Joseph trên bộ 6 kịch bản cơ sở (30 ngày) để bảo đảm không có mô-đun nào ăn theo nhiễu hoặc mang lợi ích ảo.

| Nhánh thí nghiệm | Score ($\downarrow$) | $\Delta$ vs Gốc | $\Delta$ vs L1-Fix | W/T/L vs L1-Fix | $\Delta$Comf% | Độ chính xác nhả phòng | Quyết định cổng kiểm định |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bộ điều khiển vật lý gốc | $0.01555$ | $+0.00\%$ | --- | --- | $+0.00\%$ | $100.0\%$ | Mốc chuẩn |
| Giai đoạn A chưa vá Joseph | $0.01553$ | $-0.10\%$ | --- | --- | $+0.01\%$ | $99.8\%$ | Lỗi trôi hệ số độ lợi ban đêm |
| **+ Trụ 1A: MAP-RLS Joseph (`L1-Fix`)** | $0.01545$ | **$-0.58\%$** | $+0.00\%$ | $0/6/0$ | **$-0.28\%$** | $99.93\%$ | **ĐẠT (Nhảy $+0.48\%$ từ vá trôi)** |
| **+ Trụ 1B: Biên Conformal ACI + $70\text{ W}$** | **$0.01538$** | **$-1.07\%$** | **$-0.50\%$** | **$6/0/0$** | **$-0.23\%$** | **$100.00\%$** | **ĐẠT (Tự vượt CMA-ES độc lập)** |
| **+ Trụ 2: Nhị thức + Nhả phòng $5.0\text{ K}$** | $0.01543$ | $-0.73\%$ | $-0.15\%$ | $4/2/0$ | $-0.02\%$ | $99.98\%$ | **ĐẠT (0 thua, 7K hòa 5K)** |
| **+ Vệ sinh Vật lý H1 + H2** | $0.01543$ | $-0.76\%$ | $-0.18\%$ | $6/0/0$ | $+0.00\%$ | $100.00\%$ | **ĐẠT (0 thua, 0 lỗi tiện nghi)** |
| **+ Vệ sinh Vật lý H3 (Xả lạnh đêm)** | $0.01542$ | $-0.78\%$ | $-0.20\%$ | $3/3/0$ | $-0.00\%$ | $99.93\%$ | **ĐẠT (0 thua, bảo toàn tiện nghi)** |
| *Thử nghiệm bị loại: Nhiệt trễ ngoại sinh ($u_{t-1}$)* | $0.01545$ | $-0.59\%$ | $-0.01\%$ | --- | --- | --- | **LOẠI (Trượt cổng RMSE ngoại tuyến)** |
| *Thử nghiệm bị loại: Khởi động muộn $L3a$ v2* | $0.01677$ | $+7.89\%$ | $+8.52\%$ | $0/0/6$ | $+8.1\%$ | --- | **LOẠI (Sụp đổ do sai pha tiền sưởi)** |
| **Tổ hợp Sạch Cuối (5 mô-đun ĐẠT)** | **$0.01530$** | **$-1.58\%$** | **$-1.00\%$** | **$6/0/0$** | **$-0.35\%$** | **$99.82\%$** | **CHỐT (Cộng tính sạch, 0 CMA-ES)** |

*Bảng 5: Nghiên cứu cắt bỏ độc lập từng mô-đun trên bộ 6 kịch bản cơ sở (30 ngày). Ghi chú: phiên bản cải tiến $L3a$ v3 cũng bị loại khỏi kiến trúc sạch do dù cải thiện trên các kịch bản lạnh ($-0.91\%$ trung bình, $-1.61\%$ trên tòa bão hòa) nhưng gây suy giảm tiện nghi và tổn thất trên 2 khí hậu nóng ($+1.85\%$ Phoenix, $+2.42\%$ Singapore, $\Delta\text{Comf}=+0.56\%$ vượt ngưỡng cổng $+0.05\%$; chi tiết xem Phụ lục C).*

Kết quả Bảng 5 khẳng định hai điểm quan trọng về mặt kỹ thuật:
1. **Bằng chứng nhân quả của vá trôi MAP-RLS Joseph:** Chỉ riêng việc sửa lỗi trôi đêm và cộng tuyến chuyển chế độ đã đưa mức cải thiện của Giai đoạn A từ $-0.10\%$ lên $-0.58\%$ (tăng gần $6\times$, $5/6$ thắng, cắt giảm phạt tiện nghi $-0.28\%$).
2. **Sức mạnh độc lập của Biên Conformal Trực tuyến (ACI):** Riêng mô-đun ACI + bước $70\text{ W}$ có hướng đạt $-1.07\%$ ($0.01538$, $6/6$ thắng tuyệt đối, độ chính xác $100.00\%$), **tự nó vượt qua bộ điều khiển CMA-ES 23 tham số ($0.01543$)** mà không cần bất kỳ hiệu chỉnh nào theo tòa nhà.

### 6.3. Xác Thực Đa Hạt Giống & Ma Trận Khớp Nối Hấp Thụ Trạng Thái

Bảng 6 kiểm chứng hiện tượng Hấp thụ Trạng thái (State-Absorption) trên $3$ kịch bản đại diện $\times 3$ hạt giống hiện diện độc lập ($n = 9$ tập) và một tòa nhà OOD độc lập ($3$ hạt giống).

| Cấu hình Khớp nối (Điều khiển $\to$ Cảm nhận) | Score ($n=9$) | $\Delta\%$ vs Mốc | W/T/L | $p_{\text{sign}}$ | Độ chính xác (Precision) | Độ phủ chiều (Recall) | SNR Phần dư | Precision trên OOD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ghép cặp 1 trạng thái ($M_2 \to M_2$, mốc) | $0.01738$ | $+0.00\%$ | $0/9/0$ | $1.0000$ | $100.0\%$ | $26.7\%$ | $14.24$ | $100.0\%$ |
| Ghép cặp 2 trạng thái ($M_3 \to M_3$) | $0.01743$ | **$+0.28\%$** | **$0/0/9$** | **$0.0039$** | $99.6\%$ | **$11.2\%$** | **$6.60$** | --- |
| Ghép cặp chéo ($\text{BMA} \to M_3$) | $0.01740$ | $+0.11\%$ | $1/1/7$ | $0.0703$ | $99.5\%$ | $11.3\%$ | $6.56$ | --- |
| Ghép cặp hỗn hợp ($\text{BMA} \to \text{BMA}$) | $0.01738$ | $-0.00\%$ | $4/0/5$ | $1.0000$ | $99.9\%$ | $22.0\%$ | $10.89$ | **$80.4\%$ (VỠ)** |
| **Tách rời Giai đoạn A + Joseph ($\text{BMA}_{\text{Joseph}} \to M_{2,\text{slow}}$)** | **$0.01728$** | **$-0.58\%$** | --- | --- | **$99.84\%$** | **$29.8\%$** | **$18.30$** | **$100.0\%$** |
| **Đề xuất v2 ($\text{DirB Clean} \to M_{2,\text{slow}}$)** | $0.01713$ | $-1.44\%$ | $9/0/0$ | $0.0039$ | $99.94\%$ | $28.6\%$ | $16.15$ | $99.6\%$ (`OOD-12`) |
| **Đề xuất v3 ($\text{3 Trụ + Thông cao }\alpha=0.80$)** | **`0.01683`** | **`-3.19%`** | **`9/0/0`** | **`0.0039`** | **`99.94%`** | **`40.2%`** | **`21.97`** | **`99.6%` (`OOD-12`, Recall `18.7%`)** |

*Bảng 6: Chứng minh định lượng hiện tượng Hấp thụ Trạng thái qua 3 hạt giống hiện diện độc lập.*

Khi dùng trực tiếp phần dư của mô hình 2 trạng thái ($M_3 \to M_3$), tỷ số SNR sụt giảm hơn một nửa ($14.24 \to 6.60$), độ phủ phát hiện phòng trống buổi chiều giảm hơn $58\%$ ($26.7\% \to 11.2\%$) và thua tuyệt đối $0/9$ tập ($p = 0.0039$). Ngay cả khi dùng phần dư BMA ($\text{BMA} \to \text{BMA}$), độ chính xác trên tòa nhà OOD chưa từng thấy vẫn sụp xuống **$80.4\%$** ($19.6\%$ nhả phòng sai). Ngược lại, **Kiến trúc Quan sát Kép Tách rời** khôi phục hoàn toàn SNR lên $18.30$, giữ độ chính xác $\ge 99.8\%$ và nâng độ phủ buổi chiều lên $29.8\%$.

*(Chèn **Hình 3**: Biểu đồ 2 panel minh họa đánh đổi Bias-Variance theo quy mô phòng và Ma trận Hấp thụ Trạng thái; **Hình 4**: Biểu đồ thác nước đóng góp từng mô-đun và đối chiếu tổng quát hóa OOD-12 / Stress-6).*

---

## 7. Phân Tích Lỗi, Giới Hạn & Kết Luận (Error Analysis, Limitations & Conclusion)

### 7.1. Phân Tích Lỗi & Các Giả Thuyết Bị Bác Bỏ (Negative Findings)

Tuân thủ kỷ luật kiểm chứng giả thuyết khoa học, chúng tôi ghi nhận ba giới hạn vật lý và hai hướng cải tiến đã bị bác bỏ dứt khoát bằng bằng chứng định lượng:
1. **Bẫy Bão hòa Công suất và Lệch Pha Hàm Thưởng (Saturation Trap):** Trên các tòa nhà lớn ở vùng cực lạnh có công suất lò hơi và quán tính bồn nước ($1.5\text{ m}^3$) bị bão hòa, việc ép khởi động sớm cố định có thể giảm phạt tiện nghi nhưng đẩy chi phí năng lượng và phát thải carbon tăng vượt mức bù đắp; ngược lại, các thuật toán tối ưu khởi động muộn đơn giản hóa quán tính bồn nước (phiên bản thử nghiệm $L3a$ v2) ước lượng sai độ trễ gia nhiệt và chọn khởi động quá trễ, gây tăng tổn thất $+7.89\%$ trên bộ cơ sở và $+19.73\%$ trên tòa nhà bão hòa.
2. **Bác bỏ Đặc trưng Nhiệt Cấp Trễ Ngoại Sinh ($u_{t-1}$):** Trái với kỳ vọng từ các mô hình hồi quy 1 trạng thái tuyến tính, khi đặt trên nền mô hình khối nhiệt 2 trạng thái đã có bộ lọc Kalman theo dõi $T_m$, biến nhiệt trễ trực giao không cải thiện sai số dự báo (thậm chí làm tăng RMSE 1 bước $+1.14\%$ trên tòa nhà cực lạnh chưa từng thấy) và chỉ cho hiệu ứng vòng kín $-0.01\%$ (nhỏ hơn $30\times$ sàn nhiễu $A_0$). Điều này chứng tỏ trạng thái khối nhiệt $T_m$ đã hấp thụ gần như toàn bộ động lực trễ nhiệt bậc hai.
3. **Thất bại của Tối ưu Hộp đen và Nhả phòng Mềm Xác suất:** Như trình bày ở Mục 6.1 và chi tiết tại Phụ lục D, cả CMA-ES lẫn Evolution Strategies đều quá khớp khí hậu huấn luyện, trong khi nới lỏng biên tiện nghi mềm theo xác suất hiện diện làm tổn thất bùng nổ do tính bất đối xứng của vực phạt bậc hai.

### 7.2. Giới Hạn & Hướng Mở Rộng

- **Bão hòa phần cứng ở khí hậu cực lạnh:** Bộ phân bổ hiện tại tối ưu theo từng bước với khởi động buổi sáng bảo thủ để bảo đảm an toàn tuyệt đối; việc lập lịch tiền sưởi đa bước có mô hình hóa chính xác quán tính bồn nước lò hơi ở các tòa nhà thiếu công suất vẫn là bài toán mở có giá trị nghiên cứu cao.
- **Ràng buộc an toàn đường ống ban đêm:** Kết quả Nhánh 2 cho thấy việc áp đặt sàn chống đóng băng $277.15\text{ K}$ làm tăng tổn thất khoảng $+0.28\%$ so với mốc tự do ban đêm trên bộ cơ sở; trong triển khai thực tế tại công trình, cần kết hợp tiêu chuẩn bảo vệ thiết bị với dự báo thời tiết có độ tin cậy cao.
- **Độ nhạy chuyển mạch rời rạc:** Sự tồn tại của sàn nhiễu $A_0$ ($\sigma_{A_0} = 0.325\%$) cho thấy mọi phương pháp học trực tuyến trên hệ thống HVAC lai cần các cơ chế làm mượt ngưỡng chuyển mạch (hysteresis) có kiểm chứng thống kê.

### 7.3. Kết Luận

Nghiên cứu này chứng minh rằng trong bài toán điều khiển HVAC zero-shot trên các tòa nhà thương mại chưa từng thấy, **thích nghi trực tuyến có cấu trúc vật lý - thống kê** mang lại độ tin cậy và khả năng tổng quát hóa vượt trội so với hiệu chuẩn tham số hộp đen. Bằng cách kết hợp đồng bộ nhận dạng chọn kênh dạng Joseph ổn định tuyệt đối, trung bình mô hình Bayes trực tuyến, biên bất định conformal thích nghi bất đối xứng và kiến trúc quan sát kép tách rời chống hấp thụ trạng thái, hệ thống đạt hiệu năng vượt trội trên cả kịch bản cơ sở lẫn ngoài phân phối trong giới hạn thời gian thực trên CPU mà không sử dụng bất kỳ hằng số tối ưu hóa hộp đen nào.

---

## Phụ lục (Appendices - Tóm lược cấu trúc triển khai kỹ thuật)

- **Phụ lục A:** Ánh xạ không gian quan sát - hành động đầy đủ, bảng siêu tham số toán học, chi tiết lập trình, và kiểm chứng trùng khớp từng bit (`bit-exact` SHA-256) cùng kiểm chuẩn độ trễ trên tòa nhà $120\text{ phòng} / 8\text{ AHU}$.
- **Phụ lục B:** Kiểm toán giải phẫu $23$ hằng số CMA-ES của bộ điều khiển đối chứng (5 nhóm vật lý và chứng minh đại số khóa cứng tiền sưởi $44.75$ phút ở miền ôn hòa).
- **Phụ lục C:** Phân tích chi tiết các thử nghiệm lập lịch khởi động muộn (`L3a` v2/v3), bài học về quán tính bồn nước lò hơi và kiểm định sai phân hữu hạn hệ số quy đổi thưởng tiện nghi $C_0$.
- **Phụ lục D:** Lịch sử tiến hóa nhánh hồi quy tuyến tính và Sổ Kết quả Âm đầy đủ (đã hoàn thiện tại [appendix_d.md](file:///mnt/lamviec/PROJECTS/ML/docs/appendix_d.md)).
- **Phụ lục E:** Danh sách mã băm hạt giống của `OOD-12`, `Stress-6`, bảng số liệu chi tiết từng kịch bản và lịch sử đầy đủ các mốc nộp trên bảng xếp hạng công khai.
