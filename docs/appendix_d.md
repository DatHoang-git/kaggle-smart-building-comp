## Phụ lục D: Lịch sử Tiến hóa Nhánh Nền Hồi quy Tuyến tính và Sổ Kết quả Âm

Phụ lục này tổng hợp toàn bộ quá trình nghiên cứu thăm dò trên nhánh bộ điều khiển hồi quy tuyến tính trực tuyến (`v6` đến `V30`), bao gồm lộ trình cải tiến tuần tự, cơ chế kiểm chứng trùng khớp từng bit (`bit-exact`), các phân tích về thiên lệch chọn tham số cũng như rủi ro quy chế vận hành, và sổ ghi chép đầy đủ các hướng thử nghiệm thất bại (kết quả âm). Nhánh thực nghiệm này đóng vai trò làm rõ giới hạn trần của kiến trúc hồi quy tuyến tính, từ đó cung cấp động lực thực nghiệm để nhóm chuyển dịch sang nền tảng cân bằng nhiệt vật lý đa mô hình ở thân bài chính.

### D.1. Mạch Tiến hóa Trên Nền Hồi quy Tuyến tính (`v6` $\rightarrow$ `V30`)

Trên nền tảng bộ điều khiển nhận dạng hệ thống trực tuyến cơ sở (`v6`, `AdaptiveHVACPolicy`), nhóm tiến hành nâng cấp tuần tự theo nguyên tắc cộng dồn có kiểm chứng từng bước:

1. **Bộ điều khiển cơ sở (`v6`):** Sử dụng thuật toán bình phương tối thiểu đệ quy (RLS, hệ số quên $0.997$) để ước lượng trực tuyến $6$ tham số nhiệt động lực học cho từng phòng và thực hiện quét lưới tìm điểm vận hành tối ưu $5$ phút một lần. Mô hình này đạt mức tổn thất $0.00994$ trên bảng xếp hạng công khai (Public LB). Hạn chế cốt lõi của `v6` là tầm nhìn tối ưu ngắn hạn ($1$ bước $5$ phút) và việc áp đặt điều kiện tiện nghi cho toàn bộ các phòng ngay khi tòa nhà có ít nhất một người hiện diện.
2. **Tích hợp bộ luật vật lý ban đêm và cuối tuần (`H2` / `V23`):** Bổ sung ba cơ chế vật lý không cần tham số học: (i) làm mát tiền điều hòa miễn phí bằng gió ngoài trời vào ban đêm khi nhiệt độ môi trường thấp hơn trong nhà; (ii) ngắt sưởi sớm trước giờ đóng cửa lúc 18:55 để tận dụng quán tính nhiệt của kết cấu tòa nhà; và (iii) hạ giới hạn nhiệt độ bảo vệ cuối tuần xuống $268\text{ K}$ nhằm giảm tiêu thụ gas sưởi. Tổ hợp `H2` giúp giảm tổn thất trung bình trên bộ $10$ kịch bản huấn luyện xuống $-1.84\%$ và cải thiện điểm Public LB từ $0.00994$ xuống $0.00983$.
3. **Ghép cảm biến hiện diện chặt chẽ (`V27a`):** Kế thừa cơ chế phát hiện phòng trống theo từng vùng (per-zone occupancy gating) từ kiến trúc `nmindui` đặt lên trên nền `H2`, cho phép đưa các phòng không có người sử dụng trong giờ làm việc về chế độ tiết kiệm năng lượng thay vì sưởi hoặc làm mát đồng loạt. Bước cải tiến này giúp tổn thất trung bình cục bộ giảm thêm $-2.92\%$ so với `v6` và đưa điểm Public LB xuống mức $0.00975$.
4. **Khởi động tối ưu buổi sáng thích nghi (`V30` / `V31`):** Thay thế ngưỡng sưởi sớm cố định $2$ giờ của `v6` bằng bộ ước lượng tốc độ gia nhiệt trực tuyến theo từng cụm AHU (`OptStartPolicy`), tự động tính thời điểm khởi động dựa trên độ lệch nhiệt độ thực tế và tốc độ đáp ứng nhiệt của từng cụm phòng. Trên bộ $10$ kịch bản nội bộ, `V30` cải thiện thêm $-0.83\%$ so với `V27a` (tổng mức giảm đạt $-3.73\%$ so với `v6`), tuy nhiên chưa được kiểm định trên bảng xếp hạng công khai do nhóm chuyển trọng tâm sang kiến trúc cân bằng nhiệt vật lý.

### D.2. Kỷ luật Kiểm chứng `Bit-Exact` và Đánh giá Trung thực Rủi ro Kỹ thuật

Để loại trừ sai số do lỗi lập trình khi mở rộng tính năng, mọi biến thể đều được triển khai dưới dạng lớp bọc kế thừa (`KnobPolicy`) đặt ngoài mã nguồn gốc `v6`. Khi tắt toàn bộ công tắc tính năng mới, đầu ra hành động liên tục và rời rạc của lớp bọc được kiểm tra trùng khớp từng bit (`np.array_equal` và đối chiếu mã băm SHA-256) so với phiên bản gốc trên toàn bộ chuỗi $8640$ bước mô phỏng.

Bên cạnh các cải tiến đạt được, báo cáo ghi nhận trung thực hai giới hạn kỹ thuật của nhánh `v6` đến `V30`:

* **Thiên lệch chọn siêu tham số (`os_min_obs=20`):** Khi thử nghiệm khởi động tối ưu `V30` với ngưỡng kích hoạt mặc định `os_min_obs=0`, hiệu năng bị suy giảm $+0.63\%$ so với `V27a` do dữ liệu ước lượng tốc độ gia nhiệt trong các ngày đầu chưa hội tụ. Việc nâng ngưỡng lên `os_min_obs=20` giúp loại bỏ nhiễu giai đoạn đầu và đem lại mức giảm $-0.83\%$, nhưng lựa chọn này được thực hiện sau khi quan sát kết quả trên bộ $10$ kịch bản huấn luyện nên tồn tại rủi ro thiên lệch lựa chọn (selection bias) trên tập ngoài phân phối (OOD).
* **Rủi ro quy chế vận hành của ngưỡng nhiệt cuối tuần $268\text{ K}$:** Trong thành phần `H2`, việc hạ sàn nhiệt độ bảo vệ cuối tuần xuống $268\text{ K}$ ($-5.15^\circ\text{C}$) mang lại lợi ích tiết kiệm năng lượng lớn trên môi trường mô phỏng, song mức nhiệt dưới điểm đóng băng này có nguy cơ vi phạm quy chuẩn vận hành tòa nhà thực tế (chống đóng băng đường ống nước). Nếu áp dụng ngưỡng an toàn $274\text{ K}$ ($+0.85^\circ\text{C}$), mức cải thiện của tổ hợp `H2` giảm nhẹ từ $-1.84\%$ xuống còn $-1.52\%$, cho thấy phần lớn hiệu quả của `H2` vẫn đến từ cơ chế làm mát ban đêm và ngắt sưởi sớm cuối ngày.

### D.3. Sổ Kết quả Âm (Negative Results Log)

Trong quá trình nghiên cứu, nhóm đã thực nghiệm có hệ thống nhiều phương pháp tối ưu hóa hộp đen, học tăng cường và mở rộng không gian trạng thái. Bảng A3 tổng hợp toàn bộ $9$ hướng thử nghiệm không đạt tiêu chuẩn chấp nhận trên bộ đánh giá chéo $10$ kịch bản và bị loại bỏ khỏi kiến trúc cuối cùng.

| Mã thử nghiệm | Mô tả kỹ thuật | Kết quả cục bộ (so với mốc đối chiếu) | Nguyên nhân vật lý và thống kê dẫn đến loại bỏ |
| :--- | :--- | :--- | :--- |
| `V7–V9` | Quét lưới đơn biến và đa biến các hằng số có sẵn của `v6` (`gas_weight`, `water_target`, `prestart`, `margin`) | Dao động trong khoảng $\pm 0.5\%$ so với `v6` ($0.00994$) | Chỉ điều chỉnh tham số trên cấu trúc luật cố định không khắc phục được điểm mù về trạng thái phòng trống và tầm nhìn ngắn hạn $1$ bước. |
| `V20 / V24 ES` | Chiến lược tiến hóa (Evolution Strategies) tối ưu bộ trọng số trên tập con $3$ kịch bản đại diện | Cải thiện $-1.5\%$ trên $3$ kịch bản train, tệ hơn $+0.4\%$ trên $7$ kịch bản giữ riêng | Quá khớp nghiêm trọng với đặc thù khí hậu của tập con huấn luyện; mất khả năng tổng quát hóa khi gặp tòa nhà có quán tính nhiệt khác biệt. |
| `PPO RL` | Học tăng cường PPO huấn luyện chính sách điều khiển trực tiếp | Chậm hội tụ, tổn thất cao hơn đáng kể so với baseline vật lý | Không gian hành động hỗn hợp (liên tục và rời rạc) kết hợp độ trễ quan sát và chu kỳ nhiệt dài $24$ giờ gây phương sai gradient rất lớn. |
| `V25` (Thả mềm xác suất) | Nới lỏng ràng buộc tiện nghi theo xác suất hiện diện thay vì ngắt cứng | Tổn thất tăng gấp $15\text{--}20$ lần trên các kịch bản có người | Hệ số phạt tiện nghi trong hàm mục tiêu lớn hơn nhiều lần chi phí năng lượng; chỉ cần sai lệch nhỏ khi có người làm điểm phạt tăng vọt. |
| `Plackett-Burman` | Thiết kế thí nghiệm sàng lọc tuyến tính $12$ lượt chạy cho $8$ tham số | Không tìm được tổ hợp cải thiện ổn định qua các vùng khí hậu | Tương tác giữa các tham số nhiệt động lực học mang tính phi tuyến mạnh và phụ thuộc chặt vào vùng khí hậu (nóng ẩm so với cực lạnh). |
| `ret_flow` | Bổ sung đặc trưng lưu lượng gió hồi vào vector hồi quy RLS | Tăng sai số dự báo trên các tòa nhà đánh giá OOD | Gây đa cộng tuyến với biến lưu lượng gió cấp và làm tăng số chiều tham số cần nhận dạng trực tuyến trong giai đoạn đầu chưa đủ dữ liệu. |
| `rls_ff` | Điều chỉnh hệ số quên của bộ lọc RLS (từ $0.997$ sang các mức $0.990\text{--}0.999$) | Giảm nhẹ $-0.1\%$ đến $-0.2\%$, không có ý nghĩa thống kê | Nằm hoàn toàn trong vùng sàn nhiễu chuyển mạch rời rạc của hệ thống HVAC, không tạo ra cải thiện thực chất. |
| `bias_res_clip` | Nới rộng ngưỡng kẹp sai số dư (residual clipping) trong cập nhật độ lệch `bias` | Làm tăng dao động nhiệt độ trong giai đoạn khởi động buổi sáng | Cho phép các nhiễu đo lường đột biến tức thời làm lệch ước lượng độ lệch nền, gây hiện tượng điều khiển vọt lố. |
| `V30` (`os_min_obs=0`) | Khởi động tối ưu buổi sáng không có ngưỡng số quan sát tối thiểu | Suy giảm $+0.63\%$ so với `V27a` | Tốc độ gia nhiệt ước lượng từ quá ít mẫu ở đầu kỳ mô phỏng bị nhiễu nặng, khiến hệ thống bật sưởi quá sớm hoặc quá muộn. |

*Bảng A3: Tổng hợp các hướng thử nghiệm thất bại (kết quả âm) trên nhánh hồi quy tuyến tính và nguyên nhân loại bỏ.*

### D.4. Chi tiết Hiệu năng Theo Từng Kịch bản (`v6` $\rightarrow$ `V30`)

Bảng A4 trình bày chi tiết giá trị hàm tổn thất trung bình trên toàn bộ chuỗi mô phỏng $30$ ngày ($8640$ bước, bước thời gian $5$ phút) qua $10$ kịch bản thuộc $6$ tòa nhà huấn luyện (`b1` đến `b8`) và $3$ vùng khí hậu đại diện (cực lạnh Fairbanks, ôn hòa Atlanta/Denver, nóng khô Phoenix), làm cơ sở định lượng cho các phân tích tại Mục D.1 và D.2.

| Kịch bản (`Tòa nhà / Khí hậu`) | `v6` (Cơ sở) | `+H2` (`V23`) | `+V27a` (Hiện diện) | `+V30` (`os_min_obs=20`) | Thay đổi tổng (`V30` so với `v6`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `b1 / fairbanks_1` | $0.008515$ | $0.008256$ | $0.008161$ | $0.007977$ | $-6.32\%$ |
| `b2 / denver_8` | $0.006127$ | $0.006020$ | $0.005600$ | $0.005579$ | $-8.94\%$ |
| `b2 / fairbanks_2` | $0.008568$ | $0.008635$ | $0.008378$ | $0.008368$ | $-2.33\%$ |
| `b4 / fairbanks_4` | $0.011035$ | $0.010839$ | $0.010485$ | $0.010256$ | $-7.06\%$ |
| `b5 / denver_3` | $0.007072$ | $0.006853$ | $0.006435$ | $0.006401$ | $-9.49\%$ |
| `b5 / phoenix_2` | $0.013561$ | $0.012877$ | $0.012798$ | $0.012798$ | $-5.63\%$ |
| `b7 / fairbanks_7` | $0.009184$ | $0.009080$ | $0.008814$ | $0.008776$ | $-4.44\%$ |
| `b7 / phoenix_3` | $0.016060$ | $0.015800$ | $0.015826$ | $0.015826$ | $-1.46\%$ |
| `b8 / atlanta_1` | $0.008657$ | $0.008578$ | $0.008318$ | $0.008180$ | $-5.51\%$ |
| `b8 / fairbanks_8` | $0.008488$ | $0.008537$ | $0.008586$ | $0.008527$ | $+0.46\%$ |
| **Trung bình $10$ kịch bản** | **$0.009727$** | **$0.009548$** | **$0.009340$** | **$0.009269$** | **$-4.71\%$** |

*Bảng A4: Tổn thất trung bình ($-\overline{r}$, giá trị nhỏ hơn là tốt hơn) của các phiên bản nâng cấp tuần tự trên $10$ kịch bản mô phỏng $8640$ bước.*