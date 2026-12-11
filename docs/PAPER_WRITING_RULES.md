# Quy Chuẩn Viết Bài Báo Chuẩn NeurIPS (Paper Writing Rules)

> **Bắt buộc tuân thủ:** Mọi thread và mọi agent khi soạn thảo, phản biện hoặc chỉnh sửa bất kỳ phần nào của báo cáo **NeurIPS 2026 Smart Buildings Challenge** đều phải đọc kỹ và tuân thủ 100% các quy tắc dưới đây. Mọi chỉnh đốn mới từ Lead chính về văn phong, cấu trúc và lập luận phải được cập nhật ngay vào tài liệu này.

---

## 1. Văn phong học thuật chuẩn NeurIPS - Cấm "AI-slop" bullet list
- **Viết bằng văn xuôi mạch lạc:** Trong toàn bộ các phần tự sự của thân bài (Introduction, Problem Motivation, Related Work, diễn giải Method, Discussion), **không dùng gạch đầu dòng (`- **C1, ...**`) hay danh sách đánh số kiểu AI** để liệt kê thách thức, khoảng trống hoặc đóng góp. Trình bày bằng đoạn văn xuôi liền mạch (`First, ... Second, ...`), câu sau nối chặt logic với câu trước.
- **Không nhồi mở ngoặc dẫn mục kiểu ghi chú:** Tránh chèn các cụm rời rạc kiểu `(overview in Figure 1)` hoặc `(Sections 4.2-4.3)` làm đứt nhịp đọc học thuật. Nếu cần nhắc hình hoặc mục tiếp theo, lồng tự nhiên vào cấu trúc câu (hoặc chuyển sang đúng mục Method).
- **Kỷ luật dấu câu:** Tuyệt đối **không dùng em-dash** (gạch ngang dài `U+2014`) trong văn bản tiếng Việt và tránh lạm dụng trong văn bản tiếng Anh; ưu tiên dấu phẩy, dấu hai chấm hoặc dấu chấm câu rõ ràng.

## 2. Tư duy "So what?" (Ừ thì sao?) đúng chỗ & Cấm lặp ý
- **Đặt *"So what?"* đúng mục:** Trong các phần lập luận và trình bày động lực (Introduction, Related Work, Method, Error Analysis), mỗi đặc tính kỹ thuật hay quan sát nêu ra phải trả lời ngay câu hỏi **"Ừ thì sao? Điều đó gây khó khăn gì cho việc học hoặc điều khiển?"**. Ngược lại, trong các mục thuần túy quy ước ký hiệu và định nghĩa bài toán như **Problem Formulation**, không kéo dài thành lời bình luận dàn trải.
- **Cấm lặp ý (No Repetition):** Những gì đã giải thích hoặc lập luận ở đoạn trước hoặc mục trước (ví dụ: lý do độ trễ cảm biến hay hàm phạt bất đối xứng gây khó ở Introduction) thì tuyệt đối không nhắc lại ở các phần sau để giữ bài báo súc tích, mật độ thông tin cao.

## 3. Phân biệt rõ Ràng buộc / Mục tiêu bài toán với Thách thức kỹ thuật
- **Trọng số mục tiêu tự nó không phải khó khăn:** Việc bài toán ưu tiên tiện nghi hơn chi phí năng lượng hay carbon (tỷ lệ trọng số 60/20/20 và phạt bậc hai ngoài 5 K) bản chất là **đặc tả mục tiêu của bài toán**, không phải một thách thức đứng riêng rẽ.
- **Định vị đúng vai trò:** Chỉ trình bày độ bất đối xứng của hàm mục tiêu như **yếu tố khuếch đại rủi ro** khi tương tác với bất định mô hình và quan sát một phần: chính vì chi phí vi phạm tiện nghi áp đảo năng lượng, mọi sai số dự báo nhiệt hoặc lỗi nhận nhầm phòng trống đều bị phóng đại thành tổn thất rất lớn.

## 4. Đi thẳng vào vấn đề, ngắn gọn, mọi khẳng định và con số phải có nguồn
- **Cắt rào đón dài dòng:** Không mở đầu sáo rỗng kiểu *"Despite decades of research..."*. Đi thẳng vào vấn đề và bối cảnh cụ thể ngay từ câu đầu tiên. Chỗ nào cần đào sâu (Method, Error Analysis) thì viết sâu; phần Introduction phải gọn, sắc và dày thông tin.
- **Mọi số liệu và nhận định thực trạng đều phải có trích dẫn hợp lệ:** Mọi tuyên bố về thực trạng ngành (ví dụ: HVAC chiếm ~31% năng lượng toàn cầu, chi phí xây dựng mô hình nhiệt cho từng tòa nhà) hoặc giới hạn bài toán phải gắn nguồn trích dẫn đã kiểm chứng trong danh mục tài liệu tham khảo. Tuyệt đối **không đưa các ngưỡng an toàn nội bộ chưa trích dẫn (như mốc `10 ms/step`) vào Introduction dưới dạng quy định chính thức**; luật chính thức chỉ giới hạn 9 giờ CPU cho toàn bộ tập kiểm tra, còn mọi ngân sách nội bộ theo bước chỉ được suy dẫn tường minh trong Section 2 hoặc Experimental Setup.

## 5. Đánh giá các hướng tiếp cận cũ phải chính xác về bản chất
- **Không gán sai hoặc gán thiếu điểm yếu để nâng phương pháp của mình:** Khi nhận xét các trường phái trước đó (nhằm chuẩn bị cho các câu hỏi phản biện trực tiếp), phải mô tả đúng bản chất:
  - **Rule-based / PI:** Nhanh, chạy trực tiếp không cần huấn luyện, nhưng bỏ qua quán tính nhiệt tòa nhà và không phát hiện được phòng trống ngoài lịch cố định.
  - **Offline RL / Residual RL và Offline Black-Box Optimization (CMA-ES):** **Cả hai nhóm này đều chịu rủi ro dịch chuyển phân phối (distribution shift / OOD)** khi chuyển sang tòa nhà và khí hậu chưa từng thấy. Ngoài ra, RL còn gặp nút thắt chi phí mẫu trên bộ mô phỏng chạy CPU; còn tối ưu hằng số ngoại tuyến như CMA-ES có xu hướng thu hẹp biên an toàn theo tập huấn luyện dẫn đến vỡ phạt tiện nghi trên công trình mới.
  - **Multi-step MPC:** Nếu có mô hình chuẩn sẽ tránh được quá khớp chính sách ngoại tuyến, nhưng trong bối cảnh zero-shot, sai số của mô hình tiên nghiệm sẽ cộng dồn qua nhiều bước dự báo (đặc biệt ở phòng lớn), đồng thời bài toán tối ưu lai nhiều bước gây áp lực lên trần độ trễ CPU.
  - **Online Grey-Box SysID + Closed-Form Physics Inversion:** Là nền tảng phù hợp nhất với bài toán, nhưng các bộ điều khiển hiện có thuộc nhóm này vẫn vướng hai mâu thuẫn cấu trúc (đánh đổi độ lệch - phương sai theo kích thước phòng kèm trôi tham số ban đêm, và xung đột giữa bộ ước lượng linh hoạt với phát hiện rời phòng).

## 6. Thứ tự chương chuẩn, mạch nối 1-đối-1 & Đúng ranh giới từng mục
- **Thứ tự chương đã khóa cho toàn bài:** `1. Introduction -> 2. Related Work -> 3. Problem Formulation and System Physics -> 4. Method -> 5. Experimental Setup -> 6. Results -> 7. Error Analysis, Limitations, and Conclusion -> Appendices A-C`.
- **Ranh giới rõ ràng giữa Introduction và Related Work:**
  - **Section 1 (Introduction)** chỉ tóm gọn toàn bộ các hướng tiếp cận cũ trong tối đa **2 câu khái quát cao** (không liệt kê từng nhánh dài dòng để tránh loãng và lặp), rồi đi thẳng vào **2 điểm nghẽn cấu trúc** của nhánh phù hợp nhất và **2 module đóng góp** giải quyết trực tiếp 1-đối-1 hai điểm nghẽn đó.
  - **Section 2 (Related Work)** mới đi sâu vào từng trường phái nghiên cứu kèm trích dẫn đầy đủ, phân tích chính xác ưu/nhược điểm (kể cả phân bố OOD của RL và CMA-ES), và nêu rõ nhóm kế thừa mô hình nền cụ thể nào (`[10]`), họ dùng gì và vướng 2 khuyết điểm gì mở đường sang Method. Vì đứng trước Problem Formulation, Related Work viết hoàn toàn bằng ngôn ngữ khái niệm tự nhiên, chưa dùng các ký hiệu toán học hay hằng số mô phỏng của Section 3.
- **Giữ đúng trật tự từng phần báo cáo:**
  - **Không đặt `"our analysis reveals..."` ở Introduction** khi phần phân tích đó chưa được trình bày ở đây (giữ phân tích chi tiết cho các mục sau).
  - **Method (Section 4)** trình bày theo cấu trúc **zoom-out -> zoom-in**: sơ đồ tổng quan kiến trúc gắn các module cải tiến lên nền cơ sở, rồi đi sâu vào từng module.

## 7. Quy chuẩn về Đóng góp, Chống thổi phồng & Placeholder kết quả
- **Bỏ hoàn toàn thuật ngữ "trụ cột" (`pillar`):** Thống nhất gọi là các **module cải tiến** (`modules`).
- **Bộ 12 tòa nhà mới (`OOD-12`), `Stress-6` và sàn nhiễu chuyển mạch $A_0$ KHÔNG phải là contribution:** Chúng thuần túy là bộ kiểm định và công cụ phân tích thực nghiệm, tuyệt đối không liệt kê vào danh sách đóng góp khoa học.
- **Định vị đúng 3 module lõi + 1 lớp Physics Hygiene tách riêng (đã khóa theo `ADR-009`):** Khi toàn bộ đã vượt cổng `OOD-12 (12/12) + Stress-6 + 3-Seed + Public LB 0.00920`, danh sách đóng góp chính gồm **3 module lõi**:
  1. **Module 1 (Thermal Identification & Conformal Uncertainty Margins):** Joseph selective-channel MAP-RLS + $2\times 2$ Kalman + Online BMA + biên bất đối xứng Online ACI kèm bước $70\text{ W}$ có hướng.
  2. **Module 2 (Decoupled High-Pass Occupancy Sensing & Cliff-Bounded Release):** Chẩn đoán hấp thụ trạng thái + bộ quan sát bóng thông cao tách rời ($\alpha_{\text{hp}} = 0.80$) + kiểm định ngày lễ Nhị thức chính xác + giới hạn nhả phòng tại ngưỡng $5.0\text{ K}$.
  3. **Module 3 (Arrival- & Tank-Inertia-Aware Morning Recovery Scheduling):** Bộ lập lịch phục hồi sáng vector hóa theo từng AHU dùng động lực học 2 trạng thái trộn, quán tính bồn nước nóng, phạt mảnh chính xác $s(\delta)$, xác suất có người đến, lập lịch so le và fallback chế độ làm mát.
  Các tinh chỉnh kỹ thuật miền thuộc lớp **Attributed Physics Hygiene** (`H1` trọng số điện, `H2` ngắt bước cuối giờ, `H3` xả lạnh đêm có kiểm soát) được tách riêng thành một lớp đánh giá độc lập với hàng ablation riêng, không nhận là đóng góp thuật toán cốt lõi.
- **Mở khóa `[PLACEHOLDER]` kết quả cho Sections 1-8:** Sau khi khóa số liệu Direction B v3, `[PLACEHOLDER]` ở Section 1 được thay bằng kết quả xác thực đồng bộ xuyên suốt Sections 1-8; riêng phần Abstract (`00_title_abstract.md`) luôn cập nhật sau cùng khi Sections 1-8 đã chốt xong.

## 8. Ranh giới Thân bài chuẩn NeurIPS vs Phụ lục (Appendices)
- **Thân bài chính:** Sạch tuyệt đối tên file (`.py`, `.ipynb`, `.csv`), tên biến code, tên hàm nội bộ, tên notebook (`NB3`, `NB4`, `V27a`...) và chi tiết cấu hình máy. Tuân thủ khung chuẩn NeurIPS (~9 trang thân bài).
- **Phụ lục (Appendices):** Đẩy toàn bộ phần thử sai và chi tiết kỹ thuật râu ria xuống đây:
  - **Appendix A:** Các khám phá về bản chất bài toán (cấu trúc chi phí, độ trễ cảm biến, giải phẫu bộ tối ưu hộp đen).
  - **Appendix B:** Toàn bộ quá trình chạy thử, thử sai và các giả thuyết bị bác bỏ (tham chiếu chéo từ Appendix A).
  - **Appendix C:** Chi tiết triển khai, bảng siêu tham số và kết quả chi tiết từng tòa nhà.

## 9. Quy trình bình duyệt Obsidian + HiNote & Duy trì Rule
- **Vị trí file review:** Toàn bộ các file nháp từng phần nằm phẳng trong `/mnt/lamviec/keepskyclear.Obsidian/1_Notes/` (không tạo thư mục lồng), gắn sẵn YAML property `subject: - "[[Class. Học máy + Machine learning|ML]]"` và `project: - "[[Kaggle Contest - Smart Buildings Competition]]"`.
- **Đọc và xử lý highlight:** Khi Lead báo đã nhận xét, đọc `/mnt/lamviec/keepskyclear.Obsidian/.hinote/metadata/file-mapping.json` và file JSON tương ứng trong `.hinote/highlights/`. Sau khi sửa, dùng highlight Obsidian `==...==` để đánh dấu phần đã chỉnh và giữ nguyên nhận xét HiNote. Chỉ dọn dấu review và nhận xét của vòng đó khi Lead xác nhận đã chốt.

## 10. Cấm "Khái niệm mồ côi" và "Con số mồ côi" (No Orphan Concepts / No Orphan Numbers - Siêu lưu ý)
- **Không thả khái niệm hay con số "từ trên trời rơi xuống":** Tuyệt đối không đưa bất kỳ khái niệm chuyên ngành hoặc con số cụ thể nào (`70 W`, `10 ms/step`, `5 K`, `low/high thermal inertia`, `Joseph form`, `MAP-RLS`, `conductance domain`...) vào giữa một đoạn văn khi xung quanh nó chưa có ngữ cảnh thiết lập hoặc giải thích tương xứng.
- **Bắt buộc giải thích tại chỗ & đặt đúng vị trí:**
  - Mọi thuật ngữ vật lý hoặc thống kê mới xuất hiện phải nối trực tiếp với ngữ cảnh ngay trước đó và được giải thích ngắn gọn bằng ngôn ngữ dễ hiểu cho độc giả học máy phổ thông ngay khi xuất hiện lần đầu.
  - Các hằng số đặc thù của bộ mô phỏng (`70 W` tải nhiệt người, mốc phạt bậc hai `5 K`, ngân sách `10 ms/step`) và các chi tiết toán/thuật toán cấp thấp (`Joseph form`, `MAP-RLS`, biến đổi trong miền độ dẫn) phải đặt đúng chỗ ở **Section 3 (Problem Formulation)**, **Section 4 (Method)** hoặc **Section 5 (Setup)**, không thả trần vào **Introduction** hay **Related Work**.

## 11. Ngôn ngữ đơn giản, dễ hiểu - Cấm "đao to búa lớn"
- **Ưu tiên tiếng Anh học thuật sáng rõ, gần gũi:** Chỉ dùng thuật ngữ chuyên ngành khi thật sự cần thiết để chính xác về mặt toán học/kỹ thuật. Tránh các cụm từ cầu kỳ gây nặng nề không cần thiết (ví dụ: `finite-horizon`, `variable entity structure`, `AHU-to-zone graph`, `non-smooth trajectory sensitivity`); khi có thể diễn đạt bằng ngôn ngữ bình thường mà vẫn chuẩn xác thì dùng ngôn ngữ bình thường.

## 12. Phân tách tuyệt đối biến của bài toán gốc với biến do mô hình tự định nghĩa
- **Không nhập nhằng định nghĩa trong Problem Formulation:** Phần **Problem Formulation** chỉ mô tả đúng trạng thái, biến quan sát, hành động và ràng buộc vốn có của bài toán/bộ mô phỏng (ví dụ: phân bố nhiệt trên lưới không gian 2 chiều của simulator).
- **Biến do nhóm tự đặt phải về Method:** Mọi khái niệm hoặc biến ẩn do mô hình của nhóm tự thiết kế để xấp xỉ bài toán (ví dụ: biến vô hướng $T_{m,z,t}$ đại diện cho nhiệt độ khối tường/sàn) phải đặt ở **Method** và nêu rõ đó là thành phần do mô hình của ta tự định nghĩa.

## 13. Đúng chức năng từng mục, súc tích & Cấm bảng tóm tắt kiểu AI
- **Problem Formulation chỉ làm đúng một việc:** Quy ước ký hiệu, phát biểu đầu vào, đầu ra, trạng thái ẩn thực sự của môi trường, ràng buộc vật lý cứng và hàm mục tiêu trong khoảng `0.5-0.6` trang; không biến nó thành mục tranh luận hay diễn giải lặp lại.
- **Cấm bảng tóm tắt kiểu AI (`Property | Value | Consequence`):** Không chèn các bảng liệt kê nội dung kiểu tóm tắt 3 cột mang dáng dấp AI sinh ra vào phần phát biểu bài toán. Bảng trong bài báo chỉ dành cho số liệu thực nghiệm so sánh, ma trận đối chiếu có mục đích rõ ràng hoặc bảng siêu tham số ở Phụ lục.

## 14. Quy ước ký hiệu thống nhất (khóa từ Section 3)
Mọi mục và thread viết báo cáo từ Section 3 trở đi phải dùng thống nhất bộ ký hiệu chống đụng độ sau:
- **Phòng (zone):** $z \in \{1, \dots, V\}$, diện tích sàn $A_z$, nhiệt độ không khí đo được $T_{z,t}$ (tính theo Kelvin; không dùng $T_{a,z,t}$ để tránh trùng chữ `a`).
- **Cụm xử lý không khí (AHU):** $k \in \{1, \dots, K\}$, tập các phòng do AHU $k$ phục vụ là $\mathcal{G}_k \subset \{1, \dots, V\}$ (không dùng $\mathcal{G}_a$).
- **Quan sát & thời gian:** $o_t$, nhiệt độ ngoài trời $T_{\text{oat},t}$, dải tiện nghi cố định $[T^{\text{lo}}, T^{\text{hi}}]$, độ dài $T = 8{,}640$ bước, chu kỳ $\Delta t = 300\text{ s}$.
- **Hiện diện:** số người thực ẩn trong từng phòng là $n_{z,t}$; tổng số người toàn tòa nhà quan sát được bị trễ 1 bước là $N_t = \sum_{z=1}^V n_{z,t-1}$.
- **Hành động:** $a_t = (a_t^{\text{disc}}, a_t^{\text{cont}})$ (chữ $a$ chỉ dùng cho hành động); nhiệt độ phòng $T_{z,t}$ đo ở bước $t$ phản ánh hành động $a_{t-2}$ (còn $a_{t-1}$ đang trong quá trình tác động).
- **Hàm mục tiêu & đánh giá:** độ lệch tiện nghi $\delta_{z,t}$, phạt mảnh $s(\delta)$, thành phần tiện nghi $p_t$, năng lượng $e_t$, phát thải carbon $c_t$, phần thưởng bước $r_t$, và tổn thất trung bình của kịch bản $i$ là $\mathcal{L}_i(\pi)$ với $i = 1, \dots, 30$ (không dùng $e$ làm chỉ số kịch bản để tránh trùng năng lượng $e_t$).
- **Bộ ký hiệu thống nhất cho Section 4 trở đi (chống đụng độ với Section 3):**
  - **Chỉ số mô hình & mô hình nền (`4.1`):** chỉ số mô hình $j \in \{1, 2\}$ (`1` = mô hình 1 trạng thái nền, `2` = bộ ước lượng 2 trạng thái); độ lợi nhiệt $g_z$ ($\text{K}/\text{W}$), khởi tạo $g_{0,z} = \Delta t / (C_{\text{air}} A_z)$; độ dẫn lưu lượng cấp $G_{z,t}$ ($\text{W}/\text{K}$), nhiệt độ gió cấp $T_{\text{sa},k,t}$, công suất reheat $Q_{z,t}$; độ dẫn kết cấu cố định $U_z$ ($\text{W}/\text{K}$); lực cưỡng bức thụ động $\psi_{z,t} = q_{z,t} + U_z \bar{T}_{m,z,t}$ với đường EMA ngoại sinh $\bar{T}_{m,z,t}$ (không dùng chữ code `tie`, `pull` trong thân bài).
  - **Bộ ước lượng 2 trạng thái & BMA (`4.2`):** chữ `m` chỉ dùng cho khối kết cấu ($T_{m,z,t}, \alpha_m, \alpha_{me}$); trạng thái lọc Kalman $(\hat{T}_{z,t|t}, T_{m,z,t})^\top$; hệ số ghép nối $\kappa_{\text{ext},z}, \kappa_{\text{am},z}$; hạng mục nền $q_{\text{base},z,t} = q_{0,z} + q_{\text{sch},z} h_t + b_{z,t}$ với cờ lịch biểu $h_t \in \{0, 1\}$ và độ lệch EWMA $b_{z,t}$; sai số dự báo 1 bước trước cập nhật $\epsilon^{(j)}_{z,t}$ (không dùng $e^{(j)}$), $\text{MSE}_{j,z,t}$, ngưỡng sàn $\varepsilon_0$, trọng số $w_{1,z,t}, w_{2,z,t}$, tham số trộn $(g_{\text{eff},z}, U_{\text{eff},z}, \psi_{\text{eff},z,t})$.
  - **Biên tiện nghi Online ACI (`4.2`):** sai số trộn $\epsilon^{\text{eff}}_{z,t}$; điểm bất tương thích $v^{\text{lo}}_{z,t}, v^{\text{hi}}_{z,t}$ (không dùng $s$); phân vị ACI $\zeta^{\text{lo}}_{z,t}, \zeta^{\text{hi}}_{z,t}$ (không dùng $q$) với mức rủi ro $\alpha_{\text{aci}}$ và bước học $\eta_{\text{aci}}$; độ lệch chuẩn dự báo tổng BMA $\sigma_{\text{BMA},z,t}$; bước nhiệt 1 người $70\text{ W}$ là $\Delta T_{\text{occ},z,t}$; trọng số hướng theo thời điểm $\rho_{\text{lo}}(t), \rho_{\text{hi}}(t)$; biên tiện nghi cuối $B^{\text{lo}}_{z,t}, B^{\text{hi}}_{z,t}$ (không dùng $m$).
  - **Cảm nhận hiện diện tách rời (`4.3`):** tốc độ cập nhật nhiễu thông cao trên bộ quan sát bóng $\alpha_{\text{hp}} = 0.80$; đỉnh số người quan sát $N_{\max}$; ước lượng quy mô người $\hat{N}_{\text{occ}} = \max(0.7\,V, N_{\max})$; số bước xác nhận ngày lễ $L_{\text{hol}}$ (không dùng $k$ hay $\mathcal{L}$).
  - **Lập lịch phục hồi buổi sáng (`4.4`):** chân trời tiền sưởi $H$, cửa sổ đón người sau mở cửa $W$, tập thời điểm sưởi trước ứng viên $\ell \in \{0, \dots, H\}$, nhiệt độ nước bồn trong rollout $T_{w,t}$, chỉ số bước sau giờ mở cửa $u \in \{1, \dots, W\}$ (không dùng $m$), xác suất có người $P_{\text{any}}(u)$, hệ số quy đổi tiện nghi $C_{\text{comf}} = C_0 (10 K / V)$.

## 15. Bắt buộc dùng Sub-agent phản biện độc lập trước khi gửi bản thảo cho Lead
- **Cổng kiểm duyệt nội bộ bắt buộc:** Trước khi gửi bất kỳ bản nháp mới hoặc bản chỉnh sửa lớn nào của một phần báo cáo cho Lead duyệt, bắt buộc gọi một sub-agent phản biện độc lập (ngữ cảnh sạch) rà soát đối chiếu với toàn bộ bộ quy chuẩn trong tài liệu này (soi khái niệm mồ côi, từ viết tắt chưa giải thích, câu quá dài/khó đọc, lặp ý và sai lệch kỹ thuật). Phải khắc phục sạch toàn bộ lỗi do agent phản biện chỉ ra rồi mới báo Lead.

## 16. Mạch đoạn Related Work & Kỷ luật câu ngắn dễ đọc
- **Trình tự tuyến tính cho mỗi hướng tiếp cận trong Related Work:** Luôn trình bày theo mạch **Cách hoạt động -> Điểm mạnh (ngắn gọn) -> Khuyết điểm / Gap ở cuối đoạn hoặc cuối ý**. Không đảo ngược đặt khuyết điểm trước khi giải thích cách phương pháp đó vận hành.
- **Kỷ luật câu ngắn dễ đọc:** Ưu tiên viết câu ngắn gọn, sáng rõ (dưới 30 từ mỗi câu), tách câu khi có nhiều ý độc lập và tránh nhồi nhiều mệnh đề lồng nhau gây khó đọc trên một lượt lướt.
