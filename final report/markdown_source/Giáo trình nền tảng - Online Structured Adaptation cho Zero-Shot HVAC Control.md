---
created: 2026-12-11
subject:
  - "[[Class. Học máy + Machine learning|ML]]"
project:
  - "[[Kaggle Contest - Smart Buildings Competition]]"
status: active
tags:
  - textbook
  - method_guide
  - smart_buildings
---

# Giáo trình nền tảng - Online Structured Adaptation cho Zero-Shot HVAC Control

Lúc 7 giờ sáng, hai phòng cùng đo được 291 K. Một phòng có tường còn ấm, phòng kia đã mất nhiệt suốt đêm. Nếu cùng mở van sưởi, hai phòng có thể đạt nhiệt độ tiện nghi ở hai thời điểm khác nhau. Nếu bồn nước còn lạnh, mở van cũng chưa tạo được ngay công suất sưởi mà bộ điều khiển mong muốn. Đến khi có người, máy chỉ biết tổng số người của cả tòa nhà, lại biết muộn một bước. **Bộ điều khiển nên dùng phần thông tin nào để ước lượng nhiệt, phần nào để nhận biết người, và nên chi năng lượng từ lúc nào?** Chín phương trình của báo cáo trả lời từng phần của câu hỏi ấy.

## Chương 0. Bản đồ kiến thức và một vòng điều khiển

Mỗi episode ghép một tòa nhà văn phòng chưa thấy với một chuỗi thời tiết chưa thấy. Bộ điều khiển được khởi tạo lại, sau đó có 8.640 lần ra quyết định, cách nhau $\Delta t=300\,\mathrm{s}$, tương đương 30 ngày. *Zero-shot* ở đây vẫn cho phép học từ các quan sát đã xuất hiện trong episode. Ngân sách chung là 9 giờ CPU cho 30 episode ẩn. Điều này ưu tiên những phép tính có thể lặp ở từng phòng, mỗi năm phút, với số ứng viên điều khiển hữu hạn.

| Trụ cột | Câu hỏi phải trả lời | Đầu ra được dùng ở đâu? |
|---|---|---|
| Grey-box thermal modeling và physics inversion | Để phòng đạt nhiệt độ mục tiêu sau một bước, cần đưa vào bao nhiêu nhiệt và không khí? | Cân bằng nhiệt Eq. (2) chuyển yêu cầu nhiệt độ thành lệnh gió và tái nhiệt. |
| System identification và Kalman filtering | Nếu cùng lệnh đó nhưng hôm nay phòng ấm chậm hơn, do tham số phòng hay do tường đang lạnh? | Eq. (3) cập nhật động lực và trạng thái ẩn cho dự báo. |
| Online model averaging và conformal uncertainty | Mô hình nào dự báo tốt gần đây, và nên chừa bao nhiêu khoảng đệm mỗi phía? | Eq. (4) đến (7) cung cấp một bộ hệ số và hai biên cho dispatcher. |
| Fault/change-point detection và hypothesis testing | Một phòng vừa mất nguồn nhiệt người, hay tất cả phòng cùng lạnh đi? Sáng vắng bao lâu mới đáng coi là ngày nghỉ? | Shadow observer gán tín hiệu rời phòng. Eq. (8) xác nhận ngày trống ở cấp tòa nhà. |
| Model-based rollout scheduling | Nếu bắt đầu sưởi muộn thêm 15 phút thì tiết kiệm bao nhiêu, và ai có thể đến khi phòng còn lạnh? | Eq. (9) chọn thời gian dẫn và cách tăng công suất cho từng AHU. |

**Theo dấu một quyết định.** AHU (*air-handling unit*) cấp gió chung cho nhóm phòng $\mathcal G_k$. Bộ điều khiển đọc nhiệt độ phòng và ngoài trời, lịch, trạng thái thiết bị, số người toàn nhà cùng metadata về diện tích, dải tiện nghi và nhóm AHU. Từ cùng quan sát, nhánh nhận dạng cập nhật động lực và biên, nhánh cảm nhận độc lập xác định phòng có thể nới mục tiêu. Trước giờ mở cửa, nhánh lập lịch dùng động lực đã học để chọn kế hoạch làm ấm. Dispatcher lấy mục tiêu đang áp dụng, kế hoạch và trạng thái nhiệt đã bù trễ để chọn lệnh. Thiết bị thay đổi dòng nhiệt, cảm biến ghi hệ quả, vòng kế tiếp mới có dữ liệu để chấm dự báo cũ. Ba nhánh chia sẻ quan sát nhưng chỉ nhánh điều khiển ghi vào tham số dùng để dự báo khi điều phối.

**Các ký hiệu đi xuyên suốt.** $V$ là số zone, $K$ là số AHU, $z$ chỉ zone, $k$ chỉ AHU, $t$ là chỉ số bước. Nhiệt độ tuyệt đối dùng kelvin, chênh lệch $1\,\mathrm K$ có cùng độ lớn với $1\,^\circ\mathrm C$. Công suất đo bằng watt (W), năng lượng trong một bước bằng công suất trung bình nhân $300\,\mathrm s$. Ký hiệu $\hat{\phantom T}$ chỉ đại lượng ước lượng hoặc dự báo. Số trong ngoặc Eq. (1) đến (9) khớp với [[03_problem_formulation]] và [[04_method]]. Các phép biến đổi không đánh số dưới đây dùng để suy ra hoặc giải thích những phương trình đó.

## Chương 1. Từ mục tiêu tiện nghi đến nghịch đảo vật lý

### 1.1 Bắt đầu từ người chịu nóng hoặc lạnh, Eq. (1)

Tòa nhà có thể tiết kiệm bằng cách để một phòng trống nguội đi. Làm vậy với một phòng họp đông người lại có giá đắt. Vì thế phải xác định ba thứ theo đúng thứ tự: nhiệt độ lệch dải bao xa, một người chịu phạt bao nhiêu vì độ lệch ấy, rồi mới cộng gộp theo số người thực sự hiện diện.

1. Nếu $T_{z,t}$ nằm trong $[T^{\text{lo}},T^{\text{hi}}]$, độ lệch bằng không. Ở ngoài dải, khoảng cách đến đầu mút gần nhất là $\delta_{z,t}=\max(0,T^{\text{lo}}-T_{z,t},T_{z,t}-T^{\text{hi}})$, đơn vị K.
2. Chọn thang $5\,\mathrm K$ để điểm phạt bằng 1 tại điểm nối. Nhánh đầu tăng tuyến tính. Nhánh sau lấy phần vượt thêm, chia cho 5 K, bình phương rồi cộng 1 để hai nhánh gặp nhau. Đây là quy tắc chấm điểm của benchmark, không phải định luật truyền nhiệt.
3. Nhân điểm của mỗi phòng với số người thật $n_{z,t}$ rồi chia tổng số người. Khi tòa nhà trống, định nghĩa điểm tiện nghi bằng 0.

$$
s(\delta) = \begin{cases} \delta / 5, & \delta \le 5\text{ K}, \\ 1 + \left(\frac{\delta - 5}{5}\right)^2, & \delta > 5\text{ K}, \end{cases}
\qquad
p_t = \begin{cases} \dfrac{\sum_{z=1}^V n_{z,t}\, s(\delta_{z,t})}{\sum_{z=1}^V n_{z,t}}, & \sum_{z=1}^V n_{z,t} > 0, \\ 0, & \sum_{z=1}^V n_{z,t} = 0 \end{cases}. \tag{1}
$$

$s$, $p_t$ không có đơn vị. Ví dụ, một người trong phòng lạnh hơn biên dưới 2 K chịu mức $0.4$. Nếu chín người khác đều ở trong dải thì $p_t=0.04$. Đổi phòng lạnh thành phòng nóng hơn biên trên đúng 2 K vẫn cho cùng kết quả. **Tính bất đối xứng trong quyết định** xuất hiện vì người đến làm phòng ấm lên, người đi làm phòng nguội đi, và thiết bị sưởi, làm lạnh có giới hạn khác nhau. Bản thân $s$ chỉ nhìn độ lớn của độ lệch. Bình phương toàn bộ độ lệch, hoặc lấy trung bình đều trên các zone, đều làm đổi bài toán.

Điểm từng bước là $r_t=-(0.6p_t+0.2e_t+0.2c_t)$, với năng lượng và carbon đã chuẩn hóa theo AHU. Loss của episode $i$ là $\mathcal L_i(\pi)=-\frac1T\sum_{t=1}^{T}r_t$, càng nhỏ càng tốt. Simulator biết $n_{z,t}$ để chấm điểm. Policy chỉ thấy $N_t=\sum_z n_{z,t-1}$. Do đó một phép tính tối ưu dùng ngay phân bố người thật theo phòng sẽ dùng thông tin ngoài tập quan sát.

### 1.2 Một phòng như một nút tích nhiệt, Eq. (2)

Không khí có nhiệt dung hữu hiệu $C$ (J/K). Để tăng 1 K trong thời gian ngắn, phải đưa vào $C$ joule **ròng**. Nếu qua van có nhiều nhiệt nhưng gió cấp lạnh lấy nhiệt đi gần hết, phòng vẫn ấm chậm. Định luật thứ nhất cho nút không khí là $C\,dT/dt=\sum Q$, với vế phải là tổng **công suất** nhiệt có dấu. Trong một bước, giữ cố định nhiệt độ cấp $T_{\text{sa}}$, độ dẫn do gió $G$, công suất tái nhiệt $Q$, độ dẫn cấu trúc $U$ và tải thụ động. Lược chỉ số phòng để nhìn rõ cân bằng:

$$
C\,\frac{dT}{dt}
=G(T_{\text{sa}}-T)+Q+q+U(\bar T_m-T)
=F-(G+U)T,\qquad F=G T_{\text{sa}}+Q+\psi,\quad \psi=q+U\bar T_m.
$$

$G$ xấp xỉ lưu lượng khối lượng khí nhân nhiệt dung riêng, đơn vị W/K. $U$ cũng có đơn vị W/K. $Q$, tải nhiễu $q$, và $\psi$ tính bằng W. Tích $U\bar T_m$ phải đọc cùng $-UT$ mới thấy dòng nhiệt từ bề mặt vào phòng. $\bar T_m$ là trung bình trượt hàm mũ của các lần đo khí trước, được đưa vào như kích thích đã biết. Chỉ $T$ là trạng thái trong phương trình tiến hóa này. Baseline đặt $U_z$ tỉ lệ với diện tích sàn $A_z$, khởi tạo $g_{0,z}=\Delta t/(C_{\text{air}}A_z)$ với $C_{\text{air}}$ tính bằng $\mathrm{J/(K\,m^2)}$, rồi cập nhật $g_z$ và $q_{z,t}$ từ sai số một bước. $g=\Delta t/C$ có đơn vị K/W cho bước đang xét.

**Chọn cách rời rạc hóa.** Với Euler hiện, $T^+=T+g[F-(G+U)T]$. Khi $G+U>0$, đặt $a=g(G+U)$ và $T_\infty=F/(G+U)$. Sai lệch so với cân bằng nhân với $1-a$ sau một bước. Nếu $a>1$ nó đổi dấu, và nếu $a>2$ nó tăng biên độ. Lưu lượng lớn có thể làm một bước 5 phút quá dài đối với phép tính này. Với Euler bán ẩn, đánh giá riêng phần thất thoát phụ thuộc $T$ tại nhiệt độ cuối bước: $T^+-T=g[F-(G+U)T^+]$. Gom $T^+$ sang trái, hệ số nhân sai lệch trở thành $1/(1+a)$, nằm trong $(0,1]$ với tham số vật lý không âm. Ta thu được:

$$
\hat{T}_{z,t+1} = \frac{T_{z,t} + g_z \left( G_{z,t} T_{\text{sa},k,t} + Q_{z,t} + \psi_{z,t} \right)}{1 + g_z \left( G_{z,t} + U_z \right)}. \tag{2}
$$

Tính ổn định này nói về tích phân số khi đầu vào được giữ cố định. Nó vẫn cho phép dự báo sai nếu lưu lượng thật, tải nội sinh hoặc nhiệt độ cấp khác giá trị đã dùng. Một mô hình tường nhiều lớp có thể biểu diễn trữ nhiệt tốt hơn nhưng cần biết thêm cấu trúc và nhiều trạng thái ngay khi gặp tòa nhà mới.

### 1.3 Giải lệnh từ nhiệt độ đích và đặt lệnh đúng thời điểm

Gọi $T^\star$ là một biên mục tiêu cần chạm. Trong Eq. (2), thay $\hat T^+$ bằng $T^\star$, nhân chéo và nhóm theo hai cơ cấu chấp hành. Ta được một **đường thẳng** trong mặt phẳng $(G,Q)$:

$$
G(T_{\text{sa}}-T^\star)+Q
=\frac{T^\star-T}{g}+UT^\star-\psi=:D^\star.
$$

Vế phải là số watt ròng mà gió cấp và tái nhiệt phải cùng đáp ứng. Với $G$ đã chọn, $Q=D^\star-G(T_{\text{sa}}-T^\star)$. Với $Q$ đã chọn và $T_{\text{sa}}\ne T^\star$, $G=(D^\star-Q)/(T_{\text{sa}}-T^\star)$. Chẳng hạn khi $T_{\text{sa}}=T^\star$, tăng lưu lượng không tạo thêm công suất nhiệt tại chính nhiệt độ đích. Chia cho hiệu nhiệt độ ở trường hợp này sẽ làm phép nghịch đảo hỏng. Một phương trình cho hai biến cũng chưa chọn được lệnh duy nhất. Dải mở damper, khả năng reheat, giới hạn thiết bị và chi phí mới quyết định điểm khả thi rẻ nhất. Khi đích bất khả thi, dispatcher tính phạt phần vượt biên còn lại.

Quyết định cấp AHU liên kết nhiều phòng qua cùng nhiệt độ cấp, áp suất tĩnh và tỉ lệ hồi lưu. Dispatcher thử một lưới nhỏ của ba đại lượng này cùng chế độ tắt. Tại mỗi điểm, nó dùng cân bằng trên để tìm lệnh damper và reheat theo zone rồi so chi phí điện, gas và vi phạm biên. Một solver phi tuyến có thể tìm trên miền liên tục rộng hơn, một mô hình lồi có thể khai thác cấu trúc nếu các ràng buộc được xấp xỉ thích hợp. Đổi lại, lưới nhỏ và nghiệm đóng giới hạn được số lần tính, kể cả khi có chế độ bật/tắt. Tối ưu trên lưới chỉ bảo đảm tốt nhất trong các ứng viên đã xét theo mô hình và mục tiêu nội bộ.

Tại bước $t$, nhiệt kế mới phản ánh $a_{t-2}$. Lệnh $a_{t-1}$ đã phát nhưng hiệu ứng còn đang trên đường tới cảm biến. Trước hết dùng Eq. (2) với $T_{z,t}$ và $a_{t-1}$ để ước lượng nhiệt độ hiện hành, sau đó mới thử $a_t$ từ điểm xuất phát ấy. Bỏ lần tiến trước này có thể khiến van nhận hai lệnh sưởi mạnh liên tiếp cho cùng một sai hụt. Đầu ra cuối cùng là $K+1$ công tắc AHU và bơm, cùng $3K+2+2V$ setpoint chuẩn hóa trên $[-1,1]$ cho AHU, plant, damper và van reheat.

## Chương 2. Học động lực nhiệt và ước lượng trạng thái không đo được

### 2.1 Vì sao cùng nhiệt độ khí lại có hai tương lai, Eq. (3)

Sau một đêm lạnh, sưởi nhanh có thể làm khí ấm trong khi sàn còn lạnh. Tắt sưởi, sàn tiếp tục hút nhiệt. Trong phép tương tự mạch điện, nhiệt độ đóng vai trò điện áp, công suất nhiệt là dòng, nhiệt trở $R$ (K/W) cản dòng và nhiệt dung $C$ (J/K) tích năng lượng. Mạch 1R1C có một nút tích nhiệt và một đường trao đổi, nên chỉ nhớ được một thang thời gian. Trực giác 2R2C là tách nút khí nhẹ khỏi nút khối nhiệt nặng rồi cho hai nút trao đổi nhiệt. Eq. (2) và (3) là hai mô hình grey-box cụ thể của báo cáo. Khi đọc Eq. (3), phải tính cả đường trao đổi với ngoài trời và các tốc độ cố định của khối nhiệt. Nhãn 2R2C chỉ giúp hình dung hai trạng thái, không ấn định duy nhất sơ đồ điện trở của báo cáo.

1. Gọi $T_m$ là nhiệt độ đại diện của tường, sàn và các khối tích nhiệt. Đối với nút khí, bổ sung hai dòng $U_{\rm ext}(T_{\rm oat}-T_z)$ và $U_{\rm am}(T_m-T_z)$ vào dòng HVAC. Trong một bước, đặt $\kappa_{\rm ext}=g^{(2)}U_{\rm ext}$ và $\kappa_{\rm am}=g^{(2)}U_{\rm am}$. Cả hai là hệ số không thứ nguyên. Giữ nguồn ở đầu bước và dùng nhiệt độ khí cuối bước cho phần tổn thất như Chương 1.
2. Tải nền được đưa thẳng vào gia số nhiệt dưới dạng $q_{\text{base},z,t}=q_{0,z}+q_{\text{sch},z}h_t+b_{z,t}$, đơn vị K mỗi bước. $h_t$ bằng 1 trong giờ theo lịch và bằng 0 ngoài giờ. $q_0$ là nền thường trực, $q_{\text{sch}}$ là phần tăng theo lịch, $b$ là bias thích nghi nhanh bằng trung bình hàm mũ của sai số gần đây. Nhân $q_{\text{base}}$ với $g^{(2)}$ thêm lần nữa sẽ sai đơn vị.
3. Với nút khối nhiệt, viết $T_m^+-T_m=\alpha_m(T_z-T_m)+\alpha_{me}(T_{\rm oat}-T_m)$. Hai tốc độ theo bước được cố định. Khi chúng không âm và có tổng không quá 1, $T_m^+$ là trung bình có trọng số của ba nhiệt độ. Gom các hạng ở cả hai nút cho kết quả:

$$
\begin{aligned}
\hat{T}^{(2)}_{z,t+1} &= \frac{T_{z,t} + g^{(2)}_z \left(G_{z,t} T_{\text{sa},k,t} + Q_{z,t}\right) + \kappa_{\text{ext},z} T_{\text{oat},t} + \kappa_{\text{am},z} T_{m,z,t} + q_{\text{base},z,t}}{1 + g^{(2)}_z G_{z,t} + \kappa_{\text{ext},z} + \kappa_{\text{am},z}}, \\
T_{m,z,t+1} &= (1 - \alpha_m - \alpha_{me})\, T_{m,z,t} + \alpha_m T_{z,t} + \alpha_{me} T_{\text{oat},t}.
\end{aligned} \tag{3}
$$

Nút $T_m$ là một trạng thái do mô hình đặt ra để xấp xỉ trường nhiệt của tường. Cảm biến chỉ đo khí. Khác với trung bình trượt $\bar T_m$ ở Eq. (2), nhiệt độ khối ở Eq. (3) có động lực riêng, chịu ảnh hưởng của ngoài trời và có thể được sửa khi số đo khí mang thông tin mới.

### 2.2 Kalman ước lượng nhiệt độ nào?

Giả sử vừa nhận nhiệt độ khí thấp hơn dự báo. Nếu cảm biến rất nhiễu, sửa mạnh cả tường là liều lĩnh. Nếu cảm biến tốt và sai số khí thường đi cùng sai số tường, bỏ qua chênh lệch cũng lãng phí thông tin. Kalman filter cân hai nguồn bất định bằng covariance. Chỉ có hai trạng thái nên có thể chạy một bộ lọc nhỏ cho từng zone thay vì ước lượng cả trường nhiệt.

Giữ các hệ số và đầu vào đã biết ở một bước. Đặt $D=1+g^{(2)}G+\kappa_{\rm ext}+\kappa_{\rm am}$, $x=(T_z,T_m)^\top$. Eq. (3) có dạng affine $x^+=Fx+d$. Đọc hệ số đứng trước hai nhiệt độ sẽ được

$$
F=\begin{pmatrix}1/D & \kappa_{\rm am}/D\\ \alpha_m & 1-\alpha_m-\alpha_{me}\end{pmatrix},
\qquad
d=\begin{pmatrix}
[g^{(2)}(GT_{\rm sa}+Q)+\kappa_{\rm ext}T_{\rm oat}+q_{\rm base}]/D\\
\alpha_{me}T_{\rm oat}
\end{pmatrix}.
$$

Với ma trận đo $H_x=(1,0)$, dự báo trước số đo là $x^-=F x^{\rm old}+d$ và $P^-=F P^{\rm old}F^\top+Q_x$. $Q_x$ là covariance của nhiễu quá trình (K²), khác với công suất reheat $Q$. Với số đo $y$ đã căn đúng bước và phương sai cảm biến $R_x$ (K²), phép sửa chuẩn là

$$
\nu=y-H_x x^-,\qquad
K_x=P^-H_x^\top(H_xP^-H_x^\top+R_x)^{-1},\qquad
x^{\rm new}=x^-+K_x\nu .
$$

Đặc biệt, thành phần thứ hai của gain là $P^-_{mz}/(P^-_{zz}+R_x)$. Chính hiệp phương sai giữa sai số tường và khí đưa phép đo khí vào ước lượng tường. Nếu $\kappa_{\rm am}$ rất nhỏ, dấu vết của tường trong khí rất yếu. Chạy một bộ lọc cũng không tạo ra thông tin mà cảm biến và động lực chưa cung cấp. Dự báo dùng để chấm sai số phải được ghi **trước** phép sửa bằng $y$.

### 2.3 RLS học tham số nào, và lúc nào nên dừng học?

Kalman ở trên ước lượng hai nhiệt độ thay đổi. Bài toán nhận dạng hỏi một câu khác: mỗi watt sưởi làm khí tăng bao nhiêu, và ngoài trời hay tường kéo nhiệt độ đi bao nhiêu? Để nhìn thấy năm hệ số, nhân dòng đầu Eq. (3) với mẫu số rồi chuyển các hạng chứa nhiệt độ cuối bước sang phải. Ký hiệu $Y$ là nhiệt độ khí cuối bước trong đẳng thức cân bằng. Khi thay bằng số đo để học, cần căn số đo với đầu vào đã thực sự tác động. Đẳng thức lý tưởng, trước khi chuẩn hóa các cột hồi quy, là

$$
Y-T_z-b =
g^{(2)}[G(T_{\rm sa}-Y)+Q]
+\kappa_{\rm ext}(T_{\rm oat}-Y)
+\kappa_{\rm am}(T_m-Y)+q_0+q_{\rm sch}h .
$$

Năm cột vật lý lần lượt là công suất HVAC (W), độ chênh ngoài trời và khối nhiệt so với khí (K), hằng số 1 và lịch $h$ (không thứ nguyên). Khi lấy $Y$ có nhiễu làm biến thay thế, nhiễu có thể đi vào cả hai vế. Đây là lý do để thận trọng khi diễn giải tham số hồi quy như số đo chính xác của vật liệu.

Batch least squares phải giữ hoặc đọc lại lịch sử. RLS cập nhật nghiệm từ một sai số mới và ma trận thông tin đã tích lũy. Viết $y_\theta$ cho vế trái, $\phi$ cho vector cột đã quy đổi thang, $\theta$ cho năm hệ số tương ứng. Bình phương sai số mới có dạng $(y_\theta-\phi^\top\theta)^2$; do đó phần thông tin thêm vào tỉ lệ với $\phi\phi^\top$. Trong RLS chuẩn, với $P_\theta^-$ là covariance tham số trước cập nhật và $R_\theta>0$ là mức nhiễu hồi quy, bước sửa có dạng

$$
k_\theta=\frac{P_\theta^-\phi}{R_\theta+\phi^\top P_\theta^-\phi},
\qquad
\theta^+=\theta^-+k_\theta(y_\theta-\phi^\top\theta^-).
$$

Điều kiện *persistent excitation* yêu cầu dữ liệu trong các cửa sổ đủ dài phải phân biệt được mọi hướng tham số cần học. Một cách viết với các cột đã chuẩn hóa là $\sum_{i=t}^{t+L-1}\phi_i\phi_i^\top\succeq cI$ với $c>0$ cho mọi cửa sổ xét. Nếu thiết bị tắt cả đêm, cột HVAC bằng 0. Cột hằng vẫn bằng 1 nên chuẩn của cả vector có thể lớn, trong khi dữ liệu không cho biết gì về $g^{(2)}$. Nếu vẫn áp prior shrinkage mỗi lần cập nhật, $g^{(2)}$ trôi dần về giá trị khởi tạo. Ngược lại, ban ngày $h=1$ kéo dài khiến cột lịch trùng cột hằng. [Bài giảng System Identification của MIT về thiết kế đầu vào và persistent excitation](https://ocw.mit.edu/courses/6-435-system-identification-spring-2005/pages/lecture-notes/)

**Per-channel gating.** Xét độ kích thích từng cột. Với kênh dưới ngưỡng, khóa cả bước chỉnh hệ số lẫn lực kéo về prior. Chỉ mở kênh lịch trong cửa sổ ngắn sau khi lịch chuyển trạng thái. Variance inflation chỉ áp dụng lên kênh hoạt động để kênh ngủ giữ nguyên độ bất định. Nhờ vậy thông tin hôm qua về gain sưởi còn nguyên khi hệ thống khởi động sáng nay. Gate là quyết định có học ở bước này hay không. Nhiều cột cùng lớn mà phụ thuộc tuyến tính vẫn có thể thiếu persistent excitation.

**Joseph form.** Với covariance trước cập nhật $P^-$, toán tử quan sát $H$, gain $K_g$ và covariance nhiễu $R$, dạng cập nhật đối xứng là

$$
P^+=(I-K_gH)P^-(I-K_gH)^\top+K_g R K_g^\top.
$$

Mỗi số hạng có dạng bán xác định dương khi $P^-,R$ bán xác định dương. Công thức tránh phép trừ trực tiếp hai ma trận gần bằng nhau. Trong bộ lọc trạng thái, dùng $H_x$; trong hồi quy tham số, hàng quan sát tương ứng là $\phi^\top$. Hai covariance mang ý nghĩa khác nhau. Joseph form xử lý tính nhất quán số của covariance; giữ yên một kênh còn cần mask update, shrinkage và inflation đúng như trên. Các công thức Kalman và RLS ở mục này diễn giải cơ chế nền, còn Eq. (3) là động lực đánh số của báo cáo.

## Chương 3. Chọn độ phức tạp theo dữ liệu và chừa biên an toàn

### 3.1 Mô hình nào đáng tin lúc này, Eq. (4)

Phòng nhỏ thay đổi nhiệt độ mạnh theo từng watt. Khi HVAC hoạt động, phản ứng nhanh có thể làm lộ sai lệch do bỏ qua trao đổi với tường. Khi HVAC nghỉ, cùng phòng đó lại cung cấp ít thông tin để học năm tham số, khiến phương sai ước lượng lớn. Phòng lớn tích nhiều nhiệt ở kết cấu và phản ứng chậm. Diện tích gợi ý thang thời gian nhưng không cho biết chế độ hiện tại có đủ dữ liệu hay chưa. Luôn chọn mô hình nhiều trạng thái dễ tăng variance, còn luôn chọn mô hình đơn giản có thể giữ bias có hệ thống. Phương pháp để hai mô hình cùng dự báo rồi điều chỉnh trọng số theo lỗi gần đây của từng phòng.

1. Lưu từng dự báo trước khi nhận số đo dùng để chấm nó. Khi số đo đến, lấy $\epsilon^{(j)}_{z,t}=T_{z,t}-\hat T^{(j)}_{z,t}$. Sai số dương nghĩa là phòng ấm hơn dự báo. Bình phương rồi lấy trung bình mũ để lỗi cũ giảm ảnh hưởng dần.
2. Dùng tỉ số $r=\max(\mathrm{MSE}_1,\varepsilon_0)/\max(\mathrm{MSE}_2,\varepsilon_0)$. MSE và sàn $\varepsilon_0$ cùng đơn vị K². Tỉ số không thứ nguyên giúp so các phòng có thang lỗi khác nhau khi các MSE ở trên sàn. Nếu hai mô hình ngang nhau thì $\log r=0$. Nếu mô hình 2 tốt hơn thì $\log r>0$.
3. Chọn odds mong muốn tỉ lệ với $r^\tau$. Đổi từ odds sang trọng số cho $r^\tau/(1+r^\tau)=\operatorname{sigmoid}(\tau\log r)$. Chặn trọng số rồi làm trơn lần nữa để một cú sốc ngắn không làm đổi mô hình đột ngột:

$$
\begin{aligned}
\text{MSE}_{j,z,t} &= (1 - \beta)\,\text{MSE}_{j,z,t-1} + \beta\,\big(\epsilon^{(j)}_{z,t}\big)^2, \\
w_{2,z,t} &= (1 - \gamma)\,w_{2,z,t-1} + \gamma\,\operatorname{clip}\!\left(\operatorname{sigmoid}\!\left(\tau \log \frac{\max(\text{MSE}_{1,z,t}, \varepsilon_0)}{\max(\text{MSE}_{2,z,t}, \varepsilon_0)}\right),\ w_{\min},\ w_{\max}\right).
\end{aligned} \tag{4}
$$

$\beta$ chỉnh tốc độ quên của MSE, $\gamma$ chỉnh tốc độ đổi trọng số, $\tau$ chỉnh độ gắt của lựa chọn. $w_{1,z,t}=1-w_{2,z,t}$. Khoảng $[w_{\min},w_{\max}]$ sau warmup giữ cơ hội hồi phục cho cả hai mô hình. Ví dụ MSE lần lượt là 4 và 1 K², $\tau=1$, chưa chặn và chưa làm trơn thì mục tiêu của $w_2$ là $4/5$. Trọng số thực ở bước ấy còn phụ thuộc lịch sử. Báo cáo gọi đây là online BMA, kết hợp tư tưởng đánh giá dự báo tuần tự [18] và model averaging [19]. Công thức odds theo MSE là một lựa chọn thiết kế; để diễn giải trọng số như posterior Bayes chính xác sẽ cần chỉ định prior và likelihood tương ứng.

### 3.2 Trộn ở đâu để dispatcher vẫn giải ngược được, Eq. (5)

Giả sử trộn $g$ và $U$ riêng rồi nhân lại. Tích $(w_1g_1+w_2g_2)(w_1U_1+w_2U_2)$ sinh ra cả $g_1U_2$ lẫn $g_2U_1$, hai ghép nối không có trong hai cân bằng ban đầu. Để giữ nguyên ý nghĩa vật lý, hãy viết cả hai dưới dạng $D_j\hat T_j^+=N_j$ với cùng $T,G,Q,T_{\rm sa}$. Ba hệ số cần trộn là hệ số của đầu vào HVAC, hệ số mất nhiệt thụ động trong mẫu, và kích thích thụ động trong tử. Ở mô hình 1 chúng bằng $g^{(1)},g^{(1)}U^{(1)},g^{(1)}\psi^{(1)}$. Ở mô hình 2 chúng bằng $g^{(2)},\kappa_{\rm ext}+\kappa_{\rm am},\kappa_{\rm ext}T_{\rm oat}+\kappa_{\rm am}T_m+q_{\rm base}$.

Lấy trung bình có trọng số từng hệ số. Hệ số thứ nhất chính là $g_{\rm eff}$. Chia hai hệ số sau cho $g_{\rm eff}>0$ để thu về cặp $U,\psi$ mà Eq. (2) đòi hỏi:

$$
\begin{aligned}
g_{\text{eff},z} &= w_1 g^{(1)}_z + w_2 g^{(2)}_z, \\
U_{\text{eff},z} &= \frac{w_1 g^{(1)}_z U^{(1)}_z + w_2 \left(\kappa_{\text{ext},z} + \kappa_{\text{am},z}\right)}{g_{\text{eff},z}}, \\
\psi_{\text{eff},z,t} &= \frac{w_1 g^{(1)}_z \psi^{(1)}_{z,t} + w_2 \left(\kappa_{\text{ext},z} T_{\text{oat},t} + \kappa_{\text{am},z} T_{m,z,t} + q_{\text{base},z,t}\right)}{g_{\text{eff},z}}.
\end{aligned} \tag{5}
$$

Đơn vị theo thứ tự vẫn là K/W, W/K, W. Có thể kiểm tra bằng hai trường hợp $w_2=0$ và $w_2=1$: thế vào Eq. (2) sẽ khôi phục lần lượt dự báo khí gốc của hai mô hình. Ở giữa, dự báo là $(\sum_j w_jD_j\hat T_j^+)/(\sum_j w_jD_j)$, tức nhiệt độ được trung bình với trọng số có thêm mẫu số $D_j$. Vì vậy phép nghịch đảo ở Chương 1 dùng lại được nguyên dạng. Trộn trực tiếp hai nhiệt độ dự báo trong lúc thay đổi lưu lượng thường làm mất cấu trúc này.

### 3.3 Mỗi phía cần đệm bao nhiêu, Eq. (6)

Một dự báo tốt trung bình vẫn có thể đánh giá quá cao nhiệt độ đúng lúc cần sưởi. Biên đối xứng cố định buộc phòng yên tĩnh phải chịu cùng chi phí dự phòng với phòng có nhiều biến động. Một bội số của độ lệch chuẩn dễ tính, nhưng phương sai gộp không cho biết phía nóng hay phía lạnh gây ra lỗi đuôi. Ta cần hai bộ đếm lỗi một phía, cập nhật đúng chế độ sẽ dùng chúng.

Nguồn dùng $\epsilon^{\text{eff}}_{z,t}=w_{1,z,t}\epsilon^{(1)}_{z,t}+w_{2,z,t}\epsilon^{(2)}_{z,t}$. Đây là đại lượng trộn phục vụ hiệu chuẩn. Do trọng số mẫu số ở Eq. (5), nó thường khác residual tính bằng nhiệt độ đo trừ nhiệt độ dự báo qua Eq. (5). Từng $\epsilon^{(j)}$ là lỗi dự báo trước cập nhật; trọng số mang chỉ số $t$ theo đúng công thức nguồn. Không được thay lỗi đó bằng sai số sau khi Kalman đã thấy chính số đo đang chấm.

Đặt $v^{\rm lo}=\max(0,-\epsilon^{\rm eff})$ và $v^{\rm hi}=\max(0,\epsilon^{\rm eff})$. Hai score đo bằng K. Với mỗi phía, muốn tần suất $v>\zeta$ tiến gần $\alpha_{\rm aci}=0.04$ trên các bước đủ điều kiện. Nếu ngưỡng đang quá nhỏ, chỉ báo vượt mức có trung bình lớn hơn 0.04, vì vậy cần tăng $\zeta$. Lấy bước phản hồi tỉ lệ với phần chênh rồi chiếu về miền cho phép cho ta:

$$
\begin{aligned}
\zeta^{\text{lo}}_{z,t} &= \operatorname{clip}\!\left(\zeta^{\text{lo}}_{z,t-1} + \eta_{\text{aci}}\big(\mathbb{I}[v^{\text{lo}}_{z,t} > \zeta^{\text{lo}}_{z,t-1}] - \alpha_{\text{aci}}\big),\ 0,\ B_{\max}\right), \\
\zeta^{\text{hi}}_{z,t} &= \operatorname{clip}\!\left(\zeta^{\text{hi}}_{z,t-1} + \eta_{\text{aci}}\big(\mathbb{I}[v^{\text{hi}}_{z,t} > \zeta^{\text{hi}}_{z,t-1}] - \alpha_{\text{aci}}\big),\ 0,\ B_{\max}\right).
\end{aligned} \tag{6}
$$

Mỗi lần vượt, ngưỡng tăng $0.96\eta_{\rm aci}$; mỗi lần không vượt, giảm $0.04\eta_{\rm aci}$ trước khi chạm chặn. $\eta_{\rm aci}$ có đơn vị K và quyết định mức bám theo regime mới. Hàng đợi đánh dấu thời điểm comfort có người, zone chưa được nới biên, rồi ghép nhãn đó với số đo đến trễ. Các đêm rỗi và ngày nghỉ không được phép dạy bộ đệm ban ngày.

ACI gốc đặt vấn đề kiểm soát tần suất lỗi qua thời gian khi phân phối thay đổi [21]. Eq. (6) hiện thực ý tưởng phản hồi trực tiếp trên ngưỡng một phía, có chọn bước và có clipping. Mức 0.04 là mục tiêu cho **từng phía trong các bước đủ điều kiện**. Khi ngưỡng chạm trần liên tục hoặc hệ đổi regime, không thể suy ngay ra bảo đảm 96% cho từng phòng ở từng bước, cũng không thể đồng nhất coverage của score với xác suất người thật được thoải mái. [Gibbs và Candès, Adaptive Conformal Inference Under Distribution Shift](https://papers.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html)

### 3.4 Sàn bất định và một người tương đương bao nhiêu kelvin, Eq. (7)

Hai mô hình có thể từng dự báo tốt nhưng hôm nay đưa ra hai nhiệt độ cách xa nhau. Định luật phương sai toàn phần tách $\operatorname{Var}(Y)$ thành $\mathbb E[\operatorname{Var}(Y\mid j)]+\operatorname{Var}(\mathbb E[Y\mid j])$. Với hai trung bình $m_1,m_2$, phần thứ hai rút gọn thành $w_1w_2(m_1-m_2)^2$. Vì hai dự báo được chấm bằng cùng một số đo, hiệu hai residual bằng hiệu hai dự báo đổi dấu. Bình phương triệt tiêu dấu. Báo cáo dùng MSE gần đây làm đại lượng đại diện cho phương sai nội mô hình. Nếu lỗi có bias, MSE chứa cả bình phương bias, nên $\sigma_{\rm BMA}$ là một thang bất định vận hành.

Còn một thay đổi tải có độ lớn biết trước. Trong simulator, thêm một người đưa thêm 70 W nhiệt, mất một người lấy đi 70 W. Lấy chênh hai lần tính Eq. (2), giữ các đầu vào khác cố định, ta có $\Delta T=g_{\rm eff}\Delta q/[1+g_{\rm eff}(G+U_{\rm eff})]$. Trước khi chọn lệnh mới, dùng lưu lượng của bước trước:
$$
\Delta T_{\text{occ},z,t}=\frac{70}{1/g_{\text{eff},z}+U_{\text{eff},z}+G_{z,t-1}}.
$$

Mẫu có đơn vị W/K. Cùng 70 W nhưng một phòng có tổng độ dẫn hữu hiệu 350 W/K sẽ lệch khoảng 0.2 K trong một bước, còn tổng 700 W/K chỉ lệch 0.1 K. Đây là đáp ứng một bước theo mô hình, không phải mức thay đổi nhiệt độ ở trạng thái cân bằng. Lấy giá trị lớn hơn giữa phân vị và thang bất định, cộng dự phòng người theo hướng, rồi chặn biên:

$$
\begin{aligned}
\sigma_{\text{BMA},z,t} &= \sqrt{w_{1,z,t}\,\text{MSE}_{1,z,t} + w_{2,z,t}\,\text{MSE}_{2,z,t} + w_{1,z,t} w_{2,z,t}\big(\epsilon^{(1)}_{z,t} - \epsilon^{(2)}_{z,t}\big)^2}, \\
B^{\text{lo}}_{z,t} &= \operatorname{clip}\!\left(\max(\zeta^{\text{lo}}_{z,t},\, \sigma_{\text{BMA},z,t}) + \rho_{\text{lo}}(t)\,\Delta T_{\text{occ},z,t},\ B_{\min},\ B_{\max}\right), \\
B^{\text{hi}}_{z,t} &= \operatorname{clip}\!\left(\max(\zeta^{\text{hi}}_{z,t},\, \sigma_{\text{BMA},z,t}) + \rho_{\text{hi}}(t)\,\Delta T_{\text{occ},z,t},\ B_{\min},\ B_{\max}\right).
\end{aligned} \tag{7}
$$

Trước giữa ngày làm việc, $\rho_{\rm hi}(t)$ được ưu tiên vì người đến tỏa nhiệt, sau giữa ngày ưu tiên $\rho_{\rm lo}(t)$ vì người đi làm mất nhiệt. Các $\rho$ không thứ nguyên. Dispatcher nhắm vào $[T^{\rm lo}+B^{\rm lo}_{z,t},T^{\rm hi}-B^{\rm hi}_{z,t}]$. Nới **độ đệm** làm hẹp **dải mục tiêu** và thường tốn năng lượng hơn. Về hình học, tổng hai đệm phải không vượt bề rộng dải để còn đích khả thi. Thay đổi tải thiết bị, nắng hoặc nhiều người đến cùng lúc có thể lớn hơn mức dự phòng một người.

## Chương 4. Phát hiện rời phòng và xác nhận ngày nghỉ

### 4.1 Tại sao mô hình dự báo tốt lại có thể bỏ sót người vừa đi?

Một người rời phòng tạo ra một bước giảm tải 70 W. Không khí và tường có quán tính, nên tác động lên nhiệt độ trải qua nhiều bước. Trong nhánh điều khiển, Kalman sửa $T_m$, bộ ước lượng sửa bias $b$ và năm hệ số theo thông tin mới. Đó là phản ứng mong muốn nếu mục tiêu là dự báo nhiệt độ lần tới. Đối với phát hiện thay đổi, chính các lần sửa này dần hấp thụ dấu vết của sự kiện vào trạng thái và tham số (*state absorption*). Nền residual cũng có thể biến động, làm tín hiệu rời phòng khó nổi bật (*residual masking*, xem [20]). Lỗi đầu tiên vẫn được tính trước cập nhật. Việc che khuất xảy ra qua những bước tiếp theo.

Dùng tổng số người để biết **có ai đi** thì rẻ và trực tiếp, nhưng tổng đó không cho biết **đi từ đâu**. Dùng residual của mô hình điều khiển thì có định vị theo phòng nhưng gặp masking. Lắp bộ đếm từng phòng sẽ giải quyết phần quan sát còn thiếu nhưng vượt tập cảm biến của bài toán. Phương pháp giữ bộ đếm tổng và dành một observer nhỏ riêng cho **hình dạng quá độ** của mỗi phòng.

### 4.2 Shadow observer, phép lọc thông cao và gán tín hiệu theo phòng

Shadow observer dùng bản sao một trạng thái của Eq. (2), cùng đầu vào vật lý và cùng số đo khí, nhưng có gain, tải nhiễu và $\bar T_m$ riêng. Kalman và BMA của nhánh điều khiển không ghi đè các biến này. Observer tính residual **trước**, rồi mới cập nhật ước lượng tải với tốc độ nhanh $\alpha_{\rm hp}=0.80$, trong khi gain và đại lượng đại diện khối nhiệt thích nghi chậm.

Vì sao cập nhật nền nhanh mà vẫn thấy cạnh thay đổi? Xét ví dụ vô hướng, tín hiệu tải quy đổi là $d_t$, nền trước quan sát là $m_{t-1}$. Tính $e_t=d_t-m_{t-1}$ rồi cập nhật $m_t=m_{t-1}+\alpha_{\rm hp}e_t$. Nếu tải nhảy một lần và giữ nguyên, phần dư ngay lúc nhảy giữ toàn bộ chênh lệch, sau đó $e_{t+1}=(1-\alpha_{\rm hp})e_t=0.20e_t$. Một biến thiên chậm bị nền bám theo, còn cạnh đột ngột để lại xung. Đây là minh họa tính thông cao của thứ tự cập nhật. Nhiệt độ đo thật còn qua quán tính phòng nên không nhất thiết giảm theo đúng dãy hình học này.

**Trình tự quy trách nhiệm.**

1. Tại bước $t$, dùng buffer một bước để ghép biến động đã lưu $N_{t-1}-N_{t-2}$ với shadow residual trễ hai bước theo quy ước cảm biến. Ghép ngay $N_t-N_{t-1}$ với residual hiện tại sẽ dịch cửa sổ tìm phòng.
2. Nếu tổng giảm, xét các phòng lạnh đi bất ngờ. Quy đổi residual theo độ lớn chữ ký 70 W của chính phòng đó. Một thay đổi 0.2 K có thể lớn ở phòng nặng nhiệt nhưng bình thường ở phòng nhẹ nhiệt.
3. So với median các zone cùng AHU để loại thành phần chung, dùng median toàn nhà khi nhóm quá nhỏ. Một thước đo nhiễu bền vững là $\operatorname{MAD}(x)=\operatorname{median}_z|x_z-\operatorname{median}_{z'}x_{z'}|$. Trên thang đã quy đổi, chỉ gán một credit khi ứng viên mạnh nhất theo hướng mất nhiệt vượt sàn nhiễu dựa trên MAD đã scale. Nguồn không nêu hệ số nhân MAD ở phần Method.
4. Tích lũy credit đến sức chứa ước lượng $\max(1,\lceil N_{\max}/V\rceil)$ mới nới biên phòng. $N_{\max}$ là tổng người cao nhất đã quan sát. Đây là proxy bình quân, có thể thấp đối với phòng họp lớn. Sự kiện đồng thời ở nhiều phòng hoặc thay đổi tải cục bộ cùng lúc người đi đều làm attribution khó hơn.

### 4.3 Sau bao nhiêu bước yên lặng có thể coi là ngày nghỉ, Eq. (8)?

Mốc chờ cố định có ý nghĩa khác nhau ở văn phòng 4 người và văn phòng 100 người. Hãy đặt giả thuyết gốc là hôm nay đi làm bình thường. Trong mô hình của báo cáo, mỗi người chưa tới có xác suất đến $1/36$ tại mỗi bước của cửa sổ sáng 3 giờ. Đây là **hazard theo bước** giả định không đổi. Nó khác cơ chế mỗi người chọn đúng một trong 36 thời điểm với phân bố đều, vốn sẽ cho xác suất chưa đến sau $L$ bước là $1-L/36$ trong cửa sổ.

- Một người chưa tới sau $L$ bước có xác suất $(35/36)^L$. Với $n$ người độc lập, số người đã tới sau $L$ bước có phân bố $\operatorname{Binomial}(n,1-(35/36)^L)$. Sự kiện quan sát được là đúng 0 lượt đến, xác suất bằng $(35/36)^{Ln}$.
- Thay $n$ bằng $\hat N_{\rm occ}=\max(0.7V,N_{\max})$. Lúc episode bắt đầu, $N_{\max}=0$, nên sàn theo quy mô tránh việc coi một tòa nhà chưa có lịch sử như không kỳ vọng ai đi làm. Khi $0.7V$ không nguyên, công thức lũy thừa dùng **số người hiệu dụng**. Chỉ với $n$ nguyên mới hiểu đúng nghĩa một biến đếm nhị thức.
- Muốn $(35/36)^{L\hat N_{\rm occ}}\le 10^{-3}$, lấy log hai vế. Vì $\ln(35/36)<0$, khi chia phải đổi chiều: $L\ge\ln(10^{-3})/[\hat N_{\rm occ}\ln(35/36)]$. Làm tròn lên một bước nguyên rồi áp giới hạn thời gian:

$$
L_{\text{hol}} = \operatorname{clip}\!\left(\left\lceil \frac{\ln(10^{-3})}{\hat{N}_{\text{occ}} \ln(35/36)} \right\rceil,\ 6,\ 36\right). \tag{8}
$$

Sáu bước bằng 30 phút, 36 bước bằng 3 giờ. Với $\hat N_{\rm occ}=20$, chân trời là 13 bước, tức 65 phút. Với 4 người, giá trị tính ra trước chặn là 62 bước, bị hạ xuống 36. Khi ấy xác suất chưa ai đến theo mô hình vẫn khoảng $(35/36)^{144}\approx0.017$, cao hơn $10^{-3}$. Ngưỡng là rủi ro danh nghĩa trước khi chặn, dưới giả định ngày làm việc. Nó cũng không phải xác suất hậu nghiệm hôm nay là ngày lễ. Để tính xác suất hậu nghiệm còn cần tần suất ngày lễ và mô hình quan sát cho ngày lễ. Người đi làm theo nhóm hoặc cùng bị kẹt xe làm giả định độc lập lạc quan quá mức.

### 4.4 Hình học của mức hạ mục tiêu 5 K

Xác nhận ngày vắng áp dụng cho cả tòa nhà. Còn khi chỉ một zone được release trong **ngày làm việc đang hoạt động**, bài báo giới hạn biên dưới đã nới ở $T^{\rm lo}-5.0\,\mathrm K$. Nếu gán nhầm người đi và nhiệt độ thực bám đúng biên này thì Eq. (1) cho $s(5)=1$. Tại $\delta=5$ hai nhánh gặp nhau liên tục; đạo hàm bên trái là $1/5$, bên phải bắt đầu từ 0 rồi tăng theo $2(\delta-5)/25$ khi $\delta$ tính bằng K. Vì vậy từ “cliff” mô tả hậu quả của **lệch sâu** vào miền bậc hai, không có bước nhảy điểm phạt ngay tại 5 K. Chẳng hạn $s(10)=2$ và $s(15)=5$. Giới hạn này đặt lên **mục tiêu**. Quán tính hoặc thiếu công suất vẫn có thể khiến nhiệt độ thật trượt xuống dưới mục tiêu và bị chấm theo nhánh bậc hai.

## Chương 5. Lập lịch làm ấm dưới quán tính bồn nước và rủi ro giờ đến

### 5.1 Hai quán tính nối tiếp và tập phương án đáng thử

Buổi sáng có hai khoảng chờ nối tiếp nhau. Bồn phải có nước đủ ấm để coil cấp nhiệt, rồi phòng và kết cấu mới nhận đủ nhiệt. Bật sớm trong khi chưa ai đến tiêu tốn điện quạt và gas. Bật quá muộn có thể làm nhiều người chịu lạnh. Một lịch bật cố định dễ triển khai nhưng không phân biệt bồn nóng với bồn lạnh. MPC (*model predictive control*) đầy đủ có thể tối ưu cả chuỗi lệnh ở mọi bước, với chi phí tìm kiếm cao trong bài toán nhiều zone và hành động lai. Phần Method giữ ý tưởng nhìn về tương lai của MPC, thu gọn biến quyết định thành **bật sớm bao lâu** và **tăng công suất theo cách nào** cho từng AHU.

Trong cửa sổ trước mở cửa, tính độ thiếu nhiệt của các zone. Sáng rất lạnh và thiếu nhiều thì kéo dài cửa sổ nhìn trước. AHU ít thiếu nhiệt hoặc gặp ngoài trời ôn hòa dùng ramp của baseline. Với AHU cần lập kế hoạch, $H$ là số bước còn lại đến mở cửa. Thử tối đa sáu độ dẫn trước $\ell\in\{0,\ldots,H\}$, tính theo bước 5 phút. Ghép mỗi $\ell$ với ba profile $\mu$: tăng tuyến tính, sưởi có trần áp suất tĩnh, hoặc dùng toàn công suất. Profile có trần tránh đỉnh điện quạt khi công suất tăng xấp xỉ theo $\mathrm{pressure}^{1.5}$. Nếu mô phỏng để phòng tự trôi cho thấy bất kỳ zone nào lạnh lúc mở cửa, chỉ xét $\ell\ge\min(3,H)$.

Khởi tạo nhiệt độ nước cấp $T_{w,t}$ từ cảm biến boiler. Khi nhàn, nước nguội dần về mức standby. Khi có nhu cầu qua coil, nước ấm dần trong khoảng 20 đến 30 phút, tương ứng 4 đến 6 bước. Trong từng quỹ đạo, xét nhiệt độ nước khi giới hạn công suất coil, giới hạn nhiệt độ gió cấp, hồi lưu và quan hệ quạt; sau đó tiến nhiệt độ phòng bằng động lực đêm hoặc ngày đã học. Nếu giả định coil cho đủ nhiệt tức thì ngay ở bước bật đầu tiên, kế hoạch sẽ đánh giá quá cao nhiệt nhận được trong những phút đầu và có thể chọn bật trễ. Method mô tả diễn biến của bồn ở mức này, không cung cấp phương trình bồn hoặc hằng số thời gian chính xác.

### 5.2 Xác suất có người và hàm mục tiêu, Eq. (9)

1. Theo cùng mô hình arrival ở Chương 4, xác suất đến bước $u$ vẫn chưa có ai là $(35/36)^{u\hat N_{\rm occ}}$. Lấy biến cố bù ta được $P_{\rm any}(u)=1-(35/36)^{u\hat N_{\rm occ}}$. Eq. (8) hỏi phải đợi bao lâu để sự im lặng trở nên hiếm. Eq. (9) dùng chính xác suất bù này để định giá một phòng còn lạnh tại một thời điểm cụ thể.
2. Rollout từ hiện tại qua $H$ bước trước mở cửa và $W=24$ bước sau mở cửa. Khi **bước vào** bước sau mở cửa $u$, dự báo hiện có là $\hat T_{z,H+u-1}$. Chỉ tính thiếu nhiệt phục vụ bài toán sưởi: $\delta_{z,u}=\max(T^{\rm lo}-\hat T_{z,H+u-1},0)$. Dùng nhiệt độ cuối bước $H+u$ ở đây sẽ cho hệ thống hưởng trước tác dụng sưởi của chính bước đang chấm.
3. Đổi $s$ không đơn vị thành kelvin hiệu dụng bằng $5\,s(\delta)$. Trong nhánh tuyến tính, giá trị số đúng bằng số K thiếu. Trong nhánh bậc hai, đây là thang chi phí mang đơn vị quy ước K. Cộng trên zone của AHU rồi nhân với $P_{\rm any}$ vì phòng lạnh chỉ phát sinh chi phí tiện nghi khi có thể đã có người. Xác suất có người ở **toàn nhà** là proxy. Eq. (9) không suy ra phân bố người theo từng zone mà Eq. (1) dùng khi chấm thật.
4. Để cộng hai vế, $C_0$ quy chi phí của một zone thiếu một kelvin hiệu dụng về W. Về quy mô, reward chuẩn hóa năng lượng theo $K$ AHU còn proxy tiện nghi chuẩn hóa theo $V$ zone. Viết hai tổng trên cùng thang công suất mỗi AHU thì phần tiện nghi có hệ số tỉ lệ $K/V$. Báo cáo dùng $C_{\rm comf}=C_0(10K/V)$. **$K$ trong $10K/V$ là số AHU**. Tỉ số $K/V$ không thứ nguyên. Hệ số 10 là hệ số chuẩn hóa trong thiết kế của báo cáo, không thể suy riêng giá trị 10 hay $C_0$ từ Eq. (1). Ví dụ $K=2,V=20$ cho $C_{\rm comf}=C_0$.

$$
J(\ell, \mu) = \sum_{t'=1}^{H+W} \hat{E}_{k,t'} + \sum_{u=1}^{W} P_{\text{any}}(u)\, C_{\text{comf}} \sum_{z \in \mathcal{G}_k} 5\,s(\delta_{z,u}). \tag{9}
$$

$\hat E_{k,t'}$ trong ký hiệu nguồn là **công suất** điện và gas đã gia trọng ở bước rollout $t'$. Số hạng tiện nghi sau quy đổi cũng có thang công suất. Tổng rời rạc so các phương án trên cùng bước thời gian; nếu muốn diễn đạt bằng năng lượng tương đương thì nhân toàn bộ mục tiêu với $\Delta t$, nghiệm cực tiểu giữ nguyên. Đây là surrogate dành cho lịch sưởi sáng. Reward thật còn phạt phía nóng, dùng số người từng zone và các đại lượng chuẩn hóa của simulator.

### 5.3 Tính các quỹ đạo và thực thi quyết định

Với mỗi cặp $(\ell,\mu)$, mô phỏng ứng viên qua cùng chân trời, cộng công suất ở **mọi** bước và chi phí tiện nghi chỉ trong $W$ bước sau mở cửa. Chọn $(\ell^\star,\mu^\star)\in\arg\min J(\ell,\mu)$ trên tập ứng viên khả thi. Vectorization gộp các ứng viên và zone vào cùng phép tính cho một bước; vẫn phải tiến theo trật tự thời gian vì nhiệt độ nước và phòng của bước sau phụ thuộc bước trước. Một phương án mạnh lúc đầu có thể tốn điện quạt nhưng thắng nếu tránh được thiếu nhiệt khi xác suất đã có người cao.

Mỗi AHU lưu giờ bắt đầu cùng profile. Lịch tính lại thông thường được so le để tối đa một AHU giải bài toán mỗi bước. Có thể làm mới sớm khi sát mở cửa mà AHU thiếu kế hoạch hoặc khi nhiệt độ ngoài trời thay đổi mạnh. Khi bắt đầu sưởi, dispatcher thực thi profile đã chọn, kể cả trần áp suất nếu có. Cache tiết kiệm CPU nhưng có thể giữ một kế hoạch cũ khi thời tiết đổi giữa hai lần tính. Lưới nhỏ cũng có thể bỏ qua một giờ bật tốt hơn nằm giữa hai ứng viên. Đây là hai cái giá cụ thể của việc giảm số rollout.

## Chương 6. Các công cụ tối ưu, Physics Hygiene và câu hỏi tự kiểm tra

### 6.1 Đại lượng nào đang được tối ưu hoặc ước lượng?

| Công cụ | Đại lượng cần tìm và dữ liệu sử dụng | Lợi ích trong vòng điều khiển và giới hạn |
|---|---|---|
| Nghịch đảo bán ẩn và grid search | Lệnh gió, reheat theo zone và chế độ AHU từ nhiệt độ đã bù trễ | Giải cân bằng theo zone bằng đại số. Lựa chọn cấp AHU phụ thuộc độ phủ của lưới và giới hạn thiết bị. |
| Thích nghi một trạng thái | Gain và tải nhiễu từ sai số dự báo một bước, nhiệt độ nền từ trung bình trượt | Ít trạng thái, cập nhật rẻ. Lịch sử khí đại diện chưa đầy đủ cho tường. |
| RLS có gating | Năm hệ số từ các cột nhiệt và lịch được kích thích | Tích lũy thông tin qua thời gian, giữ gain qua đêm. Các tham số vẫn khó tách khi đầu vào đồng biến. |
| Kalman $2\times2$ | Khí và khối nhiệt từ động lực, số đo khí và covariance | Sửa được biến ẩn bằng hiệp phương sai chéo. Ước lượng phụ thuộc liên kết vật lý và giả định nhiễu. |
| BMA trực tuyến | Trọng số theo MSE dự báo trước cập nhật, rồi hệ số nhiệt hiệu dụng | Chuyển dần giữa hai mô hình và dùng lại phép nghịch đảo. Cả hai có thể cùng sai. |
| ACI một phía và sàn bất định | Hai phân vị từ lỗi đủ điều kiện, cộng sàn từ MSE, bất đồng và dịch tải người | Phân biệt rủi ro nóng và lạnh. Có độ trễ thích nghi và giới hạn do clipping. |
| Shadow observer và thống kê bền vững | Cạnh mất nhiệt theo zone từ residual, count trễ, median và MAD | Lọc nhiễu chung và cho phép từ chối gán phòng. Tải cục bộ đột ngột có thể giống người rời phòng. |
| Kiểm định không có lượt đến | Chân trời xác nhận ngày trống từ số người kỳ vọng và hazard | Tự điều chỉnh theo quy mô. Ngưỡng rủi ro phụ thuộc giả định và giới hạn chờ. |
| Rollout hữu hạn theo AHU | Độ dẫn trước và profile có $J$ thấp nhất từ trạng thái bồn, phòng và rủi ro đến | So được chi phí bật sớm với thiếu nhiệt tương lai. Chất lượng phụ thuộc mô hình, tập ứng viên và độ mới kế hoạch. |

### 6.2 Physics Hygiene thay đổi điều gì?

Các cải tiến về mục tiêu, căn thời gian và điều kiện vận hành có thể làm giảm loss ngay cả khi giữ nguyên khả năng nhận dạng, phát hiện và lập lịch. Báo cáo đánh giá ba quy tắc dưới đây trong một hàng ablation riêng để phần thay đổi do chúng không bị quy cho ba module học và điều khiển.

- **Giá điện và gas trong dispatcher.** Cân lại trọng số tương đối theo tỉ lệ chi phí điện và gas sau khi gộp energy và carbon của simulator. Nếu đánh giá điện quạt quá rẻ, một nghiệm cân bằng nhiệt hoàn toàn đúng vẫn có thể dùng quạt quá nhiều. Hai trọng số reward 0.2 và 0.2 không tự động đồng nghĩa 1 W điện và 1 W gas có cùng chi phí.
- **Bước cuối trước giờ đóng cửa.** Xét khoảng thời gian mà $a_t$ thực sự tác động. Ở bước hoạt động cuối, lệnh này quyết định nhiệt độ khi đóng cửa, lúc việc chấm tiện nghi đã kết thúc theo lịch ở đây. Chuyển sang setback sớm một bước tránh tiêu năng lượng cho một trạng thái đích đã hết hiệu lực. Nếu mốc đo, mốc chấm và mốc đóng cửa không cùng quy ước, phải vẽ lại trục thời gian trước khi áp dụng quy tắc.
- **Xả nhiệt đêm có điều kiện.** Sau ngày có năng lượng chiller lớn hơn reheat, một AHU nhàn rỗi trước buổi sáng có thể lấy toàn bộ gió ngoài ở áp suất tĩnh tối thiểu và tắt chiller. Chỉ làm khi ngoài trời đủ mát so với trong nhà, mọi zone còn an toàn trên biên dưới và có ít nhất một zone đang ấm. Phải ghi đúng lưu lượng xả nhiệt cho bước nhận dạng sau đó. Nếu thiếu đầu vào này, mô hình có thể gán nhầm mức nguội do gió cho tường hoặc tải nhiễu.

### 6.3 Mười câu hỏi tự kiểm tra

Hãy thử trả lời bằng một phép biến đổi, một tình huống phản ví dụ hoặc một trục thời gian trước khi đọc gợi ý.

1. **Hai phòng cùng lệch dải 3 K, một nóng, một lạnh. Khi nào tổng đóng góp của chúng vào điểm tiện nghi khác nhau?** Gợi ý: điểm mỗi người bằng nhau; xem số người của hai phòng trong tử số Eq. (1).
2. **Làm sao nhận ra một phòng dao động vì tích phân số ngay cả khi nhiệt độ cấp không đổi?** Gợi ý: so $1-g(G+U)$ với $1/[1+g(G+U)]$. Sau đó tách riêng lỗi do dùng nhầm $a_{t-2}$ cho lệnh còn đang tác động.
3. **Nếu chỉ đo nhiệt độ khí, phần tử nào của bộ lọc cho phép sửa nhiệt độ tường?** Gợi ý: viết thành phần thứ hai của $K_x$; thử đặt $P^-_{mz}=0$ rồi quan sát phép sửa.
4. **Tại sao khóa cập nhật theo chuẩn của toàn bộ vector hồi quy vẫn làm gain sưởi trôi lúc nửa đêm?** Gợi ý: thử vector chỉ còn cột hằng, rồi xét riêng dữ liệu và lực kéo về prior đối với kênh HVAC.
5. **Cần trộn ba hệ số nào để không phá phép nghịch đảo, và khi nào trộn nhiệt độ trực tiếp cho cùng kết quả?** Gợi ý: tìm $g$, $gU$, $g\psi$ trong hai vế; xét hai mô hình có cùng mẫu số.
6. **Phòng thường bị lạnh bất ngờ. Khâu nào phân biệt được hướng lỗi và khâu nào vẫn có thể nâng cả hai biên?** Gợi ý: xét $v^{\rm lo}$, $v^{\rm hi}$ trong Eq. (6), rồi tìm $\sigma_{\rm BMA}$ trong Eq. (7).
7. **Tổng số người vừa giảm, nhưng tất cả residual trong cùng AHU cùng âm gần bằng nhau. Có đủ bằng chứng để nới biên của một phòng chưa?** Gợi ý: kiểm tra căn trễ, trừ median nhóm rồi so ứng viên dẫn đầu với sàn MAD.
8. **Vì sao chờ hết 36 bước ở tòa nhà nhỏ vẫn có thể vượt rủi ro ngày nghỉ giả $10^{-3}$?** Gợi ý: tính chân trời trước clipping. Xét thêm trường hợp cả nhóm thường đi làm cùng một chuyến xe.
9. **Hai AHU có cùng nhiệt độ phòng trước giờ mở cửa nhưng bồn nước trong hai tình huống khác nhau. Có lý do chọn hai lịch sưởi khác nhau không?** Gợi ý: theo dõi nhiệt đến coil trong 4 đến 6 bước đầu rồi nhân thiếu nhiệt lúc mở cửa với $P_{\rm any}(u)$.
10. **Loss giảm sau khi bật night flush và bộ nhận dạng hai trạng thái. Làm sao biết phần nào do nhận dạng?** Gợi ý: so trên cùng episode, bật riêng từng thay đổi và phối hợp chúng; giữ việc ghi đúng lưu lượng cho bộ nhận dạng ở mọi cấu hình có flush.

### Nguồn để đọc tiếp

Dùng [[03_problem_formulation]] để kiểm lại tập quan sát và cách chấm Eq. (1), [[04_method]] để tra các quyết định của bộ điều khiển và Eq. (2) đến (9), [[09_references]] để tìm thư mục theo số hiệu gốc. Trong thư mục ấy, [2, 3] mô tả challenge và simulator, [10] là baseline heat-balance, [8] trình bày MPC cho tòa nhà, [15, 16] là nền tảng mô hình nhiệt và system identification, [17] là bộ lọc Kalman, [18, 19] cung cấp nền tảng đánh giá tuần tự và model averaging, [20] là chẩn đoán hệ động lực, [21] là ACI dưới distribution shift.
