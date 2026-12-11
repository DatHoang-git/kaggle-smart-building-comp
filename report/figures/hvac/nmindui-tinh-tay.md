# Tính tay một bước điều khiển nmindui

Bài chính theo đúng ca **tiền sưởi lúc 05:35** trong mô phỏng. Các phép thế số dùng phòng 1. Đến lúc chọn giờ bật, cấu hình AHU và áp bơm, cần gộp kết quả của cả bốn phòng. Bài phụ **16:15** cho phép tính nhánh dò người rời phòng.

Dùng dấu chấm thập phân để tiện nhập máy tính. Giữ nhiều chữ số khi chuyển kết quả sang bước sau, nhất là độ lợi $g$. Các mốc đối chiếu lấy từ lần chạy bộ điều khiển với đầu vào và trạng thái dựng sẵn.

Quy ước $\operatorname{clip}(x,a,b)=\min(\max(x,a),b)$ và $[x]_+=\max(x,0)$. Nhiệt độ dùng K, công suất dùng W, áp suất gió dùng Pa và áp suất nước dùng bar.

## 1. N0 · Đọc dữ liệu và tính các hệ số khởi tạo

Một AHU cấp gió cho bốn phòng. Mỗi bước dài 300 giây. Dải tiện nghi gốc là $[T_{\rm lo},T_{\rm hi}]=[293.15,297.15]$ K. Giờ tiện nghi là 06:00–19:00. Lúc 05:35, cờ tiện nghi $u=0$, tổng số người quan sát được là 0, nhiệt độ ngoài trời $T_o=274.15$ K, nước cấp $T_w=330$ K và lưu lượng gió tối đa $F_{\max}=0.4$ m³/s ở mỗi phòng.

| Phòng | Số ô mặt bằng | Nhiệt vừa đo $y$ (K) | Nhiệt đã lưu $T_{\rm old}$ (K) | Khối nhiệt đã lưu $M$ (K) | Tải nền đã lưu $L$ (W) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 500 | 290.7107552870 | 291.0 | 291.0 | −320 |
| 2 | 750 | 292.1339817352 | 292.6 | 292.6 | −220 |
| 3 | 1000 | 293.7353194888 | 293.9 | 293.9 | 75 |
| 4 | 1250 | 292.8120811668 | 293.2 | 293.2 | −180 |

Trước bước tính, nhiễu đã làm trơn $\nu=0.03$ K mỗi phòng, hệ số thời gian dẫn $s_{\rm lead}=1$ và độ lợi $g=g_0$. Diện tích $A$ đến từ mặt bằng. Tính:

$$
A=\max(4,0.04\,n_{\rm cell}),\quad
g_0=\frac{300}{3620A},\quad U=8A,\quad D_0=8A.
$$

Phòng 1 có $A=20$ m², $g_0=0.004143646409$ K/W, liên kết nhiệt $U=160$ W/K và tải tăng theo lịch $D=160$ W. Giá trị $D$ đến từ hệ số tải theo diện tích, còn $U$ đến từ hệ số trao đổi nhiệt theo diện tích.

Lịch sử chứa bản ghi $H=(G,T_s,Q,u,M_H)$. $G$ là độ dẫn qua luồng gió, $T_s$ là nhiệt gió cấp dùng trong mô hình và $Q$ là reheat ước tính khi phát lệnh. Các vector xếp theo thứ tự phòng 1–4.

| Bản ghi | $G$ (W/K) | $T_s$ (K) | $Q$ (W) | $u$ | $M_H$ (K) |
| --- | --- | --- | --- | ---: | --- |
| $H_{-2}$, bản ghi khớp với số đo vừa nhận | [40, 55, 32, 48] | 287 mỗi phòng | [370, 210, 0, 95] | 0 | [291.0, 292.6, 293.9, 293.2] |
| $H_{-1}$, tác động gần nhất | [42, 53, 34, 47] | 287.5 mỗi phòng | [360, 225, 0, 105] | 0 | [291.0, 292.6, 293.9, 293.2] |

## 2. N1 · Dự báo số đo và cập nhật M2

Hàm cân bằng nhiệt dùng một bản ghi tác động $H$:

$$
L_{\rm mode}=L+uD,\qquad
F_2(T;H,g,L,D)=\frac{T+g(Q+GT_s+UM_H+L_{\rm mode})}{1+g(G+U)}.
$$

Làm trơn $M$ bằng số đo mới. Sau đó dự báo số đo bằng $T_{\rm old}$, tham số cũ và **$H_{-2}$**. Phép dự báo dùng $M_H$ của bản ghi, nên $M_{\rm obs}$ vừa cập nhật chưa đi vào phép dự báo này.

| Phép tính | Thế số ở phòng 1 | Kết quả |
| --- | --- | ---: |
| $M_{\rm obs}=M+0.022(y-M)$ | $291+0.022(290.7107552870-291)$ | 290.9936366163 K |
| $T_{\rm pred}=F_2(T_{\rm old};H_{-2},g,L,D)$ | $[291+0.004143646409(370+40\cdot287+160\cdot291-320)]/[1+0.004143646409(40+160)]$ | 290.7507552870 K |
| $e=\operatorname{clip}(y-T_{\rm pred},-3,3)$ | $290.7107552870-290.7507552870$ | −0.040000 K |
| $S=(1/g+G+U)^{-1}$ | $1/(1/0.004143646409+40+160)$ | 0.002265861 K/W |
| $\nu^{+}=0.95\nu+0.05\min(\lvert e\rvert,1)$ | $0.95\cdot0.03+0.05\cdot0.04$ | 0.0305 K |
| $L^{+}=L+0.50e/S$ | $-320+0.50(-0.04)/0.002265861$ | −328.826666667 W |

Dòng cuối áp khi chế độ của bản ghi giữ nguyên. Nếu vừa đổi chế độ, giữ $L$ và tính $D^{+}=\operatorname{clip}(D+0.50(2u-1)e/S,0,40A)$.

Cập nhật độ lợi với các giá trị **trước khi sửa tải**:

$$
\begin{aligned}
f&=Q+G(T_s-T_{\rm pred})+U(M_H-T_{\rm pred})+L_{\rm mode}\\
 &=370+40(287-290.750755287)+160(291-290.750755287)-320\\
 &=-60.151057402\ {\rm W},\\
\Delta g&=0.04e[1+g(G+U)]\frac{f}{f^2+400^2}\\
 &\approx 0.04(-0.04)[1+0.004143646409(40+160)]
 \frac{-60.151057402}{(-60.151057402)^2+400^2}
 =0.0000010756753,\\
g^{+}&=\operatorname{clip}(g+\Delta g,0.35g_0,3g_0)
 \approx 0.004144722084\ {\rm K/W}.
\end{aligned}
$$

| Phòng | $e$ (K) | $L^{+}$ (W) | $g^{+}$ (K/W) | $\nu^{+}$ (K) |
| --- | ---: | ---: | ---: | ---: |
| 1 | −0.040 | −328.826667 | 0.0041447221 | 0.0305 |
| 2 | +0.018 | −214.087000 | 0.0027612303 | 0.0294 |
| 3 | +0.010 | 79.173333 | 0.0020714742 | 0.0290 |
| 4 | −0.024 | −192.616000 | 0.0016592226 | 0.0297 |

Lưu $y$ làm số đo trước cho lần tính kế tiếp. Chuyển $(e,S)$ sang dò hiện diện. Chuyển tham số đã cập nhật sang bù trễ.

## 3. N2 · Xét lượt rời phòng

Ở 05:35, tổng số người hiện tại và hai số đếm đã đệm đều bằng 0. Vì $N_{\rm hiện\ tại}=N_{\rm trước}=0$, bộ điều khiển đặt lại bộ đếm lượt rời và cờ nhả phòng. Cả bốn cờ đều sai. Bài phụ 16:15 bên dưới thế số cho nhánh có lượt rời.

## 4. N1 · Bù trễ bằng tác động gần nhất

Dùng $F_2$ lần nữa, lần này lấy $y$, **$H_{-1}$** và tham số đã cập nhật:

$$
\begin{aligned}
T_{\rm replay}
&=F_2(y;H_{-1},g^{+},L^{+},D^{+})\\
&=\frac{290.7107552870+0.004144722084(360+42\cdot287.5+160\cdot291-328.826666667)}
        {1+0.004144722084(42+160)}
 \approx 290.5812650351,\\
\hat T&=\operatorname{clip}(T_{\rm replay},y-6,y+6)=290.5812650351\ {\rm K},\\
M_{\rm now}&=M_{\rm obs}+0.022(\hat T-M_{\rm obs})\\
&=290.9936366163+0.022(290.5812650351-290.9936366163)=290.9845644415\ {\rm K}.
\end{aligned}
$$

## 5. N3–N4 · Tính biên, giờ bật và dải nhiệt đích

Từ nhiễu đã cập nhật:

$$
m_z=\operatorname{clip}(0.06+2.5\nu_z^{+},0.06,0.50),\quad
\ell_{{\rm comfort},z}=T_{\rm lo}+m_z,\quad h_{{\rm comfort},z}=T_{\rm hi}-m_z.
$$

Phòng 1 cho $m=0.06+2.5(0.0305)=0.13625$ K và dải $[293.28625,297.01375]$ K. Ngoài giờ tiện nghi, dùng thời gian chờ $w$ và độ lệch nhiệt lớn nhất **trên cả tòa**:

$$
\begin{aligned}
w&=25/60=0.416666667\ {\rm giờ},\\
\delta&=\max_z(0,\ell_{{\rm comfort},z}-\hat T_z,\hat T_z-h_{{\rm comfort},z})
       =293.28625-290.5812650351=2.7049849649\ {\rm K},\\
{\rm lead}&=\operatorname{clip}((0.20+0.11\delta)s_{\rm lead},0.5,3)
       =\operatorname{clip}(0.4975483461,0.5,3)=0.5\ {\rm giờ},\\
n_{\rm ramp}&=\max(1,12w-3)=2.
\end{aligned}
$$

$w\le{\rm lead}$ nên AHU được phép chạy. Khi phòng quá lạnh, dời cận thấp theo $\ell=\hat T+(\ell_{\rm comfort}-\hat T)/n_{\rm ramp}$. Khi phòng quá nóng, dời cận cao theo $h=\hat T+(h_{\rm comfort}-\hat T)/n_{\rm ramp}$. Cận còn lại giữ nguyên. Phòng 1 quá lạnh, nên $\ell_1=290.5812650351+(293.28625-290.5812650351)/2=291.9337575176$ K và $h_1=297.01375$ K.

| Phòng | $\hat T$ (K) | $M_{\rm now}$ (K) | Cận thấp $\ell$ (K) | Cận cao $h$ (K) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 290.5812650351 | 290.9845644415 | 291.9337575176 | 297.01375 |
| 2 | 291.9464792392 | 292.5755956943 | 292.6149896196 | 297.01650 |
| 3 | 293.6395561680 | 293.8907269698 | 293.2825000000 | 297.01750 |
| 4 | 292.6385861761 | 293.1793024343 | 292.9614180881 | 297.01575 |

Nếu ngoài giờ và $w>{\rm lead}$ thì dùng dải nghỉ $[T_{\rm lo}-12,T_{\rm hi}+10]$ và cờ cho phép chạy bằng sai. Trong giờ tiện nghi, dùng dải đã cộng biên hoặc dải nhả phòng của bài phụ.

## 6. N5 · Tính gió và reheat cho từng ứng viên AHU

Từ đây ký hiệu $g$ là $g^{+}$. Tính **một lần theo từng phòng** nguồn nhiệt nền và nhu cầu nhiệt ở hai cận:

$$
B_z=L_z^{+}+uD_z^{+}+U_zM_{{\rm now},z},\quad
W_z(b)=\frac{b-\hat T_z}{g_z}+U_z b-B_z,\quad b\in\{\ell_z,h_z\}.
$$

Phòng 1 có $B_1=-328.826666667+0+160(290.9845644415)=46228.703644$. Do đó:

$$
\begin{aligned}
W_{1,\ell}&=(291.9337575176-290.5812650351)/0.004144722084\\
           &\quad+160(291.9337575176)-46228.703644=807.014367\ {\rm W},\\
W_{1,h}&=(297.01375-290.5812650351)/0.004144722084\\
       &\quad+160(297.01375)-46228.703644=2845.466509\ {\rm W}.
\end{aligned}
$$

### Tính cho ứng viên mẫu $(p,s,r)=(200,288,0.70)$

$p$ là áp suất gió, $s$ là setpoint nhiệt độ gió cấp, $r$ là tỷ lệ hồi gió. Lưu lượng lần chạy gần nhất trong bài này tỷ lệ với $[42,53,34,47]$. Tính:

$$
\begin{aligned}
T_{\rm ret}
 &=\frac{\sum_z F_{{\rm last},z}\hat T_z}{\sum_z F_{{\rm last},z}}
 =\frac{42(290.5812650351)+53(291.9464792392)+34(293.6395561680)+47(292.6385861761)}{176}\\
 &=292.1325851769,\\
T_{\rm mix}&=rT_{\rm ret}+(1-r)T_o=0.70(292.1325851769)+0.30(274.15)=286.7378096239,\\
T_s&=\min(s,T_{\rm mix})=286.7378096239\ {\rm K},\\
G_{\rm full}&=1207.2 F_{\max}\sqrt{p/2000}=152.7000636542\ {\rm W/K},\\
G_{\min}&=0.10G_{\rm full}=15.2700063654\ {\rm W/K}.
\end{aligned}
$$

Chọn nhánh cho mỗi phòng. Nếu $G_{\min}(T_s-\ell)<W_\ell$, tính sưởi. Nếu điều kiện đó sai và $G_{\min}(T_s-h)>W_h$, tính làm mát. Còn lại đặt $G=G_{\min}$ và $Q_{\rm req}=0$. Phòng 1 vào nhánh sưởi vì $15.2700063654(286.7378096239-291.9337575176)=-79.3421574<807.014367$.

Trong nhánh sưởi, tính $T_{\rm hot}=\min(308.15,T_w)=308.15$, $Q_{\rm cap}=125.4\sqrt{20}[T_w-T_s]_+=24261.689393$ W và $G_{\rm useful}=\max(G_{\min},Q_{\rm cap}/\max(T_{\rm hot}-T_s,0.5))=1133.078352$ W/K.

$$
\begin{aligned}
G_1
 &=\operatorname{clip}\left(\max\left(G_{\min},\frac{W_{1,\ell}}{\max(T_{\rm hot}-\ell_1,0.5)}\right),
 G_{\min},\min(G_{\rm full},G_{\rm useful})\right)\\
 &=\operatorname{clip}(\max(15.270006,807.014367/16.216242),15.270006,152.700064)
 =49.765805375\ {\rm W/K},\\
Q_{{\rm req},1}
 &=\operatorname{clip}\big(W_{1,\ell}+G_1(\ell_1-T_s),0,\min(G_1[T_{\rm hot}-T_s]_+,Q_{\rm cap})\big)\\
 &=807.014367+49.765805375(291.9337575176-286.7378096239)=1065.594899\ {\rm W}.
\end{aligned}
$$

Hai nhánh còn lại khi tự duyệt lưới:

- Nếu sưởi và $T_s>\ell+0.5$, thay công thức $G$ bằng $\operatorname{clip}(W_\ell/\max(T_s-\ell,0.5),G_{\min},G_{\rm full})$. Dùng cùng công thức $Q_{\rm req}$ với $G$ mới.
- Nếu làm mát, đặt $Q_{\rm req}=0$. Khi $T_s<h-0.3$, dùng $G=\operatorname{clip}(-W_h/\max(h-T_s,0.3),G_{\min},G_{\rm full})$. Khi $T_s\ge h-0.3$, dùng $G_{\rm full}$ nếu $T_s<\hat T$, còn lại dùng $G_{\min}$.

Dùng $(G,Q_{\rm req})$ để dự báo nhiệt và đo độ lệch ngoài dải cho từng phòng:

$$
T_z^{+}=\frac{\hat T_z+g_z(Q_{{\rm req},z}+G_zT_s+B_z)}{1+g_z(G_z+U_z)},\qquad
d_z=[\ell_z-T_z^{+}]_++[T_z^{+}-h_z]_+.
$$

| Phòng | $W_\ell$ (W) | $W_h$ (W) | Nhánh | $G$ (W/K) | $Q_{\rm req}$ (W) | $T^{+}$ (K) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 807.014367 | 2845.466508 | Sưởi | 49.765805 | 1065.594899 | 291.933758 |
| 2 | 465.647526 | 3116.049588 | Sưởi | 29.974072 | 641.810544 | 292.614990 |
| 3 | −446.174109 | 2552.089613 | Gió tối thiểu | 15.270006 | 0 | 293.705763 |
| 4 | 300.030431 | 4365.276086 | Sưởi | 19.753683 | 422.969619 | 292.961418 |

## 7. N6 · Chấm điểm và chọn ứng viên, kể cả OFF

Với ứng viên mẫu, $\sum_zG_z=114.763567$, $\sum_zQ_{{\rm req},z}=2130.375062$ W và $\sum_zd_z$ xấp xỉ 0.

$$
\begin{aligned}
P_{\rm fan}&=\frac{\sum G_z}{1207.2}\frac{\max(p,200)}{0.90}(2-r)
=\frac{114.763567}{1207.2}\frac{200}{0.90}(2-0.70)=27.463485\ {\rm W},\\
P_{\rm cool}&=\frac{\sum G_z[T_{\rm mix}-T_s]_+}{3.5}=0,\\
J&=1.90(P_{\rm fan}+P_{\rm cool})+\sum Q_{{\rm req},z}+30000\sum d_z\\
 &\approx 1.90(27.463485)+2130.375062=2182.555684.
\end{aligned}
$$

**Tính OFF** bằng $G=Q=0$:

$$
T_{z,\rm off}=\frac{\hat T_z+g_zB_z}{1+g_zU_z},\qquad
J_{\rm off}=30000\sum_z\big([\ell_z-T_{z,\rm off}]_++[T_{z,\rm off}-h_z]_+\big).
$$

$T_{\rm off}\approx[289.922611,291.841691,293.838308,292.662193]$ K. Vi phạm theo phòng xấp xỉ $[2.011147,0.773299,0,0.299225]$ K. Vậy $J_{\rm off}=92510.119243$.

Khi AHU được phép chạy và $J_{\rm off}>0$, duyệt 360 bộ $(p,s,r)$ theo thứ tự dưới đây. Vòng ngoài là $p$, vòng giữa là $s$, vòng trong là $r$. Mỗi bộ dùng lại $W_\ell,W_h$ và tính lại từ $T_{\rm mix}$ ở bước 6.

- $p$: 200, 260, 340, 450, 600, 800, 1100, 1500, 2000 Pa.
- $s$: 285, 286.5, 288, 290, 292, 294, 296, 298, 301, 305 K.
- $r$: 0.70, 0.50, 0.25, 0.

| Cấu hình | $p$ (Pa) | $s$ (K) | $r$ | $P_{\rm cool}$ (W) | $\sum Q_{\rm req}$ (W) | $J$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OFF | 0 | — | — | 0 | 0 | 92510.12 |
| #1 | 200 | 285.0 | 0.70 | 56.9821 | 2303.2759 | 2463.72 |
| #5 | 200 | 286.5 | 0.70 | 7.7977 | 2154.0356 | 2221.03 |
| #9 | 200 | 288.0 | 0.70 | 0 | 2130.3751 | **2182.56** |
| #13 | 200 | 290.0 | 0.70 | 0 | 2130.3751 | **2182.56** |

Cấu hình **#9** là ứng viên bật đầu tiên đạt cực tiểu. #9 và #13 hòa vì hai setpoint đều cao hơn $T_{\rm mix}$, nên cho cùng $T_s$. Chọn OFF nếu AHU chưa được phép chạy, $J_{\rm off}=0$, hoặc $J_{\rm off}\le J_{\min,{\rm bật}}$.

Damper theo phòng là $\operatorname{clip}(G/G_{\rm full},0.10,1)$. Phòng 1 lấy $49.765805375/152.700063654=0.325905597$, tức 32.59%.

## 8. N7 · Ghép áp bơm và van reheat

Dùng cấu hình thắng từ bước 7:

$$
\begin{aligned}
\Delta T_{w,z}&=\max(T_w-T_{s,z},1)=43.2621903761\ {\rm K},\\
a_z^{\rm coil}&=\frac{Q_{{\rm req},z}}{125.4\Delta T_{w,z}}
 =[0.1964201744,0.1183043755,0,0.0779656194],\\
p_w&=\operatorname{clip}(1.03\max_z(a_z^{\rm coil})^2,0,20)
 =1.03(0.1964201744)^2=0.0397383114\ {\rm bar}.
\end{aligned}
$$

$p_w$ ở dòng cuối áp khi ít nhất một coil yêu cầu trên 1 W. Nếu không, đặt $p_w=0$ và đóng van. Khi $p_w>0$, $v_z=\operatorname{clip}(a_z^{\rm coil}/\sqrt{p_w},0,1)$. Phòng 1 lấy $0.1964201744/\sqrt{0.0397383114}=0.9853292782$, tức 98.53%.

$$
Q_{{\rm est},z}=\min\left(125.4\sqrt{p_w}\,v_z[T_w-T_{s,z}]_+,\ G_z[308.15-T_{s,z}]_+\right).
$$

Ở phòng 1, hai vế của phép $\min$ đều xấp xỉ $1065.594899$ W.

| Phòng | Damper | Van reheat | $Q_{\rm est}$ (W) |
| --- | ---: | ---: | ---: |
| 1 | 32.59% | 98.53% | 1065.59 |
| 2 | 19.63% | 59.35% | 641.81 |
| 3 | 10.00% | 0.00% | 0.00 |
| 4 | 12.94% | 39.11% | 422.97 |

## 9. N7 · Phát lệnh và lưu lịch sử

AHU bật và bơm bật, tức lệnh rời rạc $[1,1]$. Lệnh liên tục gồm setpoint gió **288 K**, áp suất gió **200 Pa**, hồi gió **70%**, setpoint nước **332 K**, áp bơm **0.0397383114 bar**, cùng damper và van từng phòng. Nhiệt gió $T_s=286.7378096239$ K là giá trị tính trong mô hình. Setpoint 288 K là lệnh gửi đi.

Với miền giá trị vật lý $[a,b]$ và miền chuẩn hóa $[-1,1]$:

$$
u_{\rm norm}=-1+2\frac{\operatorname{clip}(u_{\rm physical},a,b)-a}{b-a}.
$$

Ví dụ, áp suất gió dùng $[0,2000]$ Pa, nên $u_{\rm norm}=-1+2(200/2000)=-0.8$. Damper phòng 1 dùng $[0,1]$, nên $u_{\rm norm}=-1+2(0.325905597)=-0.348188806$. Mã trả các lệnh liên tục ở float32.

Phòng 1 ghi vào cuối lịch sử bản ghi $(G,T_s,Q_{\rm est},u,M_{\rm now})=(49.765805375,286.737809624,1065.594898905,0,290.984564442)$. $Q_{\rm est}$ đến từ phép tính coil và giới hạn xả gió. Bước kế tiếp dùng lại bản ghi khi khớp số đo trễ với tác động.

## Bài phụ 16:15 · Tính nhánh có người rời phòng

Giữ mặt bằng, trạng thái đầu và hai bản ghi như bài chính, đổi cờ tiện nghi trong cả hai bản ghi và quan sát thành $u=1$. Ngoài trời là 282.15 K. Số đếm hiện tại là 3, hai giá trị đã đệm là $N_{\rm trước}=3$ và $N_{\rm cũ}=4$. Đỉnh đã quan sát là 4 người. Tám mẫu chữ ký trước bước là $[0.95,1.03,1.02,1.01,0.99,0.98,1.04,1.00]$. Nhiệt vừa đo theo phòng là $[290.9546827795,292.4812785388,294.1087060703,293.2165504122]$ K.

1. **Dự báo và trừ số đo.** Phòng 1 có $L_{\rm mode}=-320+1(160)=-160$ W. Dùng N1 với $H_{-2}$ cho $T_{\rm pred}=291.1132930514$ K, nên $e_1=290.9546827795-291.1132930514=-0.1586102719$ K. $S_1=0.002265861$ K/W. Ba phòng còn lại có $e=0$ trong bài này.
2. **Quy đổi phần dư theo biến động đếm.** $\Delta N=N_{\rm trước}-N_{\rm cũ}=-1$. Tính $r_z=\operatorname{sgn}(\Delta N)e_z/(70S_z)$. Ở phòng 1, $r_1=(-1)(-0.1586102719)/(70\cdot0.002265861)\approx1$, nên $r=[1,0,0,0]$.
3. **Trừ trung vị và cập nhật chữ ký.** Nhóm AHU có 4 phòng, trung vị $r$ bằng 0 và độ phân tán $1.4826\operatorname{median}(|r-\operatorname{median}(r)|)$ bằng 0. Giá trị lớn nhất 1 nằm trong $(0.3,3)$, lớn hơn $8\cdot0$ và lớn hơn $3\max(0,0)$ với giá trị nhì bằng 0. Thêm chữ ký 1 vào bộ mẫu. Trung vị của 9 mẫu là 1.
4. **Quy gán lượt rời và kiểm sức chứa.** Chia tín hiệu đã trừ trung vị cho trung vị chữ ký, được $[1,0,0,0]$. Phòng 1 nằm trong khoảng nhận một lượt $[0.62,1.50]$. Tổng lượt quy gán bằng $|\Delta N|=1$. Sức chứa mỗi phòng là $\max(1,\lceil 4/4-10^{-9}\rceil)=1$. Phòng 1 chạm ngưỡng nhả, các phòng còn lại giữ chế độ tiện nghi.
5. **Đặt dải mới và điều phối.** Sau bù trễ, $\hat T_1=291.0159166982$ K. Dùng dải nhả $[293.15-3,297.15+10]=[290.15,307.15]$ K cho phòng 1. Dùng $[293.28125,297.01875]$ K cho các phòng còn lại. Lặp N5–N7 với dữ liệu ca chiều. Lưới chọn #13 ở $(200\ {\rm Pa},290\ {\rm K},0.70)$. Chỉ phòng 2 cần reheat, với $537.440771$ W.

| Mốc tự chấm | 05:35 | 16:15 |
| --- | ---: | ---: |
| $e_1$ (K) | −0.040000 | −0.158610 |
| $\hat T_1$ (K) | 290.581265 | 291.015917 |
| Dải mục tiêu phòng 1 (K) | [291.933758, 297.01375] | [290.15, 307.15] |
| Cấu hình bật thắng | #9 | #13 |
| $J$ thắng | 2182.555684 | 571.388587 |
| $J_{\rm off}$ | 92510.119243 | 21379.276167 |
| Áp bơm (bar) | 0.039738311 | 0.011547616 |

Số ứng viên bắt đầu từ 1. Đối chiếu số của từng phòng và từng ứng viên trong [mô phỏng tương tác](nmindui-step-by-step.html).
