# Từ RLS và Kalman đến lệnh HVAC trong một bước điều khiển

Bản nháp ASCII để duyệt riêng. Số phương trình theo [Method](04_method.md) và [Appendix C](12_appendix_c.md). Các khối đánh chữ A–F là vị trí trong sơ đồ. Đọc từ trên xuống, dấu [t+1] chỉ dữ liệu giữ lại cho vòng sau.

## 1. Bản đồ toàn bộ luồng

~~~text
          y_t, y_(t-1), a_(t-2), T_out, trang thai cu
                                |
             +------------------+------------------+
             v                  v                  v
      [A1] Eq.2          [A2] Eq.3          [D] Shadow rieng
      e1 = y_t-T1_pre    e2 = y_t-T2_pre    e_sh = y_t-Tsh_pre
             |                  |                  |
             +------> [C] <-----+                  +--> [RELEASE]
                       |
              Eq.4: MSE1,MSE2 -> w1,w2

 [B] y_t, dy, phi, Tm_prev -> RLS -> theta_t,b_t -> F_t,B_t
                                                       |
                  x_prev,P_prev -> KF predict <--------+
                                      |
                             y_t -> KF update
                                      |
                         x+, P+ -> luu cho t+1
                                      |
                                      v
 [E] Model 1 moi + theta_t,b_t + Tm_t + w1,w2 + a_(t-1)
      |
      +--> T_now, Tm_now ---------------------> [ROLLOUT]
      |    T_now -----------------------------> [DISPATCH]
      |
      +--> Eq.5: g_eff, U_eff, psi_eff -------> [DISPATCH]
      |            |
      |            +--> g_eff, U_eff ----+
      |                                  v
      |    e1,e2,w1,w2 -> Eq.C5 -----> Eq.C6 -> [TARGETS], [ROLLOUT]
      |
      +--> he so dong hoc rieng theo che do --> [ROLLOUT]

 [RELEASE] e_sh, S_z, count drop -> release[z] ----> [TARGETS]
 N_peak,V -> N_est --+--> Eq.6: L_hol + N_t ------> [TARGETS]
                     +--> P_any(u) ----------------> [ROLLOUT]

 [ROLLOUT] Eq.7 + Eq.1 + T_water + T_out + gio mo
                           |
                           v
                  lead*, profile*, cap
                           |
                           v
 [TARGETS] Chon theo gio -> low, high, bat/tat, cap
                           |
                           v
 [DISPATCH] T_now + Eq.5 + muc tieu -> dao Eq.2
                           |
                           v
                a_t -> HVAC -> luu lich su
              t+1: bu tre   t+2: cham du bao
~~~

Ở sơ đồ tổng quan, các residual được viết gọn trước khi giới hạn biên độ. Các nhãn [TARGETS], [ROLLOUT] và [DISPATCH] lặp lại để chỉ nơi nhận dữ liệu. A1 và A2 dùng cùng nhiệt độ đo. B dùng số đo và trạng thái cũ để học riêng, không dùng e2 làm sai số RLS. D đọc cùng cảm biến và lịch sử lệnh nhưng có trạng thái riêng.

## 2. A–B. Từ một nhiệt độ đo tới ba sai số

Bỏ chỉ số zone $z$ ở những chỗ không gây nhầm. Đặt $y_t=T_{z,t}$, $h$ là cờ chế độ theo lịch. Trong khối quan sát, $G,T_{sa},Q,T_{out},h$ lấy từ lịch sử ứng với $a_{t-2}$. Ký hiệu $G$ là độ dẫn nhiệt của luồng gió, $B_t$ là ma trận đầu vào, còn $B^{lo},B^{hi}$ là biên nhiệt.

~~~text
            y_(t-1), y_t, a_(t-2), Tm_(t-1), theta_(t-1), b_(t-1)
                                     |
              +----------------------+----------------------+
              v                                             v
   A1. Eq.2, model 1 cu                         A2. Eq.3, model 2 cu
   T1_pre = f1(y_prev, ...)                     T2_pre = f2(y_prev,Tm_prev,...)
   e1 = clip(y_t-T1_pre, -3,3)                  e2 = clip(y_t-T2_pre, -3,3)
       |           |                                |          |
       |           +----------> Eq.4 <--------------+          |
       v                                                       v
   Cap nhat model 1                             B1. MAP-RLS, Eq.C2-C3
   g1, U1, q1, m1                               phi, dy, b_prev -> r_rls
       |                                         -> theta_t, Sigma_t, b_t
       |                                                       |
       |                                                       v
       |                                         B2. Nap he so vao Eq.3
       |                                             F_t, B_t, u
       |                                                       |
       |                                                       v
       |                                         B3. KF predict, Eq.C4
       |                                         x_prev, P_prev -> x-, P-
       |                                                       |
       |                                                       v
       |                                         B4. KF update voi y_t
       |                                         nu = clip(y_t-H*x-, -4,4)
       |                                         x+, P+ -> luu cho t+1
       |                                                       |
       v                                                       v
     Eq.2 voi a_(t-1)                       Eq.3 voi y_t, Tm_t, a_(t-1)
       |                                                       |
       +------------------> E. Uoc luong hien tai <------------+
~~~

**Hai mô hình dự báo.** Viết $A=G T_{sa}+Q$ và $T$ là nhiệt độ đầu vào. Đặt $m_1$ là trung bình trượt của nhiệt độ phòng, $T_m$ là trạng thái nhiệt ẩn của mô hình hai trạng thái.

$$
f_1(T)=\frac{T+g_1(A+\psi_1)}{1+g_1(G+U_1)},\quad
\psi_1=q_1+U_1m_1. \qquad (2)
$$

$$
D=1+g_2G+\kappa_e+\kappa_a,\quad
f_2(T,T_m)=\frac{T+g_2 A+\kappa_e T_{out}+\kappa_a T_m+q_b}{D}. \qquad (3)
$$

Ở đây $\kappa_e=\kappa_{\rm ext}$, $\kappa_a=\kappa_{\rm am}$, $q_b=q_0+q_{\rm sch}h+b$. Khi chấm dự báo, cả hai hàm lấy $T=y_{t-1}$ và dùng tham số cũ. BMA nhận $e_1,e_2$ đã lưu trước cập nhật.

**B1. RLS học năm hệ số.** $\Delta y=y_t-y_{t-1}$, $c_L(v)=\operatorname{clip}(v,-L,L)$. Với số đo hợp lệ và $|\Delta y|\le4$ K:

$$
\phi_t=\begin{bmatrix}
[G(T_{sa}-y_t)+Q]/1000\\
c_5((T_{out}-y_t)/20)\\
c_5((T_{m,t-1}-y_t)/5)\\1\\h
\end{bmatrix},\qquad
r_{\rm RLS}=c_{2.5}(\Delta y-b_{t-1}-\phi_t^\top\theta_{t-1}).
$$

Đặt $M$ là ma trận đường chéo của mask trong Eq. (C3), $\tilde\phi=M\phi$, $\xi=M\Sigma_{t-1}\tilde\phi$. Ma trận $\Sigma$ theo dõi độ bất định của tham số RLS, tách khỏi $P$ của KF.

$$
K_R=\frac{\xi}{1+\tilde\phi^\top\xi},\quad
\theta'=\theta_{t-1}+K_Rr_{\rm RLS},\quad
\theta_t=\operatorname{clip}_{\rm bounds}
[\theta'-\lambda_r M_r(\theta'-\theta_0)].
$$

$$
L=I-K_R\tilde\phi^\top,\quad
\Sigma_J=L\Sigma_{t-1}L^\top+K_RK_R^\top,\quad
b_t=c_2(0.8b_{t-1}+0.2c_3(\Delta y-\phi_t^\top\theta_t)).
$$

$M_r$ loại hệ số chặn khỏi ridge. Sau khi đối xứng hóa $\Sigma_J$, code chỉ tăng phương sai trên đường chéo của kênh đang hoạt động nếu giá trị dưới 10, bằng cách chia cho $0.996$. Kênh khóa giữ nguyên tham số và phương sai riêng. Hiệp phương sai chéo vẫn có thể đổi.

**B2–B4. Cầu nối sang Kalman.** Giải mã $\theta_t$ theo thứ tự chỉ số từ 0. Sau giới hạn vật lý ở Eq. (C1)–(C3), ta có

$$
(g_2,\kappa_e,\kappa_a,q_0,q_{\rm sch})
=(\theta_{t,0}/1000,\theta_{t,1}/20,\theta_{t,2}/5,\theta_{t,3},\theta_{t,4}).
$$

Tính lại $D,q_b$ bằng tham số và bias vừa cập nhật. Đặt $x=[T_a,T_m]^\top$, $H=[1,0]$.

$$
F_t=\begin{bmatrix}1/D&\kappa_a/D\\ \alpha_m&1-\alpha_m-\alpha_{me}\end{bmatrix},
\quad B_t=\begin{bmatrix}g_2/D&\kappa_e/D&1/D\\0&\alpha_{me}&0\end{bmatrix},
\quad u=\begin{bmatrix}A\\T_{out}\\q_b\end{bmatrix}.
$$

$$
x^-=F_tx^+_{t-1}+B_tu,\qquad P^-=F_tP^+_{t-1}F_t^\top+Q_{\rm proc}.
$$

$$
\nu_t=c_4(y_t-Hx^-),\qquad K_F=\frac{P^-H^\top}{HP^-H^\top+R},\qquad
x_t^+=x^-+K_F\nu_t.
$$

KF dùng $P_t^+=(I-K_FH)P^-$ với đối xứng và sàn phương sai theo Eq. (C4). Nhiệt độ khối được giới hạn trong $[240,330]$ K. Bước predict này dùng nhiệt độ không khí **đã lọc** ở vòng trước và tham số vừa học từ $y_t$. Vì vậy $\nu_t$ khác $e_2$ ngay cả khi cùng dùng Eq. (3).

## 3. C–E. Eq. (4) phân trọng số, Eq. (5) tạo hệ số điều khiển

~~~text
 e1, e2 luu tu A1,A2
          |
          v
 Eq.4: MSE1, MSE2 -> w1, w2
          |
          +--> [1] Du bao cho lenh dang cho a_(t-1)
          |        y_t + Eq.2 -> T1_now, m1_now
          |        y_t + Tm_t + Eq.3 -> T2_now, Tm_now
          |        T_now = w1*T1_now + w2*T2_now ------> dispatch, rollout
          |
          +--> [2] Eq.5: tron he so can bang nhiet
          |        g_eff, U_eff, psi_eff --------------> dispatch
          |        g_eff, U_eff -----------------------> Eq.C6
          |
          +--> [3] Eq.C5-C6: e_eff, MSE1, MSE2 -------> bien lo, hi
          |
          +--> [4] Tron he so dong hoc cho nhieu buoc
                   g, c_ext, c_am, q, alpha, alpha_e --> rollout Eq.7
~~~

**Eq. (4).** Với $j=1,2$, $m_j^{err}$ ký hiệu MSE, $\sigma$ là sigmoid. Dùng $r$ cho trọng số nội bộ trước khi áp dụng hệ số khởi động.

$$
m_{j,t}^{err}=0.96m_{j,t-1}^{err}+0.04e_j^2,\qquad
p=\sigma\left(2\ln\frac{\max(m_{1,t}^{err},10^{-8})}{\max(m_{2,t}^{err},10^{-8})}\right).
$$

$$
r_t=0.90r_{t-1}+0.10\operatorname{clip}(p,0.05,0.95),\qquad
w_2=r_t\operatorname{clip}((k-6)/12,0,1),\quad w_1=1-w_2.
$$

$k$ là số bước từ đầu episode. Trước bước 24, giữ $r$ khởi tạo theo diện tích. Hệ số khởi động tăng từ 0 đến 1 trong các bước 6–18. Khi mô hình 2 có MSE thấp hơn, $p$ tăng. Không có phép cập nhật KF nào dùng trực tiếp $p$.

**[1] Bù trễ.** Dùng lệnh $a_{t-1}$, nhiệt độ đo $y_t$ và tham số vừa cập nhật. Giới hạn mỗi dự báo trong $y_t\pm6$ K. Tính $T_{now}=w_1T_{1,now}+w_2T_{2,now}$. Song song, tiến $m_1$ và $T_m$ thêm một bước. $T_{m,now}$ là giá trị ngoại suy dành cho quyết định hiện tại. Vòng quan sát kế tiếp vẫn đọc trạng thái KF hậu nghiệm đã lưu.

**[2] Eq. (5).** Với các biến đã bù trễ và nhiệt độ ngoài trời hiện tại:

$$
\begin{aligned}
g_* &=w_1g_1+w_2g_2,\\
U_* &=\frac{w_1g_1U_1+w_2(\kappa_e+\kappa_a)}{g_*},\\
\psi_* &=\frac{w_1g_1(q_1+U_1m_{1,now})+
w_2(\kappa_e T_{out}+\kappa_aT_{m,now}+q_b)}{g_*}.
\end{aligned}
$$

Dấu $*$ chỉ hệ số hiệu dụng. Eq. (5) trộn các tích $gU$ và $g\psi$ để giữ dạng Eq. (2) khi đảo phương trình. Nó không khẳng định trung bình hai phân thức dự báo bằng phân thức tạo từ hệ số trộn.

**[3] Eq. (C5)–(C6).** Đây là các phương trình biên tiện nghi trong phụ lục. Dùng trọng số vừa cập nhật để tính $e_*=w_1e_1+w_2e_2$. Đặt $v_{lo}=\max(0,-e_*)$, $v_{hi}=\max(0,e_*)$. Với mỗi phía $d$ và chỉ khi cờ cho phép $E_{t-2,z}=1$:

$$
\zeta_{d,t}=\operatorname{clip}
\left(\zeta_{d,t-1}+0.015\,[\mathbf1(v_d>\zeta_{d,t-1})-0.04],0,0.50\right).
$$

$$
\sigma_*^2=w_1m_{1,t}^{err}+w_2m_{2,t}^{err}+w_1w_2(e_1-e_2)^2,\qquad
\Delta T_{occ}=\frac{70}{1/g_*+U_*+G_{t-1}}.
$$

$$
B^d=\operatorname{clip}(\max(\zeta_{d,t},\sigma_*)+\rho_d\Delta T_{occ},0.02,0.50),\quad
[L_c,H_c]=[T^{lo}+B^{lo},T^{hi}-B^{hi}].
$$

Trước giữa ngày làm việc, $(\rho_{lo},\rho_{hi})=(0.25,0.50)$, sau đó đảo lại. $E$ được lưu khi controller yêu cầu tiện nghi, chưa xác nhận tòa nhà trống và chưa nhả zone. Biên này không cần nhãn số người thực trong phòng.

**[4] Vì sao scheduler cần thêm hệ số?** Với một bước, Eq. (5) đã gộp nhiệt độ khối vào $\psi_*$. Khi mô phỏng nhiều bước, $T_m$ thay đổi sau mỗi bước. C3 giữ riêng hệ số khối và hệ số ngoài trời, tính cho từng chế độ ngày và đêm.

$$
\begin{aligned}
c_e&=w_2\kappa_e,&c_a&=w_1g_1U_1+w_2\kappa_a,\\
q_*&=w_1g_1q_1+w_2q_b,&
\alpha_*&=w_1\alpha_{\rm EMA}+w_2\alpha_m,\quad \alpha_{e,*}=w_2\alpha_{me}.
\end{aligned}
$$

Mỗi rollout dùng $g_*,c_e,c_a,q_*,\alpha_*,\alpha_{e,*}$ trong dạng động học tương tự Eq. (3). C3 dùng cùng trọng số với Eq. (5), không lấy một $\psi_*$ cố định cho cả buổi sáng.

## 4. D–F. Hai cách dùng xác suất có người đến

~~~text
 [Shadow] e_sh, S_z   +   N_(t-2) - N_(t-1) > 0
                 |
                 v
   Tin hieu roi phong -> kiem tra so nguoi -> release[z]
                                                  |
 N_peak, V -> N_est                               |
                |                                 |
                +--> Eq.6 -> L_hol                |
                |               |                 |
                |               v                 v
                |     N_t = 0 va da cho du?    Zone nao duoc nha?
                |           |                      |
                |           +----> muc tieu trong gio mo
                |
                +--> P_any(u) --> Eq.7 <--- dong hoc tu [4], T_now, Tm_now
                                    |   <--- T_water, L_c, gio mo cua
                                    |   <--- Eq.1: s(delta)
                                    v
                         lead*, profile*, pressure cap
                                    |
                                    v
                         muc tieu truoc gio mo
~~~

**Shadow observer.** Dùng tham số độc lập với RLS–KF. Với $S_z=g_{sh}/[1+g_{sh}(G+U_{sh})]$, độ lớn tín hiệu rời phòng là $-e_{sh}/(70S_z)$ trước bước trừ trung vị và hiệu chuẩn. Chỉ nhận số người rời nếu phân bổ theo zone khớp mức giảm headcount và qua các kiểm tra nhiễu, độ mơ hồ và sức chứa. Khi số lượt rời phòng tích lũy đạt $\max(1,\lceil N_{\max}/V\rceil)$, zone có thể dùng dải $[T^{lo}-5,T^{hi}+10]$ K trong giờ làm việc.

**Eq. (6).** Đặt $\hat N=\max(0.7V,N_{\max})$, với $V$ là số zone và $N_{\max}$ là headcount đỉnh. Mỗi bước dài 5 phút. Mô hình giả định các phép thử đến độc lập với xác suất $1/36$ mỗi bước.

$$
P_0(u)=(35/36)^{u\hat N},\qquad
L_{\rm hol}=\operatorname{clip}\left(
\left\lceil\frac{\ln 10^{-3}}{\hat N\ln(35/36)}\right\rceil,6,36\right).
$$

Nếu đang trong giờ làm việc, đã qua ít nhất $L_{\rm hol}$ bước kể từ mở cửa và $N_t=0$, controller chuyển toàn tòa nhà về chế độ nghỉ. Nhánh này vẫn hoạt động khi không có sự kiện rời phòng.

**Eq. (7).** Trước mở cửa, với AHU cần sưởi, thử tối đa sáu thời điểm bắt đầu và ba cách sưởi cho mỗi thời điểm. Khởi tạo từ $T_{now},T_{m,now}$ và nhiệt độ bồn đo được. Khi tải coil hoạt động trên 100 W, $T_w'=T_w+0.25(340-T_w)$. Khi không có tải đủ lớn, bồn nguội theo mô hình ở Appendix C.3.

$$
P_{\rm any}(u)=1-P_0(u),\quad
\delta_{z,u}=\max(T^{lo}-\hat T_{z,H+u-1},0),\quad
C_{\rm comf}=30000\,\frac{10K}{V}.
$$

$$
\begin{aligned}
J_k(\ell,\mu)&=\sum_{s=1}^{H+W}\hat E_{k,s}
+\sum_{u=1}^{W}P_{\rm any}(u)C_{\rm comf}
\sum_{z\in\mathcal G_k}5s(\delta_{z,u}),\\
(\ell^*,\mu^*)&=\arg\min_{\ell,\mu}J_k(\ell,\mu).
\end{aligned}
$$

$H$ là số bước còn lại đến mở cửa, $W=24$ bước sau mở cửa, $K$ là số AHU. $\hat E$ cộng công suất quạt có trọng số với tải reheat. Eq. (1) cho $5s(\delta)=\delta$ khi $\delta\le5$ K, và $5+(\delta-5)^2/5$ khi vượt ngưỡng. Khi chạy rollout, mục tiêu là $L_c$, còn phạt thiếu nhiệt dùng ngưỡng gốc $T^{lo}$.

**Điểm nối giữa Eq. (6) và Eq. (7) là $P_0(u)$.** Eq. (6) giải tìm thời gian chờ, Eq. (7) lấy xác suất bù ở từng bước. Scheduler có thể lập kế hoạch trước khi biết hôm nay có ai đến hay không.

## 5. Hội tụ tại dispatcher

~~~text
   Trong gio mo                         Truoc gio mo
   +-- cuoi ngay: trim                  +-- can suoi: dung ke hoach Eq.7
   +-- toa nha trong: idle              +-- nhe/nong: ramp nen
   +-- zone da nha: noi rong dai        +-- chua den luc bat: idle
   +-- con lai: [L_c, H_c]              +-- night flush neu du dieu kien
                 |                                    |
                 +-------------> targets <------------+
                                   |
       T_now, g*, U*, psi* ------> v
                       Dao Eq.2 tai low va high
                                   |
                                   v
              AHU: OFF hoac diem van hanh hop le
              Zone: damper, reheat   |   Boiler: lenh nuoc
                                   v
                          a_t -> luu lich su
~~~

Với ngưỡng $T^\star$ đang có hiệu lực, dispatcher tính nhu cầu nhiệt thuần

$$
Q_{\rm need}(T^\star)=\frac{T^\star-T_{now}}{g_*}+U_*T^\star-\psi_*
=G(T_{sa}-T^\star)+Q.
$$

Khi AHU cần chạy, cấu hình cơ sở có $9\times10\times4=360$ ứng viên trước khi áp trần áp suất, cùng phương án tắt. Nếu không cần chạy, có thể trả về OFF ngay. Night flush đủ điều kiện là ngoại lệ dùng lệnh riêng. Sang vòng sau, $a_t$ là lệnh đang chờ. Đến vòng $t+2$, nó được ghép với số đo để tính sai số mới.

## 6. Đối chiếu mã nguồn

[Notebook submission](../../notebook/nb_sub_dirb_v3_final_clean.ipynb). Tên nội bộ M2 và M3 tương ứng với mô hình một và hai trạng thái. M3 trong code ở đây khác với module C3 lập lịch.

| Khối | Hàm cần đọc |
|---|---|
| Eq. (2)–(3), RLS, KF | _observe_m2, _m3_step_state, _update_m3 |
| Eq. (4), (C5) | _observe, _current_w3 |
| Bù trễ, Eq. (5), (C6) | _decide, _effective_model_params, _compute_comfort_margins |
| C2 và Eq. (6) | _observe_m2_slow, _sense, _holiday_confirm_hours |
| C3 và Eq. (7) | _ahu_dynamics_params, _solve_ahu_late_start |
| Mục tiêu và lệnh | _targets_per_ahu, _dispatch, _decide |
