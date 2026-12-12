---
created: 2026-11-27
tags:
  - rl
  - reinforcement_learning
category:
  - "[[Class]]"
subject:
  - "[[ML - Machine Learning]]"
  - "[[RL - Reinforcement Learning]]"
aliases:
  - POMDP
project:
  - "[[Kaggle Contest - Smart Buildings Competition]]"
---
---
Bài toán chung:
Tại mỗi thời gian, $s_t$ là trạng thái thật, nhưng chỉ quan sát được một phần của nó th - $o_t$ (vì nhiều lí do).
Ta áp dụng bài toán [[MDP]] trên đó,
Với mỗi state như thế thì cần đưa ra hành động thỏa mãn formulation:
$$
min E\left[ \sum_{t=1}^T l(s_{t}, a_{t}) \right]
$$
Sau đây là các hướng survey được về cách người ta modeling bài toán tới ngày 27/11:
### **Nhánh 1: Hybrid Model-Based + Residual RL (Tối ưu phân tầng lai)**
tldr: Tối ưu cục bộ ngắn hạn để thỏa mãn các ràng buộc cứng --> Rồi từ base đó tối ưu hóa tiếp trên tổng chi phí / phần thưởng dài hạn

- **Bộ giải nền:** Một vài quan sát + Tri thức có sẵn. Đây là một hàm deterministic
- **Bộ giải bên trên:** (Sử dụng RL) Tối ưu hóa **tổng chi phí/phần thưởng dài hạn tích lũy** trên phân phối nhiều môi trường
![[Pasted image 20261127203058.png]]
nhưng **chỉ tối ưu phần hiệu chỉnh có chặn Δt​** cộng vào đề xuất của tầng dưới (thay vì học hành động từ đầu).


Người ta sử dụng ba nguồn kiến thức như sau: 
- ràng buộc cứng là các insight mà con người nhận ra (mr obvious) 
- **nghiệm tối ưu cận thị**, chỉ tối ưu chi phí ở một bước hiện tại hoặc một vài bước rất ngắn; 
- và phần sau thì mới sử dụng reinforcement learning để xử lý các dự đoán lỗi lặp lại. 

offline làm nền ---> tiến tới online

![[Pasted image 20261127205242.png|645]]
### **Nhánh 2: Online System Identification + Latent State Estimation + Model-Based Control**
