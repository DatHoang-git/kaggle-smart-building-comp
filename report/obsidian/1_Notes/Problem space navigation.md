---
created: 2026-12-07
tags:
category:
  - "[[Class]]"
project:
  - "[[Kaggle Contest - Smart Buildings Competition]]"
subject:
  - "[[Class. Học máy + Machine learning|ML]]"
---
---

dù mục tiêu đề ra là xây dựng _"mô hình nền tảng học máy cho điều khiển tòa nhà"_ (_Building Foundation Models_), cả bảng xếp hạng mã nguồn lẫn hạng mục bài báo thắng giải Round 1 lại đang bị áp đảo bởi **các bộ điều khiển dựa trên vật lý bậc nhất kết hợp nhận dạng hệ thống trực tuyến (Online RLS + Physics-Inversion MPC)** thay vì các mạng nơ-ron tiền huấn luyện quy mô lớn.

# Bài toán
**quyết định tuần tự quan sát một phần ([[POMDP - Partially Observed Markov Decision Process|POMDP]]) đa tòa nhà có tổng quát hóa zero-shot** 

output: policy điều khiển HVAC duy nhất (`smart_buildings_inference_server.Policy`)
test: 30 kịch bản ẩn hoàn toàn mới gồm 6 tòa nhà chưa từng thấy kết hợp 5 trạm khí hậu chưa từng thấy, vận hành liên tục 30 ngày ở chu kỳ 5 phút mỗi bước (8,640 bước mỗi kịch bản)

mô phỏng bằng: mở rộng của **Smart Buildings Control Suite (`sbsim`)** từ Google

quy mô / kích cỡ input:
- số tầng (2–4 tầng), chiều dài, chiều rộng, hình dáng chu vi, bố cục phòng và lịch hiện diện, 6 tham số vật liệu vỏ bọc, số vùng nhiệt ($V$ trong khoảng 30–85 zone) và số bộ xử lý không khí AHU ($K$ trong khoảng 3–9, mỗi AHU phục vụ tối đa 10 zone)
- quy mô thiết bị biến thiên theo từng công trình, **không gian quan sát có độ dài thay đổi** (khoảng 283-703 chiều)
- **không gian hành động** lai gồm $K+1$ lệnh bật/tắt rời rạc cùng $3K + 2 + 2V$ điểm đặt liên tục nằm trong đoạn $[-1, 1]$


![[Problem space navigation .excalidraw#^as-image,padding=0]]

![[Problem space navigation _0.excalidraw]]