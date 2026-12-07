# Kế hoạch nghiên cứu & chuỗi thực nghiệm — NeurIPS 2026 Smart Buildings, Round 2

*Phiên bản 1 — 07/12/2026 (ICT). Dựa trên: bản khảo sát "Khảo Sát NeurIPS Smart Buildings" của đội, leaderboard và forum Kaggle đọc ngày 07/12, starter-kit R2 (`1fb7560`), hai repo nghiên cứu công khai (CtrlX của S. Morev, penalty-audit của A. Dweikat) và một thực nghiệm mới chạy trong phiên này (E0). Repo của đội chưa truy cập được khi viết (private), nên mục 11 là chỗ ánh xạ trạng thái hiện tại của đội vào kế hoạch.*

---

## 0. Tóm tắt quyết định

1. **Đích LB thực tế:** top sạch hiện là cụm 0,00859–0,00864 (#2–#11); #1 là 0,00837 nhưng bị nghi dùng seed occupancy (forum 763184) — nếu đúng sẽ mất khi ban tổ chức chạy lại với seed khác. Muốn #1 sạch cần **≤ 0,0083 public và bền trên 67 % private**, tức tốt hơn cụm dẫn đầu ~3–4 % và tốt hơn CtrlX (0,00969–0,00983) ~14–16 %.
2. **Comfort gần như đã giải xong** với bộ điều khiển mạnh (≈1 % điểm). Phần còn lại là **năng lượng + carbon**, chủ yếu gas sưởi ở khí hậu lạnh (Fairbanks ≈ 42 % điểm của CtrlX trên dev30) và điện chiller ở khí hậu nóng (≈ 35 %).
3. **Tập test ẩn là 6 tòa nhà mới × 5 *trạm thời tiết mới*** (trang Overview). dev30 không đại diện: CtrlX có tỉ lệ LB/dev30 ≈ 1,46. → **Ưu tiên số 1 là dựng bộ kiểm định dự báo được LB** (H1), trước mọi tinh chỉnh.
4. **Cược chính (H3 + H4):** thay lõi "tiên nghiệm mặt bằng đóng băng" bằng **nhận dạng trực tuyến từng phòng** (kiến trúc Shieh & Fu, #7 LB 0,00863 sạch) + **bộ lập lịch phục hồi năng lượng tối thiểu** khai thác "luật cấp nhiệt khi lạnh" (ngoài trời −25…−40 °C: gas/W hữu ích 1,4–1,6 khi phòng ở 10 °C so với 2,0–2,3 ở 21 °C). Rồi port các cơ chế giám sát đã kiểm chứng của CtrlX lên trên.
5. **Đã KILL bằng bằng chứng:** suy luận hiện diện thụ động (E0 mới + audit: ở mức ngẫu nhiên), dự báo/tra cứu thời tiết (giá trị thông tin ≈ 0,01 %), mang trạng thái giữa kịch bản (+1,5 % tệ hơn, rủi ro luật), seed occupancy (vi phạm luật).
6. **Đòn bẩy phụ thuộc luật (H2, sàn chống đông):** 278 → 268 K = −1,4 % LB. Chạy song song hai dòng (tuân thủ / mạnh tay) và dùng 2 bài nộp cuối để phòng hộ, chờ phán quyết thread 765646.
7. **Ràng buộc cứng:** notebook CPU ≤ 9 h cho 30 kịch bản → policy nên ≤ 10 ms/bước (trần 25 ms); MPC kiểu LP mỗi giờ (2,8 s/lần) là **không khả thi** về thời gian.
8. **Rủi ro hành chính:** Kaggle đang chặn người tham gia mới từ ~04/12 (thread 764882) dù timeline ghi 03/01/2027 — nếu đội chưa Join, phải xử lý ngay.

---

## 1. Trạng thái hiện tại (07/12/2026)

### 1.1 Leaderboard public (≈ 33 % dữ liệu test; 824 đội)

| hạng | đội | điểm | ghi chú |
|---|---|---|---|
| 1 | susuky | **0,00837** | cách #2 2,6 %; #2 công khai nghi vấn seed occupancy (763184) |
| 2–3 | Jeffrey Li, jolehuit | 0,00859 | Jeffrey Li khẳng định sạch, "đụng tường" |
| 4–11 | Hanif, Chris Favre, Marano, **Elias & Chun Fu** (giải Nhất bài báo R1), Ramesh Arvind, FDKA, hanxiao996, EDITH | 0,00861–0,00864 | cả cụm chỉ chênh 0,6 %, nhỏ hơn mức dao động 1–6 %/episode do chuyển mạch hỗn loạn mà khảo sát ghi nhận |
| ~50 | — | 0,00896 | |
| — | CtrlX (công khai, 278 K) / +sàn 268 K | 0,00983 / 0,00969 | nguồn: penalty-audit |
| — | notebook công khai tốt nhất sau reset | 0,00953 | "SmartBuildingbynmindui", "cpu_b + occupancy" |

Hệ quả: khoảng cách giữa code công khai và cụm dẫn đầu là **~10–12 %**; khoảng cách trong cụm dẫn đầu nằm trong nhiễu public. Thứ hạng private sẽ do **độ bền trên 20 kịch bản còn lại** quyết định, không phải 0,0001 trên public.

### 1.2 Luật và các câu hỏi đang treo (ảnh hưởng thiết kế)

| vấn đề | trạng thái | ảnh hưởng | nguồn |
|---|---|---|---|
| Test ẩn = 6 tòa nhà mới × **5 trạm thời tiết mới** | chính thức | dev30 không đại diện khí hậu → H1 | Overview |
| Top submissions được chạy lại end-to-end, seed occupancy khác | chính thức (chi tiết chưa rõ) | mọi lợi thế từ seed sẽ mất | 752678, 761628 |
| Sàn chống đông cho phòng trống (cho phép xuống < 0 °C?) | **chưa trả lời** | 278→268 K = −1,4 % LB | 765646, 761628 |
| Giữ trạng thái giữa các kịch bản | **chưa trả lời** | đo được là có hại (+1,5 %) → không dùng | 763184 |
| Tra cứu thời tiết từ dữ liệu công khai | **chưa trả lời** | giá trị thông tin ≈ 0 → không dùng | 764628 |
| Hạn đăng ký 03/01 nhưng Kaggle đã chặn Join | lỗi cấu hình, chưa sửa | rủi ro tư cách | 764882 |
| Hạn Round 2 "sẽ được gia hạn" | chưa công bố ngày | lịch có thể giãn | 761628 |
| CPU ≤ 9 h, tắt Internet, dữ liệu/mô hình công khai được phép | chính thức | ngân sách thời gian policy | Overview |

### 1.3 Những gì cộng đồng đã đo (không cần làm lại)

* **Phân rã điểm của CtrlX trên dev30 (R2, 30 ngày, dữ liệu penalty-audit):**

| trạm | điểm TB | tỉ trọng tổng | comfort | energy (tiền) | carbon |
|---|---|---|---|---|---|
| Fairbanks | 0,0143 | **41,8 %** | 0,8 % | 28,7 % | **70,5 %** |
| Phoenix | 0,0066 | 19,2 % | 0,7 % | **77,9 %** | 21,4 % |
| Singapore | 0,0055 | 16,2 % | 0,6 % | **80,4 %** | 19,0 % |
| Atlanta | 0,0043 | 12,6 % | 1,4 % | 56,7 % | 41,8 % |
| Denver | 0,0035 | 10,1 % | 2,7 % | 47,5 % | 49,9 % |

* **Thiết bị đã nằm sát sàn** khi sưởi/làm mát: 30 % gió tươi (recirc 0,7 trần), áp suất tĩnh và damper ở sàn, cuộn reheat ở trần 35 °C; trong làm mát SAT ở sàn 285 K 92–100 % thời gian, COP chiller hằng số 3,5 → không có đòn bẩy hiệu suất phía lạnh ngoài lưu lượng (CtrlX `docs/cool_gap.md`).
* **~50 % nhiệt cuộn reheat ở Fairbanks là sưởi gió tươi bắt buộc**; tỉ số gas/nhiệt hữu ích ≈ 2,16–2,24 ở 294 K và **không phụ thuộc lưu lượng** tại trần xả — chỉ *giờ chạy* và *nhiệt độ phòng khi chạy* thay đổi được nó (`docs/energy_flow.md`, `docs/opt_gap.md`).
* **Khung 04–08 h chiếm ~41 % hóa đơn tuần Fairbanks**; dừng sưởi đêm + phục hồi "một phát ở trần công suất" cho −13,8 % trên anchor (CtrlW5, `docs/control_gap.md`).
* CtrlX đã thử >40 cơ chế; mọi tinh chỉnh 1 tham số và CMA-ES toàn cục đều cạn (≤ 0,07 %). Tác giả *tuyên bố* tối ưu vòng hở chính xác chỉ tốt hơn 0,16 %, nhưng tài liệu `docs/exact_opt.md` cùng repo ghi bảng headroom **chưa được lấp** (adjoint chưa qua cổng). → **Coi tuyên bố 0,16 % là chưa kiểm chứng**; LB nói ngược lại (khoảng cách 12–16 %).
* Giá trị thông tin (VOI): occupancy từng phòng hoàn hảo −4,3 % (thả buổi chiều) đến −6,5 % (biết cả ngày) điểm CtrlX; dự báo thời tiết hoàn hảo 12 h chỉ đáng +0,01 % so với một luật cố định (`docs/voi_oracle.md`, penalty-audit).

---

## 2. Giải phẫu định lượng của hàm thưởng (tính lại từ mã chính thức)

`tools/reward_economics.py` đọc trực tiếp lớp giá điện/gas của simulator:

| | điện (mỗi kW, K = 1 AHU) | gas (mỗi kW) | điện/gas |
|---|---|---|---|
| tháng 1, 03:00 | 0,002072 /bước | 0,001143 | 1,81 |
| tháng 1, 14:00 | 0,002251 | 0,001073 | 2,10 |
| tháng 7, 14:00 | 0,002387 | 0,001020 | 2,34 |

* **1 kW điện đắt ~2× 1 kW gas** trong điểm. Điểm chia cho số AHU K (mẫu số chuẩn hoá theo 80 kW và 205 kW mỗi AHU).
* **Chênh lệch theo giờ chỉ 6–9 %**, và gas còn *rẻ hơn* vào giờ cao điểm (do mẫu số chứa giá điện) → dịch tải theo giá là đòn bẩy rất nhỏ.
* **1 K lệch cho mọi người có mặt = 0,12/bước**, không phụ thuộc số người (regret trung bình trên người có mặt). Bằng ~109 kW gas *mỗi AHU*. 0,1 K lệch toàn bộ = 0,012/bước — bằng ~30 % loss mỗi bước của một tuần Fairbanks tháng 1 và ~85 % loss trung bình Fairbanks trên dev30 → comfort là ràng buộc cứng trên thực tế.

**Luật cấp nhiệt khi lạnh** (gas đốt / W nhiệt hữu ích vào phòng, xả 308,15 K, 30 % gió tươi):

| | phòng 10 °C | 15 °C | 18 °C | 21 °C |
|---|---|---|---|---|
| ngoài trời −40 °C | 1,60 | 1,82 | 2,02 | 2,31 |
| −25 °C | 1,42 | 1,60 | 1,76 | 1,99 |
| −10 °C | 1,24 | 1,38 | 1,49 | 1,66 |
| 0 °C | 1,12 | 1,23 | 1,32 | 1,45 |

Đây là nền vật lý của H4: **nạp nhiệt khi phòng còn lạnh (10 °C) rẻ hơn ~25–31 % mỗi W** so với giữ phòng ở mép dải; đổi lại là tổn thất vỏ trong thời gian chờ và giới hạn công suất buổi sáng. Bài toán thời điểm khởi động tối ưu là một bài toán điều khiển tối ưu nhỏ, giải được bằng mô phỏng ngược trên mô hình nhận dạng.

---

## 3. Thực nghiệm mới trong phiên này: E0 (chi tiết ở `E0_occupancy_observability.md`)

Câu hỏi: đã biết chính xác *thời điểm* mỗi người rời đi (từ `num_occupants`), có xác định được *phòng nào* không? Ba bộ ước lượng chỉ dùng quan sát (matched filter đồng bộ sự kiện, gán có ràng buộc, trôi nỗ lực khử common-mode) trên Phoenix/Singapore/Atlanta/Fairbanks:

* top-1 theo sự kiện ≈ 0,03 so với ngẫu nhiên 0,055–0,069; gán có ràng buộc đúng 0,06–0,10; AUC "phòng trống" trong cùng bước 0,48–0,59.
* Dấu vết một người ≈ 0,06 K, nhiễu nhiệt độ vòng kín 0,25–0,33 K/bước.
* Phụ phẩm hữu ích: `num_occupants` là số người thô, trễ đúng 1 bước.

**Kết luận: KILL suy luận hiện diện thụ động** (hai nguồn bằng chứng độc lập). Không có thông tin từng phòng thì không tồn tại "thả xác suất" có lợi vì các phòng hoán đổi được.

---

## 4. Bản đồ giả thuyết

Ký hiệu: **EV** = (xác suất thành công) × (mức cải thiện điểm nếu thành công), tính trên LB so với nền sạch tốt nhất của đội. Mức cải thiện là ước lượng có nguồn, không phải lời hứa.

| ID | giả thuyết | loại | gain nếu đúng | P | EV | chi phí | rủi ro | ưu tiên |
|---|---|---|---|---|---|---|---|---|
| H1 | Bộ kiểm định khí hậu đa dạng hiệu chỉnh theo LB dự báo LB tốt hơn dev30 | nền tảng | gián tiếp (tránh chọn sai) | 0,7 | rất cao | trung bình | thấp | **P0** |
| H2 | Sàn chống đông động (268 K / theo công suất) | luật | 1,4–2,8 % | 0,9 | 1,3–2,5 % | thấp | **luật** | **P0** |
| H3 | Nhận dạng trực tuyến từng phòng (RLS có biên, 2 trạng thái) thay tiên nghiệm đóng băng | lõi | 4–9 % | 0,5 | 2–4,5 % | cao | kỹ thuật | **P1 — cược chính** |
| H4 | Bộ lập lịch phục hồi năng lượng tối thiểu (luật cấp nhiệt khi lạnh + công suất + khối nhiệt) | lõi | 1–3 % | 0,5 | 0,5–1,5 % | trung bình | thấp | **P1** |
| H10 | Chống thảm họa đuôi trên khí hậu/tòa nhà lạ | bảo hiểm | tránh −5…−20 % trên vài kịch bản | 0,6 | cao (private) | trung bình | thấp | **P1** |
| H14/15 | Port cơ chế CtrlX đã kiểm chứng (ngày lễ, margin theo diện tích, lead đến…) lên lõi mới | port | 0 so với nền CtrlX; là điều kiện để H3 không mất ~3 % CtrlX đã có | 0,8 | (điều kiện cần) | thấp–TB | giấy phép (Apache-2.0, ghi nguồn) | **P1** |
| H8 | Tối ưu kéo nhiệt độ xuống trước giờ đến (cooling pull-down) | lõi phụ | 0,3–1 % | 0,4 | 0,2–0,4 % | thấp | thấp | P2 |
| H9 | Tham số giám sát theo ngữ cảnh (đặc trưng tòa nhà/khí hậu nhận dạng được) + CMA-ES trên pool lớn | tinh chỉnh | 0,5–1,5 % | 0,4 | 0,2–0,6 % | trung bình | quá khớp | P2 |
| H11 | Reset nước nóng/bơm theo tải | tinh chỉnh | ≤ 0,4 % | 0,5 | 0,2 % | thấp | thấp | P3 |
| H5 | Suy luận hiện diện thụ động để thả phòng | thông tin | 4,3–6,5 % (oracle) | **≈0** | 0 | — | — | **KILL** (E0) |
| H6 | Dự báo / tra cứu thời tiết | thông tin | 0,01 % | — | 0 | — | luật | **KILL** |
| H7 | Mang trạng thái giữa kịch bản | thông tin | −1,5 % (đo được) | — | <0 | — | luật | **KILL** |
| H12 | Active sensing hiện diện (đóng băng hành động ngắn) | nghiên cứu | ? | 0,1 | thấp | trung bình | comfort | bài báo |
| H13 | Chính sách học (GNN chưng cất + RL/vi phân) | dài hạn | ? | 0,15 trong 5 tuần | thấp cho LB | rất cao | — | bài báo/dài hạn |

Cộng EV (không hoàn toàn cộng tuyến tính): H2 1,3–2,5 % + H3 2–4,5 % + H4 0,5–1,5 % + H8/H9 0,4–1 % ≈ **4–9,5 %** so với nền tương đương CtrlX-278 (0,00983) → kỳ vọng **0,0089–0,0094**. Kịch bản tốt (H3 đạt mức Shieh & Fu, H4 thành công, sàn thấp được phép) ≈ **0,0083–0,0085**. Đánh giá trung thực (xác suất chủ quan): #1 sạch ~20–30 %; vào vùng giải (top 8, hiện ≤ 0,00863) cao hơn đáng kể nếu H3 thành công. Đây là lý do H3 là cược chính và G3a phải đến sớm.

### 4.1 Chi tiết từng giả thuyết ưu tiên

#### H1 — Bộ kiểm định dự báo được LB (P0, tuần 1)

* **Cơ chế:** test ẩn dùng 5 trạm mới. CtrlX: dev30 0,00684 nhưng LB 0,00983 (×1,44–1,46); holdout tự sinh 49 kịch bản lại *dễ hơn* dev30 (0,00558). Tức pool tự sinh hiện có lệch phân bố ngược chiều.
* **Dự đoán:** một pool có khí hậu khắc nghiệt hơn (thêm Minneapolis, các dải lạnh nhất Fairbanks, trạm ngoài kit từ Meteostat — dữ liệu công khai được phép) sẽ tái tạo tỉ lệ LB/local và **xếp hạng đúng** các controller có điểm LB đã biết.
* **Kiểm định:** ≥ 6 controller có điểm LB **R2** biết trước: CtrlX 0,00983, CtrlX-268 0,00969, causal-adaptive 0,00991, nmindui 0,00953, cộng các bài nộp của chính đội; bổ sung bằng cách tự nộp lại vài controller công khai (pid_water, zt-best, Residual PPO — điểm 0,01420/0,01053 trong khảo sát là R1, cần đo lại trên R2). Chạy trên 3 pool ứng viên (dev30, screen-72, stress); chọn pool có Spearman cao nhất và hồi quy tuyến tính LB ≈ a·local + b sai số nhỏ nhất.
* **Go:** Spearman ≥ 0,8 và sai số dự báo ≤ 2 %. **Nếu fail:** dùng tổ hợp có trọng số theo trạm (ước lượng trọng số bằng bình phương tối thiểu) và luôn báo cáo theo trạm.
* **Kỷ luật đi kèm:** mỗi lần nộp LB phải *ghi trước* dự đoán cục bộ (registry), sau đó đo sai số → theo dõi độ hiệu chỉnh.

#### H2 — Sàn chống đông động (P0, tuần 1, rẻ)

* **Bằng chứng:** 268 K: 30 kịch bản × 7 ngày −2,8 % (Fairbanks −6,5 %), LB 0,00983 → 0,00969; 262 K thêm −0,06 %; 278 K là quyết định sản phẩm của CtrlX, không phải tối ưu.
* **Mở rộng có nghĩa:** sàn không phải hằng số mà là *biến quyết định* của bài toán phục hồi (H4): sàn tối ưu = mức thấp nhất mà công suất buổi sáng vẫn kéo kịp. Thử {278, 273, 268, 263, không sàn} × {theo công suất}.
* **Rủi ro luật:** chờ phán quyết 765646. Giữ 2 dòng code: `compliant` (≥ 277 K) và `aggressive`. Quyết định 2 bài nộp cuối ở mục 7.

#### H3 — Nhận dạng trực tuyến từng phòng (P1, cược chính, tuần 2–3)

* **Cơ chế:** lõi Wu/CtrlX dùng tiên nghiệm từ mặt bằng với gain đóng băng (θ không bao giờ học online) và một tích phân dư bị kẹp. Tiên nghiệm khớp trên tòa nhà train lệch có hệ thống ở phòng lớn/nhỏ (Rudra et al.: held-out 0,0082 vs public 0,0182). Khí hậu mới làm lệch thêm.
* **Bằng chứng tích cực:** Shieh & Fu (arXiv:2611.33656): mô hình xám bậc 1 từng phòng + tiên nghiệm mặt bằng + RLS (λ = 0,9995) + hoạch định 2 bước + nghịch đảo thiết bị dạng đóng; bỏ cả tiên nghiệm lẫn RLS tệ hơn 20–42 %, giữ một trong hai thu hồi phần lớn; đội này hiện **#7 LB 0,00863** (sạch, theo tuyên bố). **Bằng chứng tiêu cực cần tôn trọng:** bật RLS tùy chọn của CtrlX thì tệ hơn 0,6 % → tích hợp ngây thơ không đủ.
* **Thiết kế đề xuất (khác biệt so với Shieh & Fu):** 2 trạng thái mỗi phòng (không khí quasi-static + khối nhiệt chậm; khối nhiệt là ẩn, ước lượng bằng Kalman), RLS có **biên vật lý + chuẩn hiệp phương sai bị chặn + quên có điều kiện** (chỉ cập nhật khi kích thích đủ), tiên nghiệm mặt bằng làm *prior* của RLS chứ không làm mô hình. Đo sai số dự báo *trước khi cập nhật* để cấp biên an toàn thích nghi.
* **Thí nghiệm:** E3a độ chính xác dự báo 1/6/12 bước (RMSE) của 3 mô hình (tiên nghiệm đóng băng / RLS 1 trạng thái / RLS 2 trạng thái) trên pool stress, *mở vòng* trên log có sẵn → rẻ, chạy trước. E3b vòng kín trên screen pool.
* **Go:** E3a giảm RMSE 12 bước ≥ 30 % ở phòng lớn & nhỏ; E3b qua cổng (mục 6.4) trên pool H1. **Kill:** E3b không qua cổng sau 2 vòng sửa → giữ lõi cũ, dồn sức vào H4/H9.

#### H4 — Bộ lập lịch phục hồi năng lượng tối thiểu (P1, tuần 3–4)

* **Cơ chế:** với mỗi nhóm AHU, chọn thời điểm bật và quỹ đạo nhiệt độ để mọi phòng đạt dải lúc 06:00 (và sáng thứ Hai / sau ngày lễ) với chi phí gas nhỏ nhất, dùng luật cấp nhiệt khi lạnh, trần công suất 308,15 K, khối nhiệt nhận dạng từ H3. Cùng khung giải luôn mức sàn đêm/cuối tuần (H2).
* **Bằng chứng:** 04–08 h ≈ 41 % hóa đơn tuần Fairbanks; dừng sưởi đêm + phục hồi một phát cho −13,8 % anchor; các cổng late-start của CtrlX mỗi cái chỉ 0,1–0,2 % — nghĩa là phần dễ đã lấy, phần còn lại cần mô hình tốt hơn chứ không cần luật tốt hơn.
* **Ràng buộc thời gian chạy:** không dùng LP mỗi giờ. Giải bằng **bisection trên thời điểm khởi động** + mô phỏng ngược mô hình 2 trạng thái (vài trăm phép nhân ma trận nhỏ, < 1 ms), tính lại mỗi 30–60 phút.
* **Thí nghiệm:** E4a (offline, trên mô hình nhận dạng) so đường cong "khởi động muộn nhất ở trần công suất" với tối ưu số (grid trên thời điểm + mức sàn) → ước lượng headroom trước khi tích hợp. E4b vòng kín.
* **Kill:** E4a cho headroom < 0,5 % trên pool lạnh.

#### H10 — Chống thảm họa đuôi (P1, liên tục)

* Hàm phạt bậc hai không chặn: một phòng bị bỏ rơi ở khí hậu lạ phá cả kịch bản. 5 trạm mới có thể lạnh/nóng/ẩm hơn tập train.
* Cơ chế bảo vệ: phát hiện bão hòa công suất từng phòng → khởi động sớm hơn/không thả; giới hạn tốc độ setback; chế độ an toàn khi sai số mô hình vượt ngưỡng; kiểm tra mọi số đọc thô (OAT của AHU là Kelvin thô, không z-score).
* Kiểm định: pool stress (dải lạnh nhất + trạm ngoài kit) — **cổng: không kịch bản nào tệ hơn nền > 3 %**, min nhiệt độ phòng có người ≥ dải − 1 K.

#### H8 — Kéo nhiệt độ xuống trước giờ đến (P2)

* Khung 04–06 h ≈ 9 % hóa đơn chiller Phoenix; ngoài khung đó thiết bị đã ở sàn. Đánh đổi: bật sớm (lâu hơn, lưu lượng thấp) vs bật muộn (ngắn hơn, quạt ∝ P^1,5). Giải cùng khung H4 với dấu ngược. Kỳ vọng nhỏ, làm sau H4 vì dùng chung mã.

#### H9 — Tham số theo ngữ cảnh (P2)

* CMA-ES toàn cục đã cạn trên CtrlX, nhưng **chưa ai thử tham số là hàm của đặc trưng nhận dạng được** (τ vỏ, UA/diện tích, tỉ lệ công suất/tải thiết kế, thống kê OAT 24 h đầu). Tối đa 4–6 tham số × 3 đặc trưng; CMA-ES trên pool H1, kiểm chứng chéo theo trạm (leave-one-station-out). Kill nếu cải thiện ngoài-trạm < 0,3 %.

---

## 5. Cây thực nghiệm và cổng quyết định

```
A0 hạ tầng (eval song song, registry, pool) ──┬─> H1 hiệu chỉnh LB-proxy ──> [cổng G1: pool chọn xong]
                                              │
B0 nền sạch tái lập (lõi đội / CtrlX-port) ───┴─> H2 sàn {278..none} ──> 2 dòng compliant/aggressive
                                                        │
E3a mô hình mở vòng (RMSE) ──[G3a]──> E3b lõi RLS vòng kín ──[G3b]──┬─> port H14/15 ──> E4b lập lịch phục hồi ──[G4]
                                                                     │                         │
E4a headroom lập lịch (offline) ──[G4a]─────────────────────────────┘                         ├─> H8 pull-down
                                                                                               └─> H9 ngữ cảnh ──> H10 stress ──> đóng băng ứng viên
```

| cổng | điều kiện qua | nếu trượt |
|---|---|---|
| G1 | Spearman(local, LB) ≥ 0,8 trên ≥ 6 controller | dùng tổ hợp theo trạm + báo cáo từng trạm |
| G3a | RLS-2 trạng thái giảm RMSE 12 bước ≥ 30 % ở nhóm phòng lớn & nhỏ | thử RLS 1 trạng thái; nếu vẫn trượt → kill H3 |
| G3b | qua cổng chấp nhận (6.4) trên pool G1 | 1 vòng sửa; trượt lần 2 → giữ lõi cũ |
| G4a | headroom offline ≥ 0,5 % trên pool lạnh | kill H4, dồn H9 |
| G4 | qua cổng chấp nhận | giữ phiên bản luật đơn giản |

---

## 6. Giao thức kiểm định

### 6.1 Các pool

| pool | thành phần | dùng cho | chi phí (Python sim, 1 lõi) |
|---|---|---|---|
| dev30 | 30 kịch bản train | hồi quy, so sánh với tài liệu công khai | ~5,5 CPU-h / controller |
| screen-72 | 12 tòa nhà sinh mới × 6 trạm, chỉ dùng dải *train không dùng* (`tools/make_pool.sh`) | sàng lọc nhanh (7–14 ngày) | ~3–6 CPU-h ở 7 ngày |
| stress | 6 tòa nhà × dải lạnh/nóng nhất + Minneapolis | cổng H10 | ~8 CPU-h |
| ext | trạm ngoài kit từ Meteostat (CC BY 4.0) chuyển sang định dạng `weather/` | H1, mô phỏng "trạm mới" | tùy số trạm |

Quy trình hai tầng: **sàng 7–14 ngày → xác nhận 30 ngày** (7 ngày từng cho kết luận sai: night-lift −0,175 % ở 7 ngày nhưng −0,035 % ở 30 ngày). Không bao giờ so sánh các độ dài khác nhau.

### 6.2 Nhiễu và tính xác định

* Simulator xác định; nhưng khác máy/BLAS lệch tới ~3e-5 tương đối mỗi kịch bản → **mọi so sánh cặp chạy trên cùng máy**, khóa `OMP/OPENBLAS/MKL_NUM_THREADS=1`.
* Nhiễu hỗn loạn (chuyển mạch rời rạc): ước lượng sàn nhiễu bằng "null arm" (nhiễu 0,01 Pa) trên 10 kịch bản ngay tuần đầu.
* Seed occupancy: xác nhận lần cuối với ≥ 2 seed khác (ban tổ chức sẽ chạy lại với seed khác).

### 6.3 Thống kê (`tools/paired_eval.py`)

Đọc thẳng cây kết quả của `smart_buildings.evaluate`: điểm, Δ từng kịch bản, thắng/hòa/thua, CI bootstrap 95 % của Δ trung bình, sign test, Δ theo trạm, phân rã comfort/energy/carbon, phán quyết cổng.

### 6.4 Cổng chấp nhận một thay đổi

1. CI 95 % của Δ tương đối < 0 **và** Δ điểm ≤ −0,3 % trên pool H1 (30 ngày);
2. không trạm nào tệ hơn > 1 %; không kịch bản stress nào tệ hơn > 3 %;
3. comfort không tăng > 0,05 % điểm; min nhiệt độ phòng có người ≥ dải − 1 K;
4. thời gian policy ≤ 10 ms/bước (đo trên tòa nhà lớn nhất), không đọc file/biến toàn cục giữa kịch bản;
5. tuân thủ luật: không định danh tòa nhà/trạm, không seed, không trạng thái chéo kịch bản, numpy/scipy trong image Kaggle.

### 6.5 Ngân sách thời gian chạy

Simulator tốn 0,04–0,13 s/bước (5,4–5,7 CPU-h cho 30 kịch bản); một lượt LB của CtrlX ~6 h. Với trần 9 h, policy còn ~30–40 ms/bước *tối đa* → đặt mục tiêu ≤ 10 ms. Đo ngay từ tuần 1 bằng notebook nộp thử.

---

## 7. Lịch đến 15/01/2027 và chiến lược nộp

| tuần | mục tiêu | đầu ra | nộp LB (≤ 5/ngày, dùng 1–2) |
|---|---|---|---|
| T1 08–14/12 | A0 hạ tầng, B0 nền tái lập, H1 dữ liệu hiệu chỉnh, H2 sàn, sàn nhiễu | pool + bảng hiệu chỉnh + 2 dòng compliant/aggressive | nền + 268 K (điểm hiệu chỉnh) |
| T2 15–21/12 | E3a (mở vòng), E4a (headroom), khung lõi RLS | quyết định G3a, G4a | — |
| T3 22–28/12 | E3b vòng kín, port H14/15 | quyết định G3b | 1–2 ứng viên lõi mới |
| T4 29/12–04/01 | E4b lập lịch phục hồi, H8; **03/01: hạn đăng ký & ghép đội** | quyết định G4; quyết định ghép đội | 2–3 ứng viên |
| T5 05–11/01 | H9 ngữ cảnh, H10 stress, đo thời gian chạy, seed khác | 2 ứng viên đóng băng | 3–4 |
| 12–15/01 | đệm, viết bài báo, chọn 2 bài cuối | nộp | — |

**Hai bài nộp cuối (phòng hộ luật):**
* Nếu ban tổ chức cho phép sàn thấp: (1) bản điểm cao nhất trên pool H1; (2) bản bền nhất trên pool stress (margin/lead rộng hơn) — cả hai dùng sàn tối ưu.
* Nếu cấm hoặc im lặng đến 10/01: cả hai đều tuân thủ (≥ 277 K) — một bản bảo thủ (margin rộng hơn), một bản điểm cao nhất trên pool H1. Lý do: ban tổ chức chạy lại top end-to-end; một bài bị loại có thể kéo cả đội ra khỏi top.
* Không bao giờ chọn bài cuối theo public LB đơn thuần (chỉ 10 kịch bản; cả cụm dẫn đầu chênh 0,6 %).

---

## 8. Danh sách KHÔNG làm (và vì sao)

| hướng | lý do | nguồn |
|---|---|---|
| Suy luận hiện diện thụ động / thả phòng | E0: ngẫu nhiên; audit: AUC 0,63, thua 30/30 | mục 3; penalty-audit |
| Dự báo / tra cứu thời tiết | VOI +0,01 %; rủi ro luật 764628 | CtrlX `voi_oracle.md` |
| Mang mô hình/occupancy giữa kịch bản | +1,5 % tệ hơn; rủi ro luật 763184 | penalty-audit |
| Seed occupancy | bị coi là exploit, sẽ bị vô hiệu khi chạy lại | 752678 |
| Bơm bồn nước / "tank hold" | lợi ích chỉ tồn tại trên cây cũ; R2: ±0,08 % | penalty-audit, CtrlX |
| Dịch tải theo giá điện | chênh giờ ≤ 6–9 % trong điểm, gas còn ngược chiều | mục 2 |
| RL end-to-end cho công tắc rời rạc, per-zone critic, GAT | sụp đổ Fairbanks 0,026→0,56; không cải thiện | khảo sát §3.2 |
| MPC/LP mỗi giờ trong notebook | 2,8 s/lần → vượt 9 h | CtrlX `opt_gap.md` §9 |
| Chỉnh gas_cost_ratio, trọng số comfort trong bộ tối ưu | thay đổi ≤ 0,001 % | penalty-audit |

---

## 9. Hướng dài hạn (sau 15/01 và track bài báo)

1. **Bài báo Round 2 (giải bài báo $10k, nhiều track):** "Cái gì quan sát được và cái gì không trong Smart Buildings Challenge": (i) bất khả quan sát của hiện diện từng phòng (E0 + phân tích tại sao thả xác suất vô ích), (ii) luật cấp nhiệt khi lạnh và bộ lập lịch phục hồi tối thiểu, (iii) phương pháp kiểm định dự báo được LB trên trạm mới. Có giá trị kể cả khi LB không thắng.
2. **Mô hình nền tảng thực thụ:** (a) *amortized system ID*: mạng đọc `zone_map` + 24 h đầu → prior cho RLS, huấn luyện trên hàng nghìn tòa nhà sinh ngẫu nhiên; (b) *chưng cất*: bộ điều khiển vật lý làm chuyên gia → chính sách GNN (cấu trúc Plant–AHU–Zone) + flow matching (hướng FlowHVAC), tinh chỉnh bằng gradient qua bản sao khả vi (twin của CtrlX đã chính xác ở chiều thuận, adjoint chưa) hoặc PPO-Lagrangian; (c) in-context RL kiểu HVAC-DPT cho phần nhận dạng.
3. **Ra ngoài sbsim:** kiểm chứng chéo trên BOPTEST và EnergyPlus (Building2Building); bổ sung tải ẩm (sbsim chỉ có nhiệt hiện), lỗi cảm biến, ràng buộc chu kỳ thiết bị — điều kiện cần cho thử nghiệm trên 3 tòa nhà thật mà ban tổ chức hứa.
4. **Active sensing (H12):** nếu nhiễu nhiệt độ dưới hành động đóng băng ≤ 0,02 K/bước, một chính sách "dò có chủ đích" vài phút mỗi chiều có thể làm hiện diện quan sát được — câu hỏi khoa học đáng giá cho real-world (cảm biến CO₂/PIR rẻ hơn ngoài đời).

---

## 10. Rủi ro và phương án

| rủi ro | xác suất | tác động | giảm thiểu |
|---|---|---|---|
| Đội chưa Join khi Kaggle đang chặn | ? | mất tư cách LB | kiểm tra ngay; nếu chưa: comment 764882 + liên hệ host; track bài báo vẫn mở qua OpenReview |
| Phán quyết cấm sàn thấp sau khi nộp | TB | mất 1,4–2,8 % hoặc bị loại | 2 dòng code; bài cuối tuân thủ nếu chưa có phán quyết |
| H3 không qua cổng | TB | mất cược chính | G3a rẻ và sớm (tuần 2); phương án B: H4 trên lõi cũ |
| Quá khớp public LB | cao nếu không kỷ luật | rơi hạng private | quyết định bằng pool H1, ghi dự đoán trước mỗi lần nộp |
| Vượt 9 h | thấp–TB | bài nộp lỗi | đo ms/bước mỗi ứng viên; trần 10 ms |
| Trạm mới cực đoan | TB | thảm họa đuôi | H10, pool stress, chế độ an toàn |
| Hạn bị gia hạn | cao | thêm thời gian | dùng cho H9/H13 và bài báo, không nới kỷ luật |

---

## 11. Ánh xạ trạng thái của đội vào kế hoạch (điền khi có quyền repo)

Khi repo `DatHoang-git/kaggle-smart-building-comp` truy cập được, cần điền:

* điểm LB và cấu hình của bài nộp tốt nhất hiện tại → làm nền B0;
* lõi đang dùng (Wu/CtrlX, Penguin SmoothRefinedRecovery, causal-adaptive, Residual PPO, tự viết?) → quyết định port hay viết lại cho H3;
* các thực nghiệm đã chạy và kết quả → đưa vào `experiments.yaml` với trạng thái `done` để không lặp;
* hạ tầng sẵn có (máy, Kaggle kernels, C step) → điều chỉnh chi phí trong mục 6.1.

---

## 12. Nguồn

* Kaggle: [Overview](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview), [Leaderboard](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/leaderboard), thread [761628](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/761628) (Updates R2), [763184](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/763184) (state giữa kịch bản, số liệu oracle), [765646](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/765646) (sàn chống đông), [764628](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/764628) (tra cứu thời tiết), [764882](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/764882) (Join bị chặn), [765147](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/765147) (Shieh & Fu), [762743](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/762743) (giải phẫu reward).
* Mã/tài liệu: [starter-kit](https://github.com/smart-buildings-2026/starter-kit) (`1fb7560`); [MorS1337/sb26-stop-heating](https://github.com/MorS1337/sb26-stop-heating) (CtrlX, Apache-2.0: `docs/energy_flow.md`, `opt_gap.md`, `control_gap.md`, `cool_gap.md`, `voi_oracle.md`, `exact_opt.md`, `ctrlx_experiments.md`); [AhmadArchaic/smart-buildings-penalty-audit](https://github.com/AhmadArchaic/smart-buildings-penalty-audit) (MIT: CSV kết quả R2).
* Bài báo: Shieh & Fu, arXiv:2611.33656; Chen et al., arXiv:2611.33946; Rudra et al., arXiv:2611.35718; Li & Zhang, arXiv:2606.01665; và các nguồn trong bản khảo sát của đội.
* Lưu ý: mã của hai repo bên thứ ba chỉ được *đọc*, không chạy trong phiên này; mọi số liệu mới (E0, bảng tỷ giá) do mã của kế hoạch này chạy trên starter-kit chính thức.
