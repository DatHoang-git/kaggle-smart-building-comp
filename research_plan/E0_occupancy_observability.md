# E0 — Vị trí người dùng từng phòng có quan sát được không, khi đã biết *thời điểm* rời đi?

*Chạy ngày 07/12/2026 trên starter-kit R2 (commit `1fb7560`, đã có PR #2/#3/#5), simulator Python chính thức, không dùng mã của bên thứ ba.*

## Câu hỏi

Oracle biết số người từng phòng đáng giá **−5,3 %** (thả phòng trống buổi chiều) đến **−6,5 %** (biết cả ngày) điểm của CtrlX ([penalty-audit](https://github.com/AhmadArchaic/smart-buildings-penalty-audit)). Đó là đòn bẩy lớn nhất còn lại *nếu* ước lượng được. Bài audit công khai dùng đặc trưng không đồng bộ sự kiện (nhiệt độ, damper, residual ARX) và chỉ đạt AUC ≈ 0,63; luật thả phòng dựa trên đó thua ở 30/30 kịch bản.

Giả thuyết E0 (mạnh hơn audit): tổng số người `num_occupants` được quan sát **chính xác từng bước**, nên *thời điểm* mỗi lần rời đi là biết trước; chỉ *phòng nào* là ẩn. Một bộ lọc khớp (matched filter) đồng bộ theo sự kiện + bài toán gán có ràng buộc (mỗi phòng ≤ 2 người, mọi người về trước 19:00) có thể tách được tín hiệu 70 W mà đặc trưng không đồng bộ bỏ lỡ.

## Thiết lập

* Bộ điều khiển dò (`tools/probe_policy.py`): PI từng phòng trên van reheat và damper (damper mở thêm khi van bão hoà), giữ phòng ở 294,6 K (sưởi) / 296,4 K (làm mát); AHU chạy suốt giờ comfort (và từ 02:30 khi ngoài trời < 12 °C), áp suất tĩnh 700 Pa, recirc 0,7. Mục đích duy nhất: vòng kín ổn định để 70 W hiện ra trong *nỗ lực điều khiển* (van reheat / damper) của chính phòng đó.
* Ghi log (`tools/run_probe.py`): quan sát + sự thật từng phòng đọc từ cache của mô hình occupancy **sau** mỗi bước (không làm lệch chuỗi ngẫu nhiên; chỉ dùng để chấm).
* Kịch bản, 7 ngày (2016 bước): `building_train_1/phoenix_5`, `building_train_8/singapore_7`, `building_train_1/atlanta_2`, `building_train_1/fairbanks_1`.
* Bộ điều khiển dò giữ được dải comfort ở ba kịch bản làm mát/ôn hoà (4,6–8,9 % zone-step có người nằm ngoài dải), nên đây là vòng kín hợp lệ để đọc dấu vết. Phát hiện phụ có ích: `num_occupants` trong quan sát là **số người thô** (không chuẩn hoá) và **trễ đúng 1 bước** so với occupancy của khoảng thời gian vừa mô phỏng (tương quan 1,0000 ở độ trễ 1).

## Ba bộ ước lượng (chỉ dùng quan sát)

1. **Matched filter theo sự kiện** (`tools/e0_detect.py`): tại mỗi lần rời đi, z-score của (sụt nhiệt độ + thay đổi nỗ lực) trong W bước sau so với B bước trước; xếp hạng phòng.
2. **Gán có ràng buộc** (`tools/e0_detect.py`): gán toàn bộ các lần rời đi của một buổi chiều cho phòng bằng linear assignment (mỗi phòng nhân bản 2 lần).
3. **Trôi nỗ lực tích luỹ, khử common-mode theo AHU** (`tools/e0_effort.py`): nỗ lực hiện tại − nỗ lực lúc 13:00, trừ trung vị của nhóm AHU; AUC "phòng trống" *trong cùng một bước* trên các phòng có người lúc 13:00 (đúng quyết định thả phòng).

## Kết quả

| kịch bản | sự kiện rời đi đơn | top-1 matched filter (W=4) | ngẫu nhiên | gán đúng (W=4) | AUC phòng trống (trong bước) | d′ damper | d′ nhiệt độ | zone-step có người ngoài dải |
|---|---|---|---|---|---|---|---|---|
| phoenix_5 (làm mát) | 116 | 0,034 | 0,056 | 0,101 | 0,587 | −0,26 | +0,21 | 8,9 % |
| singapore_7 (làm mát) | 120 | 0,033 | 0,069 | 0,087 | 0,529 | −0,05 | −0,09 | 4,6 % |
| atlanta_2 (ôn hoà) | 116 | 0,034 | 0,056 | 0,058 | 0,545 | −2,22† | −0,07 | 7,9 % |
| fairbanks_1 (sưởi)\* | 98 | 0,031 | 0,055 | 0,069 | 0,479 | −0,98 | −0,32 | 61,7 % |

† d′ lớn ở Atlanta là ảo do đuôi nặng: damper chỉ phản ứng ở 10 % sự kiện (khi phòng đã sát ngưỡng làm mát), trung vị phản ứng bằng 0, nên không dùng được để xếp hạng từng sự kiện.

\* Ở Fairbanks bộ điều khiển dò không giữ được dải comfort (62 % zone-step dưới 294 K vì giới hạn công suất), nên dòng này chỉ mang tính tham khảo; audit công khai với CtrlX cho AUC tốt nhất 0,58 ở Fairbanks.

Dao động nhiệt độ từng bước của vòng kín là 0,25–0,33 K, trong khi dấu vết của một người là ~0,06–0,07 K (khớp con số 0,07 K của audit). Với ~35–40 phòng và d′ ≈ 0,2–0,5 mỗi sự kiện, xếp hạng đúng phòng đòi d′ ≳ 3.

## Kết luận và quyết định

* **Đồng bộ theo sự kiện không cứu được bài toán.** Ba bộ ước lượng độc lập đều ở mức ngẫu nhiên hoặc dưới (top-1 0,03 so với 0,056–0,069) hoặc gần ngẫu nhiên (gán đúng 0,06–0,10; AUC 0,48–0,59) — thậm chí thấp hơn đặc trưng của audit. Hai nguồn bằng chứng độc lập giờ cùng chỉ một hướng.
* Thêm một lý do cấu trúc: regret comfort là *trung bình trên những người đang có mặt*, nên thả nhầm một phòng còn người lúc cuối ngày đắt gấp bậc độ lớn khoản tiết kiệm. Luật thả cần độ chính xác gần tuyệt đối, AUC 0,6 không đủ.
* Không có thông tin từng phòng thì không có "thả xác suất": các phòng có thể hoán đổi cho nhau, nên thả ngẫu nhiên x % phòng tốn x % chi phí comfort đổi lấy x % tiết kiệm — đúng bằng đánh đổi dịch mép dải đồng loạt, vốn đã được tối ưu.
* **Quyết định: KILL H5 (suy luận hiện diện thụ động) cho leaderboard.** Giữ một nhánh nghiên cứu nhỏ "active sensing" (H12) cho bài báo: chỉ mở lại nếu đo được nhiễu nhiệt độ phòng dưới hành động *đóng băng* nhỏ hơn ~0,02 K/bước.

## Tái lập

```bash
cd starter-kit && source .venv/bin/activate   # Python 3.12, numba 0.60
python ../tools/run_probe.py building_train_1/phoenix_5 2016 runs/e0/phoenix_5.npz
python ../tools/e0_effort.py runs/e0/*.npz
python ../tools/e0_detect.py runs/e0/*.npz
python ../tools/e0_eta.py   runs/e0/*.npz
```
Mỗi kịch bản 7 ngày mất ~1–2 phút CPU.
