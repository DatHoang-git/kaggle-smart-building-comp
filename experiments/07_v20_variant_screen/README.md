# 07 — V20: sàng 30 kịch bản cho các biến thể nhỏ (CHƯA CÓ KẾT QUẢ)

## Động lực
Các thí nghiệm trên chỉ dùng vài kịch bản; các đòn bẩy nhỏ (dưới ~1%) cần số kịch bản nhiều hơn mới phân biệt được với nhiễu. V20 chạy v6 và các biến thể trên **cả 30 kịch bản train** với cửa sổ ngắn, rồi tự đưa ra phán quyết so cặp.

## Cấu hình (`v20_cell.py`, một cell Kaggle; `v20_worker.py` là tiến trình con)
- Biến thể: V0 (v6), `wt350` (`water_target=350`), `zone` (ZonePolicy `zs_mass=10`, `zs_max=6`), `zone_wt350`, `thresh9` (`early_thresh=9`), `lead0` (`arrival_lead=0`), `margin05`, `setback05`, `gas45` (`gas_weight=0.45`); phụ: `lead05`, `lead10`, `setback10`, `prestart05`, `prestart15`, `early3`.
- Mặc định: 2880 bước/kịch bản (10 ngày đầu tháng 1 → thiên về mùa sưởi), giới hạn thời gian 4 giờ (V0 + `wt350` + `zone` + `zone_wt350` + `thresh9` + `lead0`, khoảng 180 lần chạy ≈ 3.6 giờ ở 4 nhân).
- Biến môi trường: `V20_SMOKE`, `V20_FULL`, `V20_STEPS`, `V20_OUT`, `V20_WORKERS`, `V20_MAX_HOURS`, `V20_VARIANTS`, `V20_SCENARIOS`, `V20_REPORT_ONLY`.
- Đầu ra: `summary.csv`, `paired_pct.csv`, `results_long.csv`, `summary.json`.
- Quy tắc định trước: **ACCEPT** nếu ≥ 20/30 kịch bản thắng, trung bình ≤ −0.3% và không kịch bản nào tệ hơn +2%; **REJECT** nếu < 12/30 thắng hoặc trung bình ≥ 0; thiếu dữ liệu (< 15 kịch bản xong) thì "CHUA DU DU LIEU".
- Mới kiểm tra khói (V0 bit-exact hash be02a6bd…); chưa chạy đủ.

## Kết quả
Chưa có. Kỳ vọng thực tế (dựa trên các nhánh trên): đa số biến thể bị REJECT; có thể một biến thể được 0.3–0.5%.

## Hành động tiếp theo
Chạy `v20_cell.py` trên Kaggle (CPU), gửi lại `summary.csv` + `paired_pct.csv`. Nếu có biến thể ACCEPT thì gộp thành cell nộp mới (`build_submission.py` + 30 ngày xác nhận).
