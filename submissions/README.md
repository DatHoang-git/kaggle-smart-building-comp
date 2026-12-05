# Cell nộp

Mỗi file là **một cell** tự chứa (đã nhúng `causal_base` + `sb_knobs` + tham số), để dán vào một notebook Kaggle mới: gắn cuộc thi, tắt Internet, Save & Run All, rồi Submit đúng phiên bản đó.

| File | Nội dung | Tham số |
|---|---|---|
| `submission_cell.py` | v6 | `PARAMS = {}` (mặc định) |
| `submission_cell_et9.py` | v6 với `early_thresh=9` | `{'early_thresh': 9.0}` |
| `submission_cell_v16.py` | v6 + lớp residual ES (θ nhúng, 91 số) | xem nhánh 02 |

Điểm public: v6 = 0.00994 (tốt nhất), V16 = 0.00998. Tạo cell mới: `python build_submission.py --params '{"early_thresh": 9.0}' --out cell.py` (trong thư mục làm việc phẳng).
