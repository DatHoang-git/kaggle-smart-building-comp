# Notebook

- `sb_knobs_experiments.ipynb`: notebook thí nghiệm gốc để chạy trên Kaggle (**không phải bản nộp**). Cell 1 kiểm tra môi trường, các cell `%writefile` ghi `causal_base.py`, `sb_knobs.py`, `run_sweep.py`, `build_submission.py`, rồi cell 3 chạy sweep (`PRESETS`), cell 4 in bảng so sánh. Notebook có chứa mã nguồn đầy đủ nên có thể tự chạy mà không cần clone repo.
- `nb1_b0_h2_nmindui_ablation.ipynb`: notebook Kaggle CPU tự chứa cho **B0 + H2 + kiểm chứng H5** (so cặp `v6` vs `nmindui` qua các mức sàn `277 K / 274 K / 268 K / no_floor`, kiểm chứng `OCC_ENABLED`, tự xuất `submit_best_compliant.py` & `submit_best_aggressive.py` và tích hợp sẵn Cell `SmartBuildingsInferenceServer` ở cuối để infer/submit trực tiếp trên Kaggle).
- `nb2_g3a_g4a_openloop_gates.ipynb`: notebook Kaggle CPU tự chứa cho **cổng mở vòng G3a (H3: RLS 2-trạng thái + Kalman) & G4a (H4: lập lịch phục hồi tối thiểu năng lượng)** trong 1 lượt rollout ghi log duy nhất + đánh giá offline, kèm Cell `SmartBuildingsInferenceServer` ở cuối (tự bỏ qua phần offline khi `KAGGLE_IS_COMPETITION_RERUN` bật).
- `ml-finale.ipynb`: bản nộp infer 1-cell mẫu (`V27a_h2_strict`, sàn cuối tuần `268 K`, `occ_strict=True`).
- `nb3_pillar1_pillar2_closedloop.ipynb`: notebook Kaggle CPU tự chứa cho **Trụ 1 (`E3b` Scale-Adaptive 2-State RLS + Kalman & Online BMA vòng kín)** và **Trụ 2 (`H5` kiểm chứng 30 ngày x 3 seed occupancy độc lập + SNR phần dư Kalman + precision/recall thực tế)**.
- `nb4_pillar3_unified_ablation.ipynb`: notebook Kaggle CPU tự chứa cho **Trụ 3 (`E4b` bộ lập lịch phục hồi năng lượng tối thiểu theo nhóm AHU có cache `< 1 ms/bước` và hàm mục tiêu đủ comfort)**, kiểm chứng tách biệt `nmindui + P3` và nhánh tuân thủ `>= 277 K`, đồng thời xuất **Bảng Ablation 8 hàng chuẩn hóa OOD** (`csv/json/LaTeX`).
- `kaggle_push/{nb3,nb4}/kernel-metadata.json`: cấu hình metadata để đẩy và chạy tự động `NB3`/`NB4` qua Kaggle CLI (`kaggle kernels push`).

Các notebook Kaggle khác (kết quả chạy thật) giữ ở phía Kaggle của nhóm; thêm vào thư mục này nếu cần.
