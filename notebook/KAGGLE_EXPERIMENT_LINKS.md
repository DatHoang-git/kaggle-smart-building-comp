# Danh sách Kaggle Notebooks Thực nghiệm & Nộp bài (Tối giản cho Người chấm)

Tất cả các đường link dưới đây tương ứng trực tiếp với các bảng kết quả trong báo cáo **NeurIPS 2026 Smart Buildings Challenge (Round 2)**.

> **Lưu ý khi mở Public:** Toàn bộ các kernel dưới đây hiện đang cấu hình `is_private: true` trong metadata cục bộ. Để mở public mà **không làm mất output đã chạy 3-6 giờ trên Kaggle**, vui lòng mở từng link -> chọn **Share** -> **Public** (không dùng `kaggle kernels push` vì lệnh đó sẽ chạy lại từ đầu). Lưu ý có 3 kernel cốt lõi thuộc tài khoản đồng đội `dusk0068`.

---

## 1. Nhóm Cốt lõi (Core - Ưu tiên mở Public & gửi người chấm)

| # | Vai trò trong Báo cáo | Kết quả chính | Tài khoản | Link Kaggle |
| :- | :--- | :--- | :--- | :--- |
| 1 | **Best Submission (`Sub #3 v3`, 0 CMA-ES)** | **`0.00920` Public LB** (`-3.46%` vs `nmindui_orig`, `-2.75%` vs CMA-ES) | `dathoang2006` | https://www.kaggle.com/code/dathoang2006/sb-sub-dirb-v3-final |
| 2 | **Clean Intermediate Submission (`Sub #2 Clean`)** | **`0.00941` Public LB** (Trụ 1 + Trụ 2 + H1/H2/H3, 0 L3a, 0 CMA-ES) | `dathoang2006` | https://www.kaggle.com/code/dathoang2006/sb-sub-dirb-v2-clean |
| 3 | **OOD-12 Chính (`v3 Combo`, 12 tòa nhà ẩn)** | **`0.02476`** (`-5.50%` vs gốc, `-5.96%` vs CMA-ES, `12/12` thắng, `p=0.0005`) | `dathoang2006` | https://www.kaggle.com/code/dathoang2006/sb-nb11d-dirb-v3-ood12-combo |
| 4 | **OOD-12 Nền & Sàn nhiễu A0 (`Base + Noise`)** | Mốc đối chứng `nmindui_orig`, `alifeofavibecoder` & sàn nhiễu $\sigma_{A0}$ | `dathoang2006` | https://www.kaggle.com/code/dathoang2006/sb-nb6a-phase-a-ood12-base-noise |
| 5 | **Stress-6 (21-78 phòng) & 3-Seed Occupancy** | **`0.01530`** (`-2.96%` vs `nmindui_orig`, thắng `5/6` tòa nhà, 1 tòa Phoenix nhỏ thua `+3.20%`; thắng `6/6` vs CMA-ES `-4.81%`) & **`0.01683`** (`9/9` thắng `-3.19%`, `P=99.94%`, `R=40.18%`) | `dathoang2006` | https://www.kaggle.com/code/dathoang2006/sb-nb12a-dirb-v3-stress6-occ3seed |
| 6 | **3-Seed High-Pass Decoupled Occupancy (`L2-Inv`)** | Kiểm chứng bộ lọc thông cao tách rời `m2_slow` ($\alpha = 0.80$, `SNR = 21.97`) | `dusk0068` | https://www.kaggle.com/code/dusk0068/sb-nb11c-dirb-v3-occ3seed-hp |
| 7 | **Track 2 Tuân thủ sàn $\ge 277.15\text{ K}$** | **`0.01540`** (`-0.92%` so với `nmindui_orig` chạy tự do) | `dusk0068` | https://www.kaggle.com/code/dusk0068/sb-nb12b-dirb-v3-track2-277 |
| 8 | **Ablation Hợp nhất Trụ 1-2-3 (`NB4`)** | Bảng Ablation 8 hàng chuẩn hóa & phát hiện Saturation Metric Trap | `dathoang2006` | https://www.kaggle.com/code/dathoang2006/sb-nb4-pillar3-unified-ablation |

> **Bản code sạch để đọc nhanh:** File cục bộ [nb_sub_dirb_v3_final_clean.ipynb](file:///mnt/lamviec/PROJECTS/ML/notebook/nb_sub_dirb_v3_final_clean.ipynb) tương đương **100% bit-exact** với kernel #1 (`sb-sub-dirb-v3-final`), nhưng đã rút gọn từ 3,455 dòng xuống 1,358 dòng và bổ sung comment công thức rõ ràng theo từng cell.

---

## 2. Nhóm Phụ lục (Audit Trail - Chỉ cần mở nếu người chấm kiểm toán sâu)

- **Direction B v3 Screening (`NB4-6` + `0502` Canary):**
  - https://www.kaggle.com/code/dathoang2006/sb-nb11a-dirb-v3-screen-p1
  - https://www.kaggle.com/code/dathoang2006/sb-nb11a-dirb-v3-screen-p2
  - https://www.kaggle.com/code/dathoang2006/sb-nb11b-dirb-v3-ood12-l3a
- **Direction B Wave 0-2 (Cổng loại bỏ `L1a`, `L2b 7K`, `L3a_v2`, kiểm chứng `Sub #2 Clean`):**
  - https://www.kaggle.com/code/dathoang2006/sb-nb7-dirb-wave0-probes
  - https://www.kaggle.com/code/dathoang2006/sb-nb8a-dirb-wave1-screen-nb4-6
  - https://www.kaggle.com/code/dathoang2006/sb-nb8b-dirb-wave1-canary-occ3seed
  - https://www.kaggle.com/code/dathoang2006/sb-nb8c-dirb-l3a-v3-screen
  - https://www.kaggle.com/code/dathoang2006/sb-nb9b-dirb-clean-ood12
  - https://www.kaggle.com/code/dathoang2006/sb-nb9c-dirb-core-ood12
  - https://www.kaggle.com/code/dathoang2006/sb-nb10a-dirb-final-gates-p1
  - https://www.kaggle.com/code/dusk0068/sb-nb10a-dirb-final-gates-p2
- **Phase A & NB3 (Khảo sát BMA vs Regime, Coupling Trụ 2):**
  - https://www.kaggle.com/code/dathoang2006/sb-nb3-pillar1-pillar2-closedloop
  - https://www.kaggle.com/code/dathoang2006/sb-nb5a-phase-a-ablation-nb4-6
  - https://www.kaggle.com/code/dathoang2006/sb-nb5b-phase-a-coupling-p2
  - https://www.kaggle.com/code/dathoang2006/sb-nb6b-phase-a-ood12-bma-vs-regime
  - https://www.kaggle.com/code/dathoang2006/sb-nb6c-phase-a-ood12-combo-controls
  - https://www.kaggle.com/code/dathoang2006/sb-nb6d-phase-a-ood12-static50-floor277
