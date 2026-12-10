# Kết Quả Thực Nghiệm Hướng A (Phase A — Online BMA v2 & Decoupled Dual-Observer)

**Ngày hoàn tất:** 10/12/2026 | **Tổng thực nghiệm hoàn tất:** 198 / 198 episodes x 30 ngày (`8,640` bước/ep) trên 5 kernel độc lập (0 lỗi, 0 timeout, 100% trùng khớp `ood12_manifest.json` SHA-256 giữa `nb6a`/`nb6b`/`nb6c`) + **LB Sub #1 (`bma_v2_fixed`)**.
- **Lưu trữ thô:** [`research_plan/results/phase_a/`](../research_plan/results/phase_a/)
- **Còn 1 kernel cuối đang đẩy chạy:** `nb6d_phase_a` (18 eps: `static_50_50` x 12 + 6 tòa lạnh `bma_v2_floor277`, ~3.2–4.0h).

---

## 1. Phát Hiện Khoa Học Nổi Bật Nhất (Headline Results)

1. **Offline Black-Box Calibration (`alifeofavibecoder` CMA-ES, `0.00946` Public LB) sụp đổ trên 12 tòa nhà chưa từng thấy (`OOD-12`):**
   - Trên 6 kịch bản `NB4-6` (tòa nhà train): `alifeofavibecoder` thắng `nmindui_orig` **`-0.72%`** (`0.01543` vs `0.01555`) — khớp sát sao với mức `-0.73%` trên Public LB (`0.00946` vs `0.00953`).
   - Trên **`OOD-12`** (12 tòa nhà sinh mới hoàn toàn, 0 trùng `building_train_*`, phủ đủ 6 khí hậu x 2 tòa, $22 \le n_z \le 64$): `alifeofavibecoder` **lỗ ngược `+0.49%`** (`0.02633` vs `0.02620`, `7W/0T/5L`, tòa tệ nhất **`+5.42%`**) do **bùng nổ phạt tiện nghi `+2.64%`** trên cả 12/12 tòa (`+1.37%` đến `+4.82%`). Đây là bằng chứng định lượng trực tiếp cho **OOD overfitting** của 23 hằng số CMA-ES (`BASE_MARGIN=0`, giảm nửa `MARGIN_SIGMA`, khóa tiền sưởi 44.75 phút).
2. **Online Structural Adaptation (`bma_v2_fixed`, 0 CMA-ES) thắng #1 tổng thể trên `OOD-12` (`-0.77%`, gấp >2x đối chứng tĩnh):**
   - `03_bma_v2_fixed` đạt **`0.02600`** (**`-0.77%`** vs `nmindui_orig`, **`-1.25%`** vs `alifeofavibecoder`, `9W/0T/3L`), cắt giảm phạt tiện nghi **`-0.94%`**.
   - **Thắng gấp >2x đối chứng trọng số hình học tĩnh (`06_static_scaleprior`: `-0.35%`, `0.02611`).** Nguyên nhân cơ chế được chứng minh trực tiếp qua RMSE 1 bước trên `OOD-12`:
     - Toàn cục: `M2 = 0.0293 K`, `M3 = 0.0323 K` $\rightarrow$ **`BMA eff = 0.0233 K`** (`-20.5%` so với `M2`, `-27.9%` so với `M3`).
     - Phòng nhỏ (33% nhỏ nhất): `M2 = 0.0395 K`, `M3 = 0.0482 K` $\rightarrow$ **`BMA eff = 0.0337 K`**.
     - Phòng lớn (33% lớn nhất): `M2 = 0.0183 K`, `M3 = 0.0156 K` $\rightarrow$ **`BMA eff = 0.0122 K`** (`-33.3%` so với `M2`).
     - Vì vỏ tòa nhà `OOD-12` có thông số vật lý mới ($U \in [1.04, 1.99]$, $C \in [0.38, 1.90]$), `M3` thậm chí vượt `M2` trên phòng lớn; công thức tĩnh `static_scaleprior` ép cứng $w_{3,\text{large}} = 0.21$, còn **Online Prequential BMA** tự nâng $w_{3,\text{large}} \to 0.39$, nhân đôi lợi ích vòng kín.
3. **Tính Cộng Tính Có Ý Nghĩa Thống Kê (`RegimeHBD + BMA_v2 + Decoupled m2_slow` thắng `alifeofavibecoder` 10/12 tòa, `p = 0.0386`):**
   - Khi ghép kiến trúc của nhóm lên trên `alifeofavibecoder`: **`05_regime_plus_bma_v2_m2slow`** đánh bại `04_alifeofavibecoder` với **`10W/0T/2L`**, **`dScore = -0.84%`** (`meanRel = -0.71%`), **`95% CI = [-1.53%, -0.21%]`** (âm chặt), **`p_sign = 0.0386`**, **`dComf = -1.04%`**, độ chính xác nhả phòng **`100.0%`**, cứu `alifeofavibecoder` từ `+0.49%` về **`-0.35%`** trên `OOD-12`!
   - Đây là ứng viên số 1 cho **LB Sub #2** để thách thức mốc **`0.00946`** của Public LB.
4. **Chứng minh dứt điểm State-Absorption trên Ma trận Khớp nối 6 nhánh Đa-Seed (`NB5b`, 3 seed độc lập):**
   - `Coupled M3->M3`: **`0W/0T/9L` (`p = 0.0039`)**, `+0.28%`, SNR sụt một nửa **`14.24 -> 6.60`** (`-54%`), recall buổi chiều sụt **`26.7% -> 11.2%`**.
   - **`Coupled BMA->BMA`** (nhánh đối chứng mới quyết định): trên tòa train bị **State-Absorption bán phần** (SNR sụt **`16.04 -> 10.89`** `-32%`, recall sụt `26.2% -> 22.0%`); trên tòa OOD chưa từng thấy (`building_0604/minneapolis_1`, 3 seed) bị **vỡ độ chính xác xuống `80.4%` (`19.6%` false-release)** và thua `Decoupled BMA->M2` **`-0.16%`** (`dComf -0.17%`).
   - `Decoupled BMA->M2`: phục hồi SNR lên **`16.04`**, precision **`99.7%`**, recall **`26.2%`**.
5. **Đo được Sàn Nhiễu Chuyển Mạch `A0 (+0.01 Pa)` trên `OOD-12`:**
   - Trên **10/12** tòa: `|delta| <= 0.013%` (**median = `+0.0002%`**).
   - Trên **2/12** tòa nhạy chuyển mạch (`building_0715/singapore_7`: `-0.589%`, `building_0717/minneapolis_1`: `+0.908%`): nhiễu `0.01 Pa` gây rẽ nhánh rời rạc, kéo `std(A0) = 0.325%`, `max|rel| = 0.908%`.
   - Cả hai mức giảm chính trên `OOD-12` (`bma_v2_fixed` `-0.77%` và `Regime+BMA` vs `RegimeHBD` `-0.84%`, `|dScore|/std_A0 = 2.58 > 2`, `p = 0.0386`) đều **vượt rõ sàn nhiễu `A0`**.
6. **Public LB Sub #1 (`bma_v2_fixed`, 0 CMA-ES) = `0.00953` (ngang `nmindui_orig = 0.00953`) & Phát hiện về `rls_ridge`:**
   - Trên `NB4-6` (tòa train, nơi prior `nmindui` vốn đã sát và comfort chỉ chiếm ~1% tổng loss), `04_bma_v2_fixed` (`rls_ridge_base = 0.0010`) chỉ đạt `-0.10%` (`0.01553` vs `0.01555`) -> khớp hoàn toàn với Public LB `0.00953` (làm tròn 5 chữ số thập phân giống `0.00953`).
   - Đáng chú ý trong `NB5a`: nhánh **`10_bma_v2_ridge_0003`** (`rls_ridge_base = 0.0003`, điều chuẩn nhẹ hơn trên `v2_fixed`) đạt **`-0.43%`** trên `NB4-6` (**`5W/0T/1L`, `95% CI [-0.52%, -0.09%]`**, `rmse1 = 0.023 K`, tách rõ `w3_S/L = 0.48 / 0.26`, `100.0%` precision), vượt toàn bộ các đối chứng tĩnh (`static_50_50 -0.25%`, `static_scaleprior -0.27%`, `hard_size_switch -0.23%`, `bma_v1_old -0.30%`).

---

## 2. Bảng Số Liệu Chi Tiết

### 2.1. Unified `OOD-12` (12 Tòa Nhà Sinh Mới x 30 Ngày, ghép từ `nb6a` + `nb6b` + `nb6c`)

*Xác thực `ood12_manifest.json` trùng khớp 100% SHA-256 giữa `nb6a` (`5.30h`), `nb6b` (`3.34h`) và `nb6c` (`5.15h`).*

| Arm | n | W/T/L | Score $\downarrow$ | $\Delta$Score% | MeanRel% | 95% CI (%) | $p_{\text{sign}}$ | Worst% | $\Delta$Comf% | RMSE1 (K) | $w_3$ S/L | gtP/R% | SNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_nmindui_orig` *(BASE)* | 12 | 0/12/0 | 0.02620 | +0.00 | +0.00 | `[+0.00, +0.00]` | 1.0000 | +0.00 | +0.00 | 0.0293* | 0.00/0.00 | 99.6/6.5 | 8.26 |
| `02_a0_null_001pa` *(Noise)* | 12 | 1/9/2 | 0.02622 | +0.10 | +0.03 | `[-0.15, +0.23]` | 1.0000 | +0.91 | +0.14 | — | 0.00/0.00 | 99.7/6.5 | 8.14 |
| **`03_bma_v2_fixed` (#1 OOD)** | 12 | **9/0/3** | **0.02600** | **-0.77** | **-0.69** | `[-1.76, +0.08]` | 0.1460 | +1.35 | **-0.94** | **0.0233** | 0.37/0.39 | 99.9/8.5 | 8.64 |
| `04_alifeofavibecoder` *(CMA-ES)* | 12 | 7/0/5 | 0.02633 | **+0.49** | -0.07 | `[-1.61, +1.49]` | 0.7744 | **+5.42** | **+2.64** | — | 0.00/0.00 | 99.7/11.2 | 9.06 |
| `05_regime_plus_bma_v2_m2slow` | 12 | 8/0/4 | 0.02611 | -0.35 | -0.79 | `[-2.40, +0.84]` | 0.3877 | +4.56 | +1.59 | 0.0270 | 0.43/0.51 | **100.0**/8.7 | 9.07 |
| `06_static_scaleprior` *(Ctrl)* | 12 | 9/1/2 | 0.02611 | -0.35 | -0.41 | `[-0.83, -0.06]` | 0.0654 | +0.60 | -0.29 | 0.0290 | 0.35/0.21 | 99.9/7.6 | 8.04 |

**So sánh trực tiếp Tính Cộng Tính (`05_regime_plus_bma_v2_m2slow` vs `04_alifeofavibecoder` trên `OOD-12`):**
- **`10W / 0T / 2L`**, **`dScore = -0.84%`** (`0.02611` vs `0.02633`), **`meanRel = -0.71%`**, **`95% CI = [-1.53%, -0.21%]`**, **`p_sign = 0.0386`**, `worst = +0.27%`, **`dComf = -1.04%`**, **`gt_precision = 100.0%`**.

### 2.2. `NB5a`: Ablation & Đối chứng trên `NB4-6` (66/66 eps, `6.17h`, vs `01_nmindui_orig` `occ=True`)

| Arm | W/T/L | Score $\downarrow$ | $\Delta$Score% | 95% CI (%) | $p_{\text{sign}}$ | $\Delta$Comf% | RMSE1 (K) | $w_3$ S/L | gtP/R% | SNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_nmindui_orig` *(BASE, LB 0.00953)* | 0/6/0 | 0.01555 | +0.00 | `[+0.00, +0.00]` | 1.0000 | +0.00 | — | 0.00/0.00 | 100.0/21.6 | 14.85 |
| `02_alifeofavibecoder` *(LB 0.00946)* | 5/0/1 | 0.01543 | -0.72 | `[-2.16, -0.15]` | 0.2188 | +1.05 | — | 0.00/0.00 | 99.9/36.7 | 18.28 |
| `03_bma_v1_old` | 4/0/2 | 0.01550 | -0.30 | `[-0.34, +0.04]` | 0.6875 | -0.16 | 0.027 | 0.52/0.44 | 100.0/19.6 | 15.77 |
| `04_bma_v2_fixed` *(ridge=0.0010, LB 0.00953)* | 3/0/3 | 0.01553 | -0.10 | `[-0.32, +0.07]` | 1.0000 | +0.01 | 0.027 | 0.37/0.23 | 99.8/21.8 | 17.57 |
| `05_m3_raw_v2` | 5/0/1 | 0.01549 | -0.34 | `[-0.51, +0.08]` | 0.2188 | -0.27 | 0.022 | 1.00/1.00 | 99.9/24.1 | 19.35 |
| `06_m3_adapt_v2` | 4/0/2 | 0.01549 | -0.33 | `[-0.45, +0.08]` | 0.6875 | -0.16 | 0.028 | 1.00/1.00 | 100.0/25.5 | 20.41 |
| `07_static_50_50` | 4/0/2 | 0.01551 | -0.25 | `[-0.32, +0.03]` | 0.6875 | -0.10 | 0.027 | 0.50/0.50 | 100.0/22.1 | 18.54 |
| `08_static_scaleprior` | 4/0/2 | 0.01550 | -0.27 | `[-0.35, +0.01]` | 0.6875 | -0.09 | 0.026 | 0.56/0.34 | 100.0/22.6 | 17.85 |
| `09_hard_size_switch` | 4/0/2 | 0.01551 | -0.23 | `[-0.36, +0.02]` | 0.6875 | -0.06 | 0.028 | 1.00/0.00 | 100.0/23.6 | 17.30 |
| **`10_bma_v2_ridge_0003`** | **5/0/1** | **0.01548** | **-0.43** | **`[-0.52, -0.09]`** | 0.2188 | -0.22 | **0.023** | **0.48/0.26** | **100.0**/22.8 | 17.68 |
| `11_bma_v2_ridge_0030` | 3/0/3 | 0.01551 | -0.21 | `[-0.31, +0.04]` | 1.0000 | -0.14 | 0.029 | 0.30/0.21 | 99.9/22.0 | 17.46 |

### 2.3. `NB5b`: Ma Trận Khớp Nối 6 Nhánh Đa-Seed (`60/60 eps`, `6.31h`)

*Tất cả 12 cặp `(scenario, seed)` có `gt_occ_checksum` độc lập hoàn toàn.*

**Trên 3 tòa shipped x 3 seed (`17321`, `2026`, `99991`, `n = 9`, vs `01_coupled_m2_m2`):**

| Arm | W/T/L | Score | $\Delta$Score% | 95% CI (%) | $p_{\text{sign}}$ | gtP/R% | SNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_coupled_m2_m2` *(BASE)* | 0/9/0 | 0.01738 | +0.00 | `[+0.00, +0.00]` | 1.0000 | 100.0 / 26.7 | 14.24 |
| `02_coupled_m3_m3` *(Kalman occ)* | **0/0/9** | 0.01743 | **+0.28** | `[+0.29, +0.66]` | **0.0039** | 99.6 / **11.2** | **6.60** |
| `03_bma_to_m3` *(Kalman occ)* | 1/1/7 | 0.01740 | +0.11 | `[+0.14, +0.71]` | 0.0703 | 99.5 / **11.3** | **6.56** |
| `04_coupled_bma_bma` *(BMA occ)* | 4/0/5 | 0.01738 | -0.00 | `[-0.05, +0.13]` | 1.0000 | 99.9 / 22.0 | **10.89** |
| **`05_decoupled_bma_m2`** *(Đề xuất)* | 2/0/7 | 0.01740 | +0.08 | `[-0.03, +0.09]` | 0.1797 | 99.7 / **26.2** | **16.04** |
| `06_regime_fast_m2` *(CMA-ES 0.847)* | 6/0/3 | 0.01719 | -1.08 | `[-2.00, -0.15]` | 0.5078 | 100.0 / 41.6 | 17.66 |

**Trên tòa OOD chưa từng thấy (`building_0604/minneapolis_1` x 3 seed, `n = 3`):**
- `04_coupled_bma_bma`: `0.01737` — **precision sụp xuống `80.4%` (`19.6%` false-release)**!
- **`05_decoupled_bma_m2`**: **`0.01734`** (**`-0.16%`**, `2W/0T/1L`, `dComf = -0.17%`, 0 false-release).

---

## 3. Hành Động Tiếp Theo Khuyến Nghị

1. **Hoàn tất kernel cuối của Hướng A:** đẩy chạy `nb6d_phase_a` (18 eps: `static_50_50` + 6 tòa lạnh `floor277`, ~3.2–4.0h) trên slot trống của `dathoang2006`.
2. **LB Sub #2 (Thách thức mốc `0.00946`):** đóng gói & nộp **`RegimeScaleAdaptive2StatePolicy` (`05_regime_plus_bma_v2_m2slow`, ưu tiên kiểm tra thêm `rls_ridge_base=0.0003`)** — đã thắng `alifeofavibecoder` **`10W/0T/2L`, `-0.84%`, `p = 0.0386`, `100.0%` precision** trên `OOD-12`.
3. **Hướng B song song:** Tầng 3 (*Optimal Late-Start / Cold-Shelf Recovery v2*) + *Lagged Heat Input* vẫn là đòn bẩy duy nhất để kéo điểm từ vùng `0.0094` xuống vùng `0.0090–0.0092`.
