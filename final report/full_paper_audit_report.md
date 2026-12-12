# Báo cáo Rà soát Toàn diện Bài báo (13 Agent — Từ `00` đến `12`)

> [!IMPORTANT]
> Rà soát độc lập bằng **13 sub-agent chuyên trách** (mỗi mục một agent) đối chiếu trực tiếp với `docs/PAPER_WRITING_RULES.md` (16 luật), `report/obsidian/project_context/decisions.md` (ADR-009 & mục 7.5), hình vector mới (`fig1_introduction.png`, `fig2_architecture.png`, `figures.tex`), mã nguồn (`common/nmindui_base.py`, `common/pillars_policy.py`, `common/direction_b_policy.py`, `common/regime_hbd.py`, `tests/`) và raw logs trong `results/`.
> **Không có file báo cáo nào bị chỉnh sửa trong vòng kiểm toán này.**

---

## 1. Bảng Tổng quan Trạng thái 13 Mục

| Mục | File | Critical | Major | Minor | Điểm cấn nổi bật nhất |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **00** | [`00_title_abstract.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/00_title_abstract.md) | 0 | 6 | 4 | Số liệu chuẩn 100%, nhưng cấn nén C1/C2, thuật ngữ mồ côi (`Round 2`, `physics hygiene`), thiếu độ trễ CPU, lặp chữ với `08_conclusion.md`. |
| **01** | [`01_introduction.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/01_introduction.md) + Fig 1 | **3** | 6 | 3 | Link `3_Assets/` hỏng; mâu thuẫn Tension #2 (*existing controllers*) với Fig 1(b); sót 3 `==highlight==`; thiếu số liệu kết quả cuối bài; 6 câu >30 từ. |
| **02** | [`02_related_work.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/02_related_work.md) | **3** | 4 | 3 | Sót 3 `==highlight==`; đổ lỗi trôi đêm cho Kalman `[17]` thay vì RLS; gán sai phạm vi `[1]`, `[9]`, `[11]`, `[12]`; 7 câu >30 từ; lặp nặng đoạn Gaps với Intro. |
| **03** | [`03_problem_formulation.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/03_problem_formulation.md) | **2** | 5 | 2 | `==### 3.1==` làm hỏng cú pháp heading & thiếu `## 3.`; xếp tải người/ngày lễ vào "hardware limits"; lệch Rule 12 (`wall-temperature field` vs `latent mass`); 3 câu >30 từ. |
| **04** | [`04_method.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/04_method.md) + Fig 2 | **2** | 6 | 10 | Link `3_Assets/` hỏng; 4 đụng độ ký hiệu trong **Fig 2** (`d`, `s`, `r_z`, `\chi_i/K_i`); L92 mâu thuẫn `"dispatch only"`; L108 giải thích ngược `10K/V`; C2 Box 1 thiếu `\alpha_{hp}=0.80`. |
| **05** | [`05_experimental_setup.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/05_experimental_setup.md) | 0 | 6 | 7 | Số liệu khớp 100%, nhưng nhập nhằng `95% CI` (`MeanRel`) vs `\Delta Score`; `\Delta Score` mồ côi (Sec 6 dùng `\Delta%`); thiếu đoạn giới thiệu Baselines; `"disregard inside this band"` mơ hồ. |
| **06** | [`06_results.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/06_results.md) | **3** | 4 | 5 | **Trùng số `Figure 2`** với Sec 4; `fig3_diagnostics.png` chưa vẽ (còn ASCII); 3 số CMA-ES trong ASCII lệch CSV (`-1.49/-0.36/+1.54`); Table 3 thiếu hàng đối chứng `Early BMA -> shadow`. |
| **07** | [`07_error_analysis_limitations.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/07_error_analysis_limitations.md) | **1** | 5 | 4 | L19 mô tả sai code (`nmindui_base.py` cho phép multi-occupant credit, lỗi thật là all-or-nothing veto); xung đột đánh số Sec 7/8; sót bisection trap; `53.9 ms` chưa có trong bảng. |
| **08** | [`08_conclusion.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/08_conclusion.md) | **1** | 5 | 4 | L17 sai cực tính & nghĩa (`"improves all twelve ... by -5.50%"`); thiếu ghi nhận nền `[10]`; xung đột Sec 7/8; lặp chữ với Abstract; ghi nhầm `"per-building logs"`. |
| **09** | [`09_references.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/09_references.md) | **1** | 6 | 5 | Độ phủ 21/21 tốt, nhưng `[2]` bị gán nhầm điểm RL `0.01109`; `[14]` thiếu initials cả 5 tác giả; `[10]/[12]` thiếu URL Kaggle; gán lỗi Round 2 chỉ cho `[3]` (2024); định dạng `- [1]`. |
| **10** | [`10_appendix_a.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/10_appendix_a.md) | **2** | 4 | 5 | L79 bỏ sót băng trễ hysteresis `\pm 2 K` (`-18/-14 °C`) và ví dụ Denver/Minneapolis `"high-inertia"` lệch dữ liệu Table C4; đụng ký hiệu `d`, `L`; thiếu tên tập cho `0.01540`; 6 câu >30 từ. |
| **11** | [`11_appendix_b.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/11_appendix_b.md) | **4** | 5 | 6 | `+0.33%` dùng nhầm baseline lỗi `occ=False` (mâu thuẫn App C L213); gán sai `[2]` cho `0.01109`; đảo ngược nguyên nhân `p1_rls2_raw`; nghi copy-paste `438.80 ms`; 4 câu >30 từ; mã nội bộ `p1/p2/L1a`. |
| **12** | [`12_appendix_c.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/12_appendix_c.md) | **3** | 6 | 6 | 3 link chết `fig2a–2c`; ASCII C1(b) ghi `"Dispatch only"` (sai so với Fig 2); mô tả sai `test_pillars_v2.py` (không có test `Kalman PSD`); con trỏ `(Appendix B)` vi phạm Rule 8; 6+ câu >30 từ; in đậm bảng không đồng nhất. |

---

## 2. Bốn Vấn đề Hệ thống Xuyên suốt Toàn bài (Nên khóa 1 lần)

### A. Đánh số Hình, Link ảnh Obsidian & Hình còn thiếu
1. **Trùng số `Figure 2`:** [`04_method.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/04_method.md#L21) mới chuyển sang **Figure 2**, nhưng [`06_results.md`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/06_results.md#L64-L79) vẫn đang đánh số **Figure 2** (dù tên file ảnh ghi `fig3_diagnostics.png`). Cần đổi toàn bộ `06_results.md` sang **Figure 3**.
2. **Toàn bộ link ảnh trong Obsidian bị gãy trong repo:**
   - `01_introduction.md` (`![[3_Assets/neurips2026_hvac_fig1_introduction.png]]`) và `04_method.md` (`![[3_Assets/neurips2026_hvac_fig2_architecture.png]]`): file thật nằm ở `report/figures/neurips/fig1_introduction.png` và `fig2_architecture.png`, chưa copy sang `report/obsidian/3_Assets/`.
   - `06_results.md` (`figures/fig3_diagnostics.png`) và `12_appendix_c.md` (`figures/fig2a/2b/2c_*.png`): **chưa vẽ hình vector thật**, vẫn đang giữ khối ASCII (riêng tên `fig2a/2b/2c` lại gây nhầm với Figure 2 mới).

### B. Xung đột Ký hiệu (Rule 14) giữa Hình Figure 2 mới và Toàn bài
Hình [`fig2_architecture.png`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/figures/neurips/fig2_architecture.png) rất đẹp về bố cục, nhưng đang chứa **5 vụ đụng độ ký hiệu trực tiếp với Rule 14 / Section 3 / Section 4 / Appendix C**:
- **`d`** (C2 Box 3 & caption `04_method.md:21`): đụng độ với `$L_{\text{hol}}$` đã khóa ở Eq. (8), đồng thời đụng với chỉ số kênh RLS `$d \in \{0..4\}$` ở `12_appendix_c.md:56` và damper `$d \ge 0.10$` ở `10_appendix_a.md:22`. → Đổi Fig 2 & caption về **`$L_{\text{hol}}$`**; xóa ký hiệu `$d$` mồ côi ở App A.
- **`s \in \{\mathrm{lo}, \mathrm{hi}\}`** (C1 Box 3 & caption `04_method.md:21`): đụng trực tiếp hàm phạt tiện nghi **`$s(\delta)$`** ở Eq. (1) & Eq. (9) (bị cấm ở Rule 14). → Đổi sang `$\varsigma \in \{\mathrm{lo},\mathrm{hi}\}$` hoặc viết thẳng `$\mathrm{lo}/\mathrm{hi}$`.
- **`r_z`** (C2 Box 2): đụng phần thưởng bước **`$r_t$`** ở Eq. (1) & chưa định nghĩa trong bài. → Đổi sang ký hiệu khác (vd. `$\tilde{\epsilon}^{\text{sh}}_{z,t}$`) và thêm dấu nhân `$70\text{ W}\cdot S^{\text{sh}}_{z,t}$`.
- **`\chi_i = 0 \Rightarrow K_i = 0`** (C1 Box 1): `$K_i$` đụng số AHU **`$K$`** (Rule 14) và là ký hiệu mồ côi không định nghĩa ở caption/§4.2; `$i$` đụng chỉ số kịch bản `$i \in \{1..30\}$`. → Đồng nhất với App C thành `$\chi_d = 0 \Rightarrow K^{\text{rls}}_d = 0$`.
- **Lệch ký hiệu phụ khác:** `$D^s$` (C1 Box 3 mồ côi, trùng mẫu số Kalman `$D$`), `$S^{\text{sh}}_{z,t}$` (trùng innovation Kalman `$S$`), `$\sigma(\cdot)$` ở C1 Box 2 dễ nhầm `$\sigma_{\text{BMA}}$` ở C1 Box 3 (`04_method.md` dùng `$\operatorname{sigmoid}$` & `$\log$` trong khi Fig 2 dùng `$\sigma$` & `$\ln$`), `$L$` (App A Eq. A1) đụng ma trận Joseph `$L$` (App C Eq. C3), và `$\Delta\text{Score}$` (Sec 5) đụng/lệch `$\Delta\%$` (Sec 6).

### C. Cấu trúc Mục, Dấu Review cũ & Đồng nhất Tên gọi
1. **Dấu `==highlight==` còn sót (7 chỗ ở `01`–`03`):** Đặc biệt [`03_problem_formulation.md:13`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/03_problem_formulation.md#L13) ghi `==### 3.1 Problem Formulation==` (vừa gãy cú pháp heading, vừa thiếu mục cha `## 3.`).
2. **Xung đột khung chương 7 vs 8 mục:** Rule 6 & `decisions.md` §7.1 khóa `7. Error Analysis, Limitations, and Conclusion`, nhưng hiện đang tách thành `## 7. Error Analysis and Limitations` (`07`) và `## 8. Conclusion` (`08`).
3. **Tên gọi `C1–C3` vs `Module 1–3` và `Physics Hygiene`:** `01_introduction.md` chỉ dùng `C1–C3`; `04_method.md` L17 dùng `Module 1 (C1)` nhưng tiêu đề 4.2–4.4 lại bỏ `(C1)–(C3)`, và L17 gọi §4.5 là `"three additional operating rules"` trong khi các mục sau gọi là `Physics Hygiene`. Cần nối nhất quán `(C1)/(C2)/(C3)` vào tiêu đề 4.2–4.4 và giữ thống nhất thuật ngữ `physics hygiene`.

### D. Luật Câu ngắn `< 30` từ (Rule 16)
Các phần `04`, `06`, `07`, `08` đã đạt **0 câu >30 từ**, nhưng các phần chưa qua lượt cắt gần đây vẫn còn câu dài:
- `01_introduction.md`: **6 câu** (33–40 từ)
- `02_related_work.md`: **7 câu** (31–36 từ)
- `03_problem_formulation.md`: **3 câu** (31–42 từ)
- `05_experimental_setup.md`: **2 câu** sát trần 28–32 từ
- `10_appendix_a.md`: **6 câu** (31–36 từ)
- `11_appendix_b.md`: **4 câu** (36–44 từ)
- `12_appendix_c.md`: **6+ câu** (32–56 từ)

---

## 3. Toàn bộ Danh sách Lỗi `[CRITICAL]` (Phải xử lý trước khi chốt)

1. **[`01_introduction.md:19`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/01_introduction.md#L19) — Mâu thuẫn Tension #2 với Fig 1(b) & Table 3:** Gán hiện tượng *state absorption* do thích nghi trạng thái ẩn cho *"existing controllers"* (sai với `[10]` vốn là 1-state đạt 100% precision, và trái với Fig 1(b) ghi rất chuẩn *"Coupled extension: Control and sensing share a model"*).
2. **[`01_introduction.md:21`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/01_introduction.md#L21) & [`04_method.md:19`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/04_method.md#L19) — Link ảnh Obsidian bị gãy:** `3_Assets/neurips2026_hvac_fig1_introduction.png` và `fig2_architecture.png` chưa tồn tại trong `report/obsidian/3_Assets/`.
3. **[`01_introduction.md:19,25`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/01_introduction.md#L19-L25), [`02_related_work.md:15,17,19`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/02_related_work.md#L15-L19), [`03_problem_formulation.md:13,17`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/03_problem_formulation.md#L13-L17) — Còn sót dấu `==highlight==` & gãy heading `==### 3.1 Problem Formulation==`.**
4. **[`02_related_work.md:21`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/02_related_work.md#L21) — Quy sai nguyên nhân trôi tham số ban đêm cho Kalman filter `[17]`:** Kalman lọc trạng thái; chính bộ ước lượng tham số RLS không có cổng kích thích mới gây trôi ban đêm.
5. **[`02_related_work.md:17,19,21`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/02_related_work.md#L17-L21) — Gán sai phạm vi `[1]`, `[9]`, `[11]`, `[12]`:** Gộp `[1]` (online zero-shot MBRL) vào *"simulation-trained RL"*; đặt `[12]` ở cuối vế phê phán OOD (dễ hiểu nhầm `[12]` tự báo cáo lỗi); gán Gap 2/3 cho cả `[9]` và `[11]` (thực tế `[11]` không có departure detector theo phòng).
6. **[`03_problem_formulation.md:17`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/03_problem_formulation.md#L17) — Phân loại sai `"hardware limits"` & câu meta-signposting:** Xếp `per-occupant heat gains` và `unscheduled holidays` vào giới hạn phần cứng.
7. **[`04_method.md:21`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/04_method.md#L21) + [`fig2_architecture.png`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/figures/neurips/fig2_architecture.png) — 4 đụng độ ký hiệu Rule 14:** `d` vs `L_hol`/RLS channel; `s` vs `s(\delta)`; `r_z` vs `r_t`; `\chi_i, K_i` vs `K` AHUs & `K^{rls}_d`.
8. **[`06_results.md:64,66,79`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/06_results.md#L64-L79) — Trùng số `Figure 2` với Section 4 + link hỏng `fig3_diagnostics.png` + còn ASCII placeholder.**
9. **[`06_results.md:73-75`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/06_results.md#L73-L75) — Sai lệch 3 số CMA-ES trong khối ASCII Figure 2(b) so với CSV gốc:** `0719/denver_2` là **`-1.49%`** (ghi `-1.51`), `0706/atlanta_2` là **`-0.36%`** (ghi `-0.37`), `0723/phoenix_5` là **`+1.54%`** (ghi `+1.53`).
10. **[`07_error_analysis_limitations.md:19`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/07_error_analysis_limitations.md#L19) — Mô tả sai code ở Limit 2:** Viết `"credits only isolated single-occupant drops per zone"` trái với [`nmindui_base.py:360-376`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/common/nmindui_base.py#L360-L376) (vẫn cho phép nhiều người rời cùng phòng; nguyên nhân thật chặn recall 18.7% là cổng đồng thuận *all-or-nothing* + vùng xám `(0.45, 0.62)`).
11. **[`08_conclusion.md:17`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/08_conclusion.md#L17) — Sai cực tính dấu & hiểu nhầm mức giảm từng tòa:** `"improves all twelve unseen OOD-12 buildings by -5.50%"` (vừa double-negative vừa dễ hiểu nhầm *mỗi tòa* giảm 5.50%, lại thiếu mốc đối chiếu `base [10]`).
12. **[`09_references.md:16`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/09_references.md#L16) & [`11_appendix_b.md:72`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/11_appendix_b.md#L72) — Gán sai nguồn `[2]` cho điểm RL `0.01109`:** `0.01109` là notebook cộng đồng Alex Chilton (`yes-rl-can-run-a-building-residual-ppo`), không phải bài Goldfeder et al. `[2]`.
13. **[`10_appendix_a.md:79`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/10_appendix_a.md#L79) — Thiếu băng trễ hysteresis `\pm 2 K` và ví dụ Denver/Minneapolis `"high-inertia"` mâu thuẫn Table C4:** Trong `regime_hbd.py`, thoát mild ở `-18 °C`, vào lại ở `-14 °C`; ca Denver vỡ `+12.52%` (`0815/denver_2`) là tòa **nhỏ** (21 zones), còn tòa Minneapolis lớn (`0818`) lại giảm `-0.94%` dưới CMA-ES.
14. **[`11_appendix_b.md:47,57,82`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/11_appendix_b.md#L47-L82) — Dùng nhầm baseline lỗi `occ=False` (`+0.33%` Dev-6):** Mâu thuẫn trực tiếp với cam kết ở `12_appendix_c.md:213` (so với mốc chuẩn `occ=True` `0.015545`, mức suy giảm thực của `bma+bisect` là `~+0.64%` đến `+0.66%`).
15. **[`11_appendix_b.md:80`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/11_appendix_b.md#L80) — Đảo ngược nguyên nhân gốc của `p1_rls2_raw`:** Thực tế `p1_rls2_raw` thắng trên phòng nhỏ và **sụp trên phòng lớn** + tòa `0502` do thiếu điều chuẩn theo diện tích (không phải "high parameter variance in small zones").
16. **[`11_appendix_b.md:56-57`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/11_appendix_b.md#L56-L57) — Nghi vấn copy-paste độ trễ đỉnh `438.80 ms`:** Hai nhánh `base+bisect` và `bma+bisect` ghi trùng y hệt `438.80 ms`, cần kiểm chứng lại raw log NB4.
17. **[`12_appendix_c.md:20-22,27-28`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/12_appendix_c.md#L20-L28) — 3 link ảnh chết `fig2a–2c` + ASCII C1(b) ghi sai `"Dispatch only"`:** Thực tế BMA đi vào cả **Dispatcher lẫn C3** (đúng như mũi tên xanh ở Fig 2).
18. **[`12_appendix_c.md:134`](file:///home/antigravity/DatHoang-git/kaggle-smart-building-comp/report/obsidian/1_Notes/12_appendix_c.md#L134) — Mô tả sai nội dung `tests/test_pillars_v2.py`:** Không có test `Kalman PSD preservation` trong file này (PSD chỉ test trên `rls_P` ở `test_direction_b.py`).

---

## 4. Các Lỗi `[MAJOR]` Đáng Chú Ý Theo Từng Mục

- **`00_title_abstract.md`:**
  - Nén sai C1 (`"excitation-gated two-state BMA"` dễ hiểu nhầm gating áp cho BMA thay vì mô hình 2-state trộn với 1-state); C2 thêm holiday/setback nhưng câu vấn đề phía trước không nhắc.
  - Thuật ngữ mồ côi: chưa nêu tên cuộc thi trước `"Round 2"`, `"physics hygiene layer"`, `"bounded room relaxation"`, `"afternoon recall"`; thiếu mốc đối chiếu `"versus base"` cho OOD-12 `-5.50%`; mở bài nêu `"strict CPU limits"` nhưng kết quả không có số độ trễ (`6.44 ms/step`); câu 1 xếp phạt bất đối xứng ngang hàng thách thức (Rule 3); lặp chữ nhiều với `08_conclusion.md`.
- **`01_introduction.md` + Fig 1:**
  - Câu cuối (L25) chưa có bất kỳ con số kết quả headline nào (theo ADR-009 đã khóa).
  - C2 (L25) bỏ sót vế chặn trôi chậm/nhả nhầm (sequential empty-day test & bounded setback); L19 gọi sai quy tắc tiền sưởi `[10]` là `"fixed"` thay vì `"linear"`; đồ thị Fig 1(b) dùng nhãn **`Shadow observer`** nhưng chữ trong `01_introduction.md` không có cụm này; lặp ý nặng đoạn 3 tensions với `02_related_work.md:21`.
  - *(Góp ý tinh tế trên Fig 1(b)):* đường `Shadow observer` đang hồi về 0 *chậm hơn* `Shared estimator`, trong khi thực tế bộ lọc high-pass $\alpha_{\text{hp}} = 0.80$ tạo xung sâu hơn rồi tắt *nhanh hơn*.
- **`02_related_work.md`:**
  - Từ viết tắt/khái niệm mồ côi: `CMA-ES` chưa viết đầy đủ; chưa giải thích 1-state vs 2-state và physics inversion; `[18, 19]` bị thả ở câu cuối không ngữ cảnh; `[21]` chèn ngang đoạn 3 làm đứt mạch và thiếu phần khuyết điểm; dòng 19 bỏ sót *closed-form dispatcher* trong phần kế thừa từ `[10]`.
- **`03_problem_formulation.md`:**
  - L15 viết `"latent structural thermal mass temperatures"` lệch với tham chiếu ngược ở `04_method.md:33` (`"Section 3's unobserved wall-temperature field"`) và Rule 12; dùng `$a_{t-2}$` trước khi định nghĩa `$a_t$`; chưa khai báo miền `$z \in \{1..V\}$` và `$i \in \{1..30\}$`; `3K + 2 + 2V` chưa gọi tên `3K` và `2`; cần chú thích `zone_map` và việc simulator chấm `$p_t$` trên nhiệt độ thực bước `$t$`.
- **`04_method.md` + Fig 2:**
  - **L92 mâu thuẫn nội tại:** `"drive dispatch only"` trái với L17, L106 và mũi tên `Zone model` từ C1 sang C3.
  - **L108 giải thích ngược chiều `$10K/V$`:** quy đổi *per-zone discomfort -> per-AHU energy*, không phải ngược lại.
  - **L94 diễn đạt dễ nhầm:** viết như từng phòng phải khớp tổng số người rời (đúng là *tổng credit các phòng* khớp tổng người rời).
  - **Khoảng hở giữa Fig 2 và text:** C2 Box 1 bỏ sót `$\alpha_{\text{hp}} = 0.80$`; C1 Box 2 thiếu `$U_{\text{eff}}, \psi_{\text{eff},t}$`; C3 Box 1 có `$T_w^+ = T_w + 0.25(340 - T_w)$` & `100 W` nhưng §4.4 chưa nêu; Dispatcher đáy Fig 2 ẩn bước lag roll-forward `$a_{t-1}$`; Eq. (6) nên diễn đạt `"inspired by ACI [21]"` (tránh bị reviewer Conformal Prediction soi vì đây là online direct-quantile tracking).
- **`05_experimental_setup.md`:**
  - Nhập nhằng `95% CI` (tính trên trung bình tương đối từng tòa `MeanRel`) với `$\Delta\text{Score}$` (biến thiên tổng loss); `$\Delta\text{Score}$` không dùng ở Section 6 (`$\Delta\%$`); `"disregard shifts inside this band"` mơ hồ ngưỡng và đụng Bảng 2 (`-0.15%`, `-0.18%`, `-0.20%`); thiếu đoạn ngắn giới thiệu **Baselines & ablations** (`[11]`, `50/50`, `area-prior`, ranh giới `Modules 1–3` vs `Hygiene`); `"Round 2"` chưa giải thích.
- **`06_results.md`:**
  - **Table 3 (L83 & L87–94):** câu dẫn nói *"varying only the detector's observer source"* nhưng thiếu hàng đối chứng sạch **`Early BMA -> shadow`** (`0.01740`, `+0.08%`, SNR `16.04`, recall `26.2%`), khiến bước nhảy xuống Full `-1.44%` bị nhập nhằng (confounded).
  - **L81 RMSE mồ côi:** `"raise j=1 error to 0.0397 K"` thiếu mốc toàn cục gốc `0.0291 K` (dễ hiểu nhầm tăng từ `0.0395 K` của phòng nhỏ).
  - **L31, L35:** cần làm rõ `95% CI` là per-building (giải thích vì sao `-1.97%` nằm sát mép trên `[-5.01%, -1.44%]`).
- **`07_error_analysis_limitations.md`:**
  - Bỏ sót Failure Mode #1 (`bisection saturation trap` `+8.86%` / `438.8 ms` ở App B.2); L15 không nêu tập đánh giá cho Phoenix `+1.85%` / Singapore `+2.42%` và câu `"eliminated every regression"` cấn với câu tiếp theo; L17 đặt lạc câu CMA-ES `44.75 min` trong đoạn Rejected Hypotheses và gọi nhầm `$\sigma_{\text{BMA}}$` là `"variance floor"`; L19 dùng đỉnh `53.9 ms` trên OOD-12 chưa có trong Table C3, và viết `"skips hot days"` thay vì lùi về base linear ramp.
- **`08_conclusion.md`:**
  - Thiếu ghi nhận mô hình nền `[10]`; lặp cụm từ nguyên văn với Abstract (kể cả lỗi nén C1); ghi sai `"per-building logs"` (Appendix C là `"per-building results"`).
- **`09_references.md`:**
  - `[14]` thiếu toàn bộ tên viết tắt của 5 tác giả; `[10]` và `[12]` thiếu URL Kaggle (trong khi `[11]` có URL nhưng thiếu tên cuộc thi); gán lỗi/tính năng Round 2 (2026) chỉ cho `[3]` (2024) thay vì `[2, 3]`; định dạng `- [1]` có dấu gạch đầu dòng và thứ tự không theo ABC hay thứ tự xuất hiện *(cảnh báo: nếu đổi số `[10]` thì phải sửa cả nhãn `[10]` trong file SVG/PDF của Fig 1 & Fig 2!)*.
- **`10_appendix_a.md`:**
  - Thiếu định danh tập `"six-scenario development suite"` cho `0.01540` (L24); `G1–G5` trong Table A1 chưa định nghĩa; `$\dot{V}$` và `0.90` (hiệu suất quạt) chưa định nghĩa; `$\text{gap} \ge 0$` mâu thuẫn `$\max(\text{gap}, 0)$`; `ELECTRIC_WEIGHT (2.10–2.34)` xuất hiện đột ngột; `"static-grid cooling headroom"` tối nghĩa.
- **`11_appendix_b.md`:**
  - Còn mã nội bộ chưa định nghĩa (`p1_rls2_raw`, `p2_kalman_occ`, `L1a`, `L2b`, `L3a_v2`, `+H2`, `20_l3a_v3_fix`); Table B2 thiếu stack nền cho `Locked Module 3` và thiếu hàng Failure Mode #3; Table B3 gộp nhầm số liệu `V24` và `V16`, thiếu giải nghĩa `ES`/`AUC`/`PPO`, dùng `$H=2$` trùng chân trời `$H$` của Rule 14.
- **`12_appendix_c.md`:**
  - Con trỏ ngoặc đơn `(Appendix B)` (L143) và `(..., complementing Table 3)` (L198) vi phạm Rule 8; ASCII C1(a, c) lệch nhẹ luồng ACI & thiếu `\mu^*`; ký hiệu/thuật ngữ mồ côi (`wait`, `t_end`, `\bar{T}_{\mathcal{G}_k}`, `saturation canary checks`, `synthetic 120-zone <= 10 ms` chưa tách khỏi Stress-6 `90.53 ms`); quy ước in đậm bảng C3/C5 (in đậm `Full`) lệch Table C4 (in đậm best-per-row).

---

## 5. Nhóm Điểm Tốt Đã Khớp Chuẩn
- **Độ chính xác dữ liệu gốc xuất sắc:** 100% các số liệu headline trong Abstract, Section 5, Tables 1–3 (`06_results.md`), Table B1, và Tables C1–C6 (`12_appendix_c.md`) khớp hoàn toàn với raw JSON/CSV/JSONL và mã nguồn (`nmindui_base.py`, `pillars_policy.py`, `direction_b_policy.py`).
- **Sạch quy chuẩn cốt lõi:** Toàn bài không có `em-dash`, không còn chữ `pillar`/`trụ cột` trong văn xuôi, không có bullet list kiểu AI-slop trong phần tự sự, đủ YAML frontmatter Rule 9 ở cả 13 file, độ phủ trích dẫn `[1]`–`[21]` đạt 100%, và toàn bộ 4 mục `04`, `06`, `07`, `08` đã đạt 0 câu >30 từ.
