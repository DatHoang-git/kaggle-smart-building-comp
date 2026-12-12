# NeurIPS 2026 Smart Buildings Challenge (Round 2) - Kho mã & Nghiên cứu hợp nhất

Repo này gom toàn bộ mã nguồn, thực nghiệm, bảng ablation và tài liệu quyết định của nhóm 3 thành viên (Đạt, Cảnh, Hùng - môn `INT3405E1`) cho cuộc thi **NeurIPS 2026 Smart Buildings Challenge (Round 2)** trên simulator đã vá PR #2, #3, #5.

Mục tiêu và câu chuyện nghiên cứu xuyên suốt của nhóm là **Online Statistical Learning & Latent-State Inference under Cross-Building Distribution Shift** (điều khiển vật lý sạch, không exploit lỗi bồn nước, không dùng seed occupancy, không tra cứu thời tiết ngoài luật). Toàn bộ bối cảnh kiến trúc, hợp nhất 2 mạch phát triển và nhật ký quyết định nằm tại [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md) và [`docs/DECISIONS.md`](docs/DECISIONS.md).

---

## 1. Luật chấm điểm & Quy ước trễ cảm biến

- Mỗi kịch bản (tòa nhà x thời tiết) chạy 30 ngày = `8,640` bước (5 phút/bước).
- Phần thưởng mỗi bước: $r_t = -(0.6\,\ell^{\text{comfort}}_t + 0.2\,\ell^{\text{energy}}_t + 0.2\,\ell^{\text{carbon}}_t) \le 0$. Điểm kịch bản = trung bình $|r_t|$ trên toàn bộ kịch bản (**thấp hơn là tốt hơn**).
- Tập test ẩn: `6` tòa nhà mới x `5` trạm thời tiết mới (Public LB chấm ~1/3, Private chấm ~2/3). Mỗi kịch bản khởi tạo instance policy sạch mới hoàn toàn.
- **Độ trễ quan sát (`FACT` đã kiểm chứng):**
  - Cảm biến nhiệt độ phòng $T_{\text{meas}}(c)$ trễ **1 hành động** (phản ánh hành động $u_{c-2}$, nên bộ điều khiển roll-forward 1 bước với $u_{c-1}$ trước khi lập kế hoạch).
  - `obs['num_occupants']` trả về số người thô từ simulator với **độ trễ vật lý 1 bước** (`E0`, tương quan `1.0000` ở lag 1). Các bộ dò rời phòng (`nmindui._sense`, `V25`, `V27`) chủ động đệm thêm **1 bước phần mềm** (`N(c-1) - N(c-2)`) để khớp pha với sai số dự báo nhiệt $e(c)$ -> tổng cộng **2 bước trễ** tính từ thời điểm sự kiện rời phòng thật đến bước quy gán.

---

## 2. Kết quả Public Leaderboard & Hai mạch phát triển

Best Public LB của nhóm = **`0.00920`** (`Direction B Sub #3 v3`, 12/12/2026; chưa có bản xuất leaderboard độc lập). Thứ hạng `#217 / 863` là số ghi ngày 09/12/2026 khi Best LB còn `0.00946`, chưa cập nhật. Bảng dưới đây phân tách rạch ròi giữa nền/fork công khai và các phiên bản do nhóm phát triển qua 2 mạch song song:

| Phiên bản / Mã | Mạch & Nguồn gốc | Điểm Public LB | Ghi chú & Bằng chứng |
|---|---|---|---|
| **`sb-sub-dirb-v3-final` (`Direction B Sub #3`)** | **Mạch 2 (Đạt): `25_dirb_v3_combo` (Full), 0 CMA-ES** | **0.00920** | Điểm tốt nhất của nhóm. `OOD-12` `0.02476` (`-5.50%` vs `nmindui_orig`, `12/12` thắng). Nguồn điểm: `notebook/KAGGLE_EXPERIMENT_LINKS.md`. |
| `sb-sub-dirb-v2-clean` (`Sub #2 Clean`) | Mạch 2 (Đạt): `15_dirb_full_clean` (Intermediate), 0 L3a, 0 CMA-ES | 0.00941 | `OOD-12` `0.02568` (`-1.97%`). |
| `alifeofavibecoder-dd626e V1` | Fork Apache-2.0 (`elreyleon` V10) | **0.00946** | Nền `nmindui` giữ nguyên thuật toán + CMA-ES tuning 23 hằng số (`RegimeHBD` tách 4 tham số `LEAD_*` tại `-16 °C`, 19 hằng số dùng chung) + `SafePolicy`. |
| `A+ ML here we go V3` (`NB1`) | Nền công khai (`nmindui_orig`, Apache-2.0) | **0.00953** | Tái lập `HeatBalanceDispatchPolicy`; thắng `v6` 6/6 trên Stage 2 30 ngày (`-1.90%` dScore). |
| **`ML-finale V27` (`V27a_h2_strict`)** | **Mạch 1 (Cảnh): `v6 + H2 + StrictSense`** | **0.00975** | Đóng góp thật trên nền `v6`: `-0.547%` mean (`-0.299%` wt, 6/2/0) held-out; **tốt nhất đã chấm LB của nhánh `v6`**. |
| `ML-finale V23` (`H2`) | Mạch 1 (Cảnh): `v6` + luật vật lý V22-V23 | 0.00983 | `night_flush` + `evening_trim=1` + `wk_floor=268 K` + `wk_pre=12`. |
| `ML-finale V22` | Mạch 1 (Cảnh): `v6` + luật vật lý V22 | 0.00987 | Bản sớm của `H2`. |
| `ML-finale V3` / `NB2` fallback | Nền công khai (`v6` `causal_base.py`, MIT) | 0.00994 | Nền gốc `arsen123`; điểm local `dev30` ~`0.00690`. |
| `ML-finale V20` (`V16` ES) | Mạch 1 (Cảnh): `v6` + ES residual 91 params | 0.00998 | Thắng local nhưng trượt LB (`+0.00004` vs `v6`). |
| `ML-finale V26` (`V25c`) | Mạch 1 (Cảnh): `OccTracker` xác suất | 0.01036 | Thả mềm (precision `0.94`) gây phạt comfort nặng (`+3.31%` / `+6.23%` local) -> loại. |
| `Residual PPO` (tham khảo R2) | Cộng đồng (`Alex Chilton`) | 0.01109 | RL trên nền PI, dùng làm đối chứng thất bại RL. |
| `notebookc323671165 V2` (Hùng) | Nền công khai (`pid_water`) | 0.07414 | Mốc baseline PI chuẩn Round 2. |
| `sb-sub-bma-v2-fixed V1` *(Phase A Sub #1)* | **Mạch 2 (Đạt): `bma_v2_fixed` (`Decoupled M2`, 0 CMA-ES)** | **0.00953** | Ngang `nmindui_orig` trên Public LB (`-0.10%` trên `NB4-6` train), nhưng **đứng #1 trên `OOD-12`** (`-0.77%`, `9W/0T/3L`, `dComf -0.94%`, thắng `alifeofavibecoder` `-1.25%`). |
| `05_regime_plus_bma_v2_m2slow` *(Phase A)* | **Mạch 2 (Đạt): `RegimeHBD + BMA_v2 + m2_slow`** | *Đang nộp ở luồng khác* | Thắng `alifeofavibecoder` **`10W/0T/2L` (`-0.84%`, `95% CI [-1.53%, -0.21%]`, `p=0.0386`, `100.0%` precision)** trên 12 tòa nhà mới `OOD-12`. |
| `cell_V30_v27a_optstart.py` | Mạch 1 (Cảnh): `V27a + OptStart` | *Chưa nộp LB* | Cục bộ held-out `-0.831%` (`-0.926%` wt, 5/3/0 vs `V27a`; lưu ý `os_min_obs=20` có selection bias). |

### Hợp nhất 2 mạch phát triển vào một câu chuyện thống nhất
- **Mạch 1 - Tiến hóa trên nền `v6` (`experiments/00..07` và `update_since_1205.zip` với `V21-V31` của Hữu Cảnh):** Chứng minh giới hạn của tuning cục bộ trên `v6` (`01_knob_sweeps`, `Plackett-Burman`, `V24 ES`, `ret_flow`, `rls_ff`, `bias_res_clip`), lượng hóa sự sụp đổ của suy luận hiện diện mềm (`V25` precision `0.94` -> `+3.31%`) so với đếm chặt (`V27a` -> `0.00975`), và triển khai khởi động tối ưu theo nhóm AHU (`V30 OptStart`) tuân thủ quy tắc bit-exact OFF (`np.array_equal` + SHA256).
- **Mạch 2 - Học thống kê trực tuyến & Suy luận biến ẩn trên nền `nmindui` (`ADR-007` + `NB1-NB4` của Hoàng Đạt):** Nâng nền B0 lên `nmindui`, chứng minh 3 phát hiện cốt lõi: (1) đánh đổi Bias-Variance giữa phòng nhỏ (`M3` 2-state MAP-RLS + Kalman 2x2) và phòng lớn (`M2`), dung hòa bằng **Online BMA (`0` losses OOD)**; (2) phát hiện **State-Absorption Trade-off** trên kiểm định 30 ngày x 3 seed độc lập (`M2` innovation đạt `100.0%` precision / `0.0%` false-release qua `76,239` zone-step, còn Kalman hấp thụ bước nhảy làm giảm nửa SNR) -> **tách đôi bộ quan sát** (`07_plus_p2_occ`); (3) **Saturation Metric Trap & Pareto Comfort Rescue** của Pillar 3 v1 (cắt `87.5%` phạt comfort nhưng trượt cổng tổng điểm `+0.33%` và độ trễ `1.83-3.80 ms/st`), đối chiếu trực diện với `V30 OptStart`.

*(Cảnh báo kỹ thuật: tuyệt đối không nộp file auto-export [`research_plan/results/nb3_nb4/nb4/nb4_out/submit_nb4_best_aggressive.py`](research_plan/results/nb3_nb4/nb4/nb4_out/submit_nb4_best_aggressive.py) vì lỗi filter Cell 7 trong `nb4` khiến file này xuất `08_plus_p3_rec` thay vì `07_plus_p2_occ`.)*

---

## 3. Bản đồ thư mục

| Thư mục / Tệp | Vai trò & Nội dung chính |
|---|---|
| [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md) | Bối cảnh Round 2, kiến trúc 3 Trụ cột + hợp nhất 2 mạch, độ trễ cảm biến, minh bạch nguồn gốc vs đóng góp |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Nhật ký quyết định kiến trúc (`ADR-001` đến `ADR-008`) |
| [`docs/PHASE_A_RESULTS.md`](docs/PHASE_A_RESULTS.md) | **Báo cáo kết quả Hướng A (Phase A — 198/198 eps 30d + LB Sub #1):** `OOD-12` (`bma_v2_fixed` #1 `-0.77%` vs `alifeofavibecoder` sụp `+0.49%`), tính cộng tính `10W/2L` (`p=0.0386`), sàn nhiễu `A0`, ma trận 6 nhánh `NB5b` |
| [`docs/EXPERIMENT_DESIGN_2_3_DAYS.md`](docs/EXPERIMENT_DESIGN_2_3_DAYS.md) | Kế hoạch thực nghiệm 3 ngày (Pre-Gate sửa 4 lỗi `pillars_policy.py`, thang đối chứng BMA, ma trận 6 nhánh đa seed, `OOD-12` + `A0`) |
| [`docs/REPORT_BLUEPRINT.md`](docs/REPORT_BLUEPRINT.md) | Khung báo cáo IEEE/ACL 2 cột (~9 trang chính + Phụ lục), phân công viết 3 thành viên & Checklist Anti-Overclaim |
| [`docs/TEAMMATE_CONCEPT_GUIDE.md`](docs/TEAMMATE_CONCEPT_GUIDE.md) | Cẩm nang 10 mô-đun khái niệm ML/Control (trực giác -> toán học -> vai trò trong báo cáo) cho đồng đội |
| [`common/`](common) | Lõi dùng chung: `nmindui_base.py`, `pillars_policy.py` (`v2_fixed` BMA + Decoupled + `A0`), `regime_hbd.py`, `causal_base.py` (`v6`), `sb_knobs.py` |
| [`tests/`](tests) | `test_pillars_v2.py` — bộ 12 unit test pure-NumPy kiểm chứng toán học `v2_fixed`, hồi quy bit-exact và `A0 +0.01 Pa` |
| [`notebook/`](notebook) | `build_phase_a_notebooks.py`, `nb5a..nb6d`, `nb_sub_bma_v2_fixed.ipynb` (Hướng A) + `nb1..nb4`, `ml-finale.ipynb` |
| [`research_plan/`](research_plan) | `RESEARCH_PLAN.md`, `experiments.yaml`, `E0_occupancy_observability.md`, kết quả `results/nb3_nb4/` & `results/phase_a/` |
| [`experiments/`](experiments) | Các nhánh thí nghiệm nền `00_diagnostics` đến `07_v20_variant_screen` (phân tích loss, knob sweep, ES V16, TOU, E0, tòa lớn, sàn điện) |
| [`update_since_1205.zip`](update_since_1205.zip) | Gói cập nhật `V21-V31` từ 05-09/12 (`SCORES.md`, `code/`, `cells/`, `docs/`, `results/v23b..v30_out/progress.md`) |
| [`survey/`](survey) & [`SURVEY_REPORT.md`](SURVEY_REPORT.md) | Khảo sát & lưu trữ notebook công khai (`nmindui`, `alifeofavibecoder`, `causal-adaptive`, `hot-loop`, `residual-ppo`, v.v.) |
| [`research/`](research) | Ghi chú khảo sát R1/R2 (`R1..R6`) |
| [`submissions/`](submissions) | Các cell nộp cũ trên nền `v6`/`v16` |

---

## 4. Những kết luận kỹ thuật đã chốt

- **Sàn vật lý thiết bị:** Gas ở Fairbanks và điện làm mát ở Phoenix/tòa lớn của `v6` chạm sàn cấu trúc (`ratio = 1.000`). Các hằng số trần hồi lưu `0.7`, trần xả VAV `308.15 K`, `COP 3.5`, sàn damper `0.1`, sàn áp suất tĩnh `200 Pa` là ràng buộc cứng của simulator.
- **Hướng đã bác bỏ hoàn toàn:** `v6` knob sweeps / Plackett-Burman, `ES residual` (`V16` `0.00998`, `V24` holdout `+0.62%`), `Residual PPO` (`0.01109`), `TOU / band shaping`, chính sách riêng cho zone lớn (`0504 -> 0500` sụp `+4.65%`), suy luận occupancy thụ động trên PI (`E0`) hay thả mềm (`V25` `+3.31%`), `ret_flow` (`denver_5` `+0.635%`), `rls_ff=0.998/0.999`, `bias_res_clip`, `ps_rec > 0.7`, `H6` tra cứu thời tiết, `H7` giữ state chéo kịch bản.
- **Quy chuẩn chạy lại:** Dùng `./make_workdir.sh <nhanh> <thu_muc_tam>` cho script nhánh `experiments/00..07`, khóa đơn luồng (`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`), và kiểm tra bit-exact (`np.array_equal` + SHA256) khi mọi cờ mới tắt.
