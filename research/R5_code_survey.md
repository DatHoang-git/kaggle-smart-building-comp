# R5 code survey (doc code, do luong nhe). Nguon: /tmp/sk_clone/starter-kit, causal_base.py (v6 = lop AdaptiveHVACPolicy cuoi file, L393-420 + v4 L356-391 + v3 L19-353)

## 1. Observation (do bang chay env that, building_train_8/fairbanks_8, 283 truong; tong = 6*nz + 13*K + 7 hws + 48 time + 3)
Moi toa nha deu co CUNG cac truong (chi so luong thay doi theo nz, K).
| Nhom | Truong | Don vi / chuan hoa | v6 doc? |
|---|---|---|---|
| per-zone VAV_n | zone_air_temperature_sensor | K, z-score ((T-295)/5) | CO (L54,292-296) |
| | supply_air_flowrate_setpoint | m3/s (luon 2.0) | CO (L55,L305) |
| | zone_air_heating/cooling_temperature_setpoint_sensor | K (294/297 hoac eco 289/298) | KHONG (dung metadata comfort/eco) |
| | supply_air_damper_percentage_command, reheat_valve_percentage_command | 0..1, z-score (x-.5)/.5 | KHONG (feedback van/damper bi bo qua) |
| per-AHU ahs_ahu_k_ | outside_air_temperature_sensor | K, THO (khong chuan hoa), cung gia tri moi AHU | CO (L64,L296) |
| | supply_air_temperature_sensor/_setpoint, static_pressure_sensor/_setpoint, supply_air_flowrate_sensor/_setpoint, recirculation_percentage_command, cooling_request_count, discharge/supply_fan_speed, supply_fan_run_command, exhaust_fan_run_command, supervisor_run_command, outside_air_flowrate_sensor | mixed | KHONG |
| hws | supply_water_temperature_sensor (tho, K) | K | CO (L65, endswith) |
| | supply_water_temperature_setpoint, differential_pressure_sensor/_setpoint, heating_request_count, run_status, supervisor_run_command | | KHONG |
| thoi gian | hod_sin/cos_000..011, dow_sin/cos_000..011 | 12 ban sao LECH PHA (khong phai hoa ba), chu ky 24h / 7 ngay | chi _000 (L131, L408) |
| lich | comfort_mode_now, comfort_mode_soon (soon = +60 phut) | 0/1 | CO (L228-229) |
| occupancy | num_occupants (TOAN TOA NHA, dem tho vi occupancy_normalization_constant=0) | nguoi | CO (L231, cong gan nhu khong kich hoat) |
KHONG co: du bao thoi tiet/lookahead, buc xa mat troi, do am, gio, occupancy per-zone, gia dien/gas (bieu gia TOU nam trong env nhung khong co trong obs).
building_meta_data (evaluate.py:420-470): n_discrete/continuous_action, temp/pressure/water/recirculation_indices, zone_action_indices, zone_temp_indices, observation_field_names, floor_plan (2D), zone_map (2D), ahu_zone_assignments, num_floors, morning/evening_start_hour (6/19), comfort_temp_window (294,297), eco_temp_window (289,298), time_zone (US/Pacific), holidays (rong), observation_normalization_metadata, action_normalization_metadata. v6 dung het tru floor_plan, num_floors, zone_temp_indices, time_zone, holidays.
Luu y: evaluate.py:703 va run_environment.py:123 gan `env._occupancy_normalization_constant=125` nhung env doc `self.occupancy_normalization_constant` (environment.py:627,1348) -> gan la vo hieu, obs la dem tho. Neu server Kaggle khac, gate `occupied==0` (L231) khong bao gio dung -> hanh vi gan nhu khong doi (gate gan nhu khong kich hoat vi nguoi den 6-12h/di 13-20h, p=1/36 moi buoc).
/kaggle/input/neurips-2026-smart-buildings/kaggle_evaluation/smart_buildings_inference_server.py chi la STUB 364 byte (Policy ABC + CAPTURED) -> khong biet server that tao metadata/obs the nao.

## 2. Da dang toa nha
Generator: run_floor_generator.py (DEFAULT_RANGES L69-87) -> config_generator.generate_config -> floor_generator.MultiFloorPlan (BSP, cac tang xep doc cach nhau 10 o exterior => cac tang doc lap nhiet) -> scenario_generator (num_ahus = max(yaml, ceil(nz/10)), assign_rooms_to_ahus: lien tiep theo so phong, 1..10 zone/AHU). Moi cell = 0.2 m (0.04 m2). Cac hang so GIONG NHAU moi toa: VAV max flow 2.0, reheat factor 0.108, AHU max flow 20.0, boiler 1 tank 1.5 m3 (heating_rate .5), pump head 6, lich 6h-19h, comfort 294-297 / eco 289-298, internal gain 10 W/m2, c_elec 80 kW/AHU, c_gas 205 kW/AHU (reward chuan hoa theo K!).
Bien thien: width/height/num_floors/min_room_size/shape/coverage, num_ahus (san), occupants_per_zone (1-2), 6 vat lieu (U 1.04-2.08, Ccap 0.29-2.4 MJ/m3K, LHS), thoi tiet.
6 toa train KHONG sinh tu DEFAULT_RANGES (seed 0,1,3001,4007,8,9008 -> DEFAULT_RANGES cho width 468-639 x height 371-494; train 318-430 x 188-301). DEFAULT_RANGES (width 400-700, height 300-500) -> 40 seed 500-539: nz 31-146, K 4-15, tong dien tich 9.9k-36k m2 (train 3.1k-9.2k), zone median 150-444 m2 (train 78-146), zone max 363-1373 m2 (train 176-362), area/AHU 1.4k-4.5k (train 870-1417), UA/AHU 344-1231 (train 312-647). README L214-217 noi ro "default footprint ranges are larger than the shipped six". Hidden "same generator and parameter ranges" -> khong ro la range nao.
| toa | nz | K | S tong m2 | zone min/med/max m2 | people/zone (tong) | U facade, Ccap | UA/AHU | v6 mean (min..max) | hang |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 39 | 4 | 5668 | 60/133/346 | 2 (78) | 1.30, 1.87 | 647 | .01363 (.00158..04336) | 1 (te nhat) |
| 2 | 85 | 9 | 9232 | 52/89/328 | 2 (170) | 1.68, 0.52 | 312 | .00587 | 3 |
| 4 | 54 | 6 | 7897 | 39/138/362 | 1 (54) | 1.18, 0.43 | 506 | .00404 | 5 |
| 5 | 79 | 8 | 6945 | 35/78/208 | 2 (158) | 1.59, 1.03 | 483 | .00324 | 6 (tot nhat) |
| 7 | 36 | 4 | 3481 | 51/98/176 | 1 (36) | 2.08, 0.40 | 640 | .00572 | 4 |
| 8 | 30 | 3 | 3083 | 24/100/203 | 2 (60) | 1.49, 0.96 | 541 | .00883 (.00309..02186) | 2 |
(UA/AHU = U x chieu dai canh ngoai x 3 m / K, uoc luong; hat giong: kich thuoc nhom AHU 3-10 zone.)
Thoi tiet: 8 strip/tram, bat dau 06:00 CHU NHAT, cach nhau 42 ngay (training_set.yaml), 30 ngay = 8640 buoc; train dung 6/8 strip moi tram (bo 2). Tram minneapolis co du lieu (8 strip) nhung khong co trong train.
v6 loss giai thich boi thoi tiet: loss ~ 1.9e-4*HDD + 2.4e-5*HDD^2 + 1.1e-3*CDD (HDD = mean max(0,16-T), CDD = mean max(0,T-24) tren 721 gio), R2=0.92 tren 30 kich ban. "Electric-only" = mua (fairbanks_4 thang 5, fairbanks_5 thang 6, phoenix, singapore: HDD~0, gas chiem ~1%: e_out/fairbanks_5.log gas $1.3 vs elec $153), KHONG phai do toa nha/nhien lieu. Tram "lanh" chi lanh o cua so mua dong (fairbanks_1 TB -21 C, fairbanks_5 TB +19 C).
Du bao cua so: neu chon ngau nhien moi cua so Chu nhat-06:00 trong 2023, mo hinh du doan loss TB = 0.0058 (< train 0.0069) => chi tron cua so thoi tiet KHONG giai thich +44% (0.00994/0.00689), tru khi hidden lech ve thang 1-2 Fairbanks.
Du doan theo toa (n=6, yeu): he so loss/HDD tuong quan UA/AHU r=+0.79, area/AHU r=+0.29; he so loss/CDD tuong quan people/m2 r=-0.73. Khong co predictor manh khac (nz, K, nhien lieu: moi toa 1 boiler gas).

## 3. De bai/scoring
README.md L172-190: score = mean_i |total_reward_i/8640|, 30 kich ban trong so bang nhau, khong nhom. Hidden: "held-out evaluation buildings drawn from the same generator and parameter ranges as the shipped six; weather strips built the same way from recorded station data, none is a strip shipped here". Khong noi tram hidden co phai 5 tram train, khong noi ngay bat dau, khong noi public/private split hay xoay vong. Trang Kaggle overview (WebFetch) chi co mo ta ngan. Khong co file paper/PDF trong clone.

## 4. v6 gia dinh / diem co the raise (causal_base.py)
Khong co try/except nao trong v6. Gia lap 300 buoc xac nhan: building_0502 (45 zone, 5 AHU, zone max 746 m2) chay 300 buoc, building_0500 (120 zone, 12 AHU, 32k m2) chay 60 buoc, khong exception; policy 3.7 ms/buoc (sim 316 ms/buoc o 120 zone => 30 ngay ~45 phut/kich ban).
Raise (exception):
- L39-48,50,58: KeyError neu metadata thieu observation_field_names / observation_normalization_metadata / n_*_action / *_indices / zone_action_indices / ahu_zone_assignments.
- L54: KeyError neu VAV khong co *_zone_air_temperature_sensor; L56-57: KeyError neu VAV thieu damper/valve command.
- L60: KeyError neu AHU liet ke room khong co VAV tuong ung (zone khong co VAV).
- L66-69: KeyError/TypeError neu thieu morning/evening_start_hour, comfort/eco window.
- L101,115,117: ImportError scipy; AttributeError neu ten zone khong ket thuc bang so; IndexError counts[number-1] neu danh so lech (da kiem chung scipy.label == cv2.connectedComponents tren 8 toa).
- L131: KeyError hod_sin/cos_000; L228-229: KeyError comfort_mode_now/soon; L292: KeyError norm['zone_air_temperature_sensor'] / sample_std.
- L136,258: np.average voi nhom 0 zone (ZeroDivisionError) -- generator khong tao (min 1 zone/AHU).
Silent (khong raise, doi hanh vi):
- L92-118 (a) zone_map None / dem thanh phan != nz -> moi zone 55 m2, ua 18 (gain prior dong deu); (a) zone lon: gain=.75*clip(3e5/(3800A+21000sqrt A),.08,2.5) (L72) cham san .08 tu A~900 m2; fit gain bi kep [.5,1.5]*prior (L218-219); size_scale clip [.5,2] (sb v4 L360). Do 300 buoc tren 0502: gain fit/prior 0.64-1.09 (khong cham kep), tuong quan voi log(A) 0.08 => prior tong quat tot toi ~750 m2.
- zone lon: tran reheat/zone ~ WATER*sqrt(20)*(tw-sa) ~ 29 kW (L271, hang so 125.4 L22) va VAV flow co dinh 2.0 -> zone >~600-1000 m2 mua dong khong du cong suat (tat ca controller bi).
- (b) nhieu AHU: nhom sap xep tu nhien (L49, key) khop thu tu cot hanh dong (chay duoc 12 AHU); nhom 1-2 zone chay duoc. AHU-zone map khac (khong lien tiep) khong anh huong (dung dict).
- (c) VAV thieu van/damper -> KeyError (L56-57), khong silent.
- (d) khong co hws: L338 `if self.water` / pressure[-1] guard; discrete b[-1] luon duoc ghi (gia dinh bom cuoi); hang so nuoc WATER 125.4, DISCHARGE 308.15, AIR 1207.2, flow 2.0, reheat .108, COP 3.5, quat .9 (L20-22, 282) hardcode theo shipped; sat 285-305, nuoc 310-350 doc tu action_normalization_metadata (L249-253, an toan).
- (e) so tang: bat ky (cac tang doc lap, khong dung num_floors).
- (f) cam bien thieu: flow_obs=-1 -> 2.0 (L55,305); out_obs None -> 290 K (L64,296); w_obs None -> 340 K (L65); num_occupants thieu -> 1 (L231); zone temp NaN -> giu gia tri cu (L295). Het silent, xuong cap hieu nang.
- Lich: start/end doc tu metadata (OK); weekend skip dung dow_*_000 va gia dinh Thu Hai=0 (L408-411), sai neu timezone doi; early_recovery chi trong 2h truoc 6h.

## Seams (not to be used) -- chi liet ke
- boiler.py:138-179 apply_heat_draw: gas = burner heat cua can bang tank 1.5 m3, khong phai nhiet giao.
- boiler.py:270-271 compute_thermal_energy_rate tra _burner_heat_rate khi energy_balance.
- simulator_flexible_floor_plan.py:553-610 nhiet do nuoc hoi suy tu can bang nang luong (commit "Mix return air by airflow" da va loi under-billing cu).
- setpoint_energy_carbon_regret.py: nang luong chuan hoa theo K*(80/205 kW), khong theo dien tich (thang do reward phu thuoc K).
- evaluate.py:703 / run_environment.py:123: gan thuoc tinh vo hieu (_occupancy_normalization_constant).
