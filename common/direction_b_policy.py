"""Direction B Unified 3-Pillar Policy & Attributed Physics Hygiene on Phase A Foundation.

Unified Thesis:
    "Online Multi-Timescale Selective-Channel Identification
     -> Decoupled Latent Sensing
     -> Arrival- & Uncertainty-Aware Minimum-Expected-Reward Dispatch"

Built directly on `ScaleAdaptive2StatePolicy` (`common/pillars_policy.py`, Phase A `v2_fixed`)
with strict `*_enabled=False` bit-exact OFF parity: when all Direction B flags are False/None,
`DirectionBPolicy` reproduces `ScaleAdaptive2StatePolicy` bit-for-bit (`np.array_equal`).

Core Unified ML/Control Modules:
- L1-Fix (`l1_joseph_enabled`):
    Joseph-Form Selective-Channel MAP-RLS with mode-transition window gating on j=4.
    Fixes dead `ridge_cond` / daytime x3-x4 collinearity; provably PSD with bit-exact 0.0
    idle-night drift on unexcited channels (theta[0/5] and P[0,0/5,5]).
- L1a (`lag_heat_enabled`, Wave-0 offline RMSE gated):
    Exogenous orthogonalized lagged heat input x_{z,5} = (u_{z,t-1} - u_{z,t}^{exog}) / 1000
    (using `prev_seen` and `ta_pred_pre`, symmetric ratio clip [-0.45, +0.45]*theta0),
    folded into `pull3` -> zero changes to `_dispatch_eff`.
- L1b (`aci_margin_enabled`):
    Online Adaptive Conformal (ACI) asymmetric residual quantiles (updated strictly on
    occupied non-released comfort steps) floored by BMA total-variance std + exact
    total-stiffness directional 70 W occupant step split at 0.5*(day_start + day_end).
- L2-Inv + L2a/b (`binomial_holiday_enabled`, `occ_release_cold_k`, `occ_innov_source="m2_slow"`):
    Hard isolation of Pillar 2 occupancy sensing via shadow canonical M2 (`m2_slow`),
    exact Binomial sequential holiday test (k in [6, 36] w/ Day-1 guard), and cliff-bounded
    occupancy cold release (default 5.0 K knee; 7.0 K gated on 3-seed 100% precision).
- L3a_v2 (`late_start_v2_enabled`):
    Per-AHU vectorized 3-mode (paced, mid_cap <= 800 Pa, full_cap) minimum-expected-reward
    late-start scheduler over post-start window W=24 (06:00-08:00), with Monday cold extension
    (4.5 h when max(gap) > 10 K), exact active-occupancy probability P_any(m), exact K/n_z
    comfort scaling C_comf, exact piecewise linear-to-5K / quadratic-above-5K penalty phi(delta),
    staggered replanning (k + a) % 6 == 0, and Dual-Track standby floor (Track 1 None vs Track 2 277.15 K).

Attributed Physics Hygiene (independent flags, separate ablation row):
- H1 (`electric_weight_override`): e.g., 2.20 matching simulator elec/gas reward ratio.
- H2 (`evening_trim_enabled`): phase-aligned evening boundary trim (day_end - 5 min).
- H3 (`night_flush_enabled`): guarded per-zone free-cooling night flush with exact `applied` logging.
"""

import math
import time
from typing import Any, Mapping

import numpy as np

try:
    from pillars_policy import ScaleAdaptive2StatePolicy
    from regime_hbd import REGIME_PARAMS, _RegimeSwitching
except ImportError:
    from .pillars_policy import ScaleAdaptive2StatePolicy
    from .regime_hbd import REGIME_PARAMS, _RegimeSwitching


class DirectionBPolicy(ScaleAdaptive2StatePolicy):
    """Direction B unified 3-pillar policy + attributed physics hygiene."""

    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        observer_mode="bma_2state",
        occ_enabled=True,
        occ_innov_source="m2_slow",
        standby_floor_k=None,
        alpha_m=0.018,
        alpha_me=0.0025,
        legacy_v1=False,
        bma_temp=2.0,
        rls_ridge_base=0.0010,
        v2_fixes=None,
        # --- Core Direction B flags (all default False/None for bit-exact Phase A OFF parity) ---
        l1_joseph_enabled=False,
        lag_heat_enabled=False,
        aci_margin_enabled=False,
        aci_alpha=0.04,
        aci_eta=0.015,
        aci_use_bma_floor=True,
        binomial_holiday_enabled=False,
        occ_release_cold_k=None,
        occ_slow_disturbance_rate=None,
        late_start_v2_enabled=False,
        c0_comf_w_per_k=10000.0,
        late_start_post_window=24,
        late_start_max_wait_h=3.5,
        late_start_cold_ext_h=4.5,
        late_start_mid_cap_pa=800.0,
        late_start_oat_guard_k=0.5,
        # --- Attributed Physics Hygiene flags ---
        electric_weight_override=None,
        evening_trim_enabled=False,
        night_flush_enabled=False,
        hot_water_oar_enabled=False,
        cooling_trim_steps=0,
    ):
        # L1a requires L1-Fix selective-channel Joseph RLS for safe steady-state freezing.
        self.l1_joseph_enabled = bool(l1_joseph_enabled or lag_heat_enabled)
        self.lag_heat_enabled = bool(lag_heat_enabled)
        self.aci_margin_enabled = bool(aci_margin_enabled)
        self.aci_alpha = float(aci_alpha)
        self.aci_eta = float(aci_eta)
        self.aci_use_bma_floor = bool(aci_use_bma_floor)
        self.binomial_holiday_enabled = bool(binomial_holiday_enabled)
        self.occ_release_cold_k = None if occ_release_cold_k is None else float(occ_release_cold_k)
        self.occ_slow_disturbance_rate = (
            None if occ_slow_disturbance_rate is None else float(occ_slow_disturbance_rate)
        )
        self.late_start_v2_enabled = bool(late_start_v2_enabled)
        self.c0_comf_w_per_k = float(c0_comf_w_per_k)
        self.late_start_post_window = int(late_start_post_window)
        self.late_start_max_wait_h = float(late_start_max_wait_h)
        self.late_start_cold_ext_h = float(late_start_cold_ext_h)
        self.late_start_mid_cap_pa = float(late_start_mid_cap_pa)
        self.late_start_oat_guard_k = float(late_start_oat_guard_k)
        self.electric_weight_override = None if electric_weight_override is None else float(electric_weight_override)
        self.evening_trim_enabled = bool(evening_trim_enabled)
        self.night_flush_enabled = bool(night_flush_enabled)
        if cooling_trim_steps not in (0, 1, 2, 3):
            raise ValueError("cooling_trim_steps must be an integer from 0 to 3")
        self.cooling_trim_steps = int(cooling_trim_steps)
        self.hot_water_oar_enabled = bool(hot_water_oar_enabled)

        super().__init__(
            building_meta_data,
            action_spec=action_spec,
            observer_mode=observer_mode,
            occ_enabled=occ_enabled,
            occ_innov_source=occ_innov_source,
            standby_floor_k=standby_floor_k,
            alpha_m=alpha_m,
            alpha_me=alpha_me,
            legacy_v1=legacy_v1,
            bma_temp=bma_temp,
            rls_ridge_base=rls_ridge_base,
            v2_fixes=v2_fixes,
        )
        if self.electric_weight_override is not None:
            self.ELECTRIC_WEIGHT = self.electric_weight_override
        if self.occ_release_cold_k is not None:
            self.OCC_RELEASE_COLD = self.occ_release_cold_k
        if self.occ_slow_disturbance_rate is not None:
            self._SLOW_DISTURBANCE_RATE = self.occ_slow_disturbance_rate

    def reset(self):
        super().reset()
        n = self.nz

        # Re-apply instance overrides cleanly on reset
        if self.electric_weight_override is not None:
            self.ELECTRIC_WEIGHT = self.electric_weight_override
        if self.occ_release_cold_k is not None:
            self.OCC_RELEASE_COLD = self.occ_release_cold_k
        if self.occ_slow_disturbance_rate is not None:
            self._SLOW_DISTURBANCE_RATE = self.occ_slow_disturbance_rate

        # Upgrade RLS dimension to d=6 when L1a lagged heat is enabled
        self._rls_dim = 6 if self.lag_heat_enabled else 5
        if self.lag_heat_enabled:
            theta0_6 = np.zeros((n, 6), dtype=np.float64)
            theta0_6[:, :5] = self.theta0
            theta0_6[:, 5] = 0.0
            self.theta0 = theta0_6
            self.rls_theta = self.theta0.copy()
            base_p0 = np.diag([0.80, 0.40, 1.00, 0.25, 0.30, 0.15])
            if self.observer_mode == "rls2_raw":
                self.rls_P = np.broadcast_to(base_p0, (n, 6, 6)).copy()
            else:
                self.rls_P = base_p0[None, :, :] / np.sqrt(self.scale_z)[:, None, None]

        # Mode-transition countdown for j=4 gating (eliminates daytime x3/x4 collinearity)
        self._rls_last_mode_flag = None
        self._rls_mode_trans_cd = 0

        # L1b: Online Adaptive Conformal (ACI) asymmetric quantiles
        self.aci_q_lo = np.full(n, 0.08, dtype=np.float64)
        self.aci_q_hi = np.full(n, 0.08, dtype=np.float64)
        self._aci_elig_q = []  # aligns 1-step obs delay with occupied non-released steps
        self._aci_updates = 0

        # L3a_v2: Staggered per-AHU vectorized late-start plan cache & diagnostics
        self._l3v2_plan_cache = {}
        self._l3v2_sched_ms_total = 0.0
        self._l3v2_sched_calls = 0
        self._l3v2_mode_picks = {"paced": 0, "mid_cap": 0, "full_cap": 0}
        self._l3v2_monday_exts = 0
        self._l3v2_ahu_pressure_cap = np.full(self.na, np.inf, dtype=np.float64)

        # H2 / H3 diagnostics & prior-day cooling-net tracker
        self._prev_now_flag = False
        self._day_chiller_wh = 0.0
        self._day_reheat_wh = 0.0
        self._prev_day_cooling_net = False
        self._h2_trim_steps = 0
        self._h3_flush_ahu_steps = 0
        self._l2a_holiday_steps = 0

    # ---------------------------------------------------------------- helpers
    def _n_occ_est(self) -> float:
        return max(0.7 * float(self.nz), float(round(self.peak)))

    def _holiday_confirm_hours(self) -> float:
        if not self.binomial_holiday_enabled:
            return float(self.EMPTY_CONFIRM_HOURS)
        n_est = self._n_occ_est()
        # Exact binomial test: P(0 arrivals in k steps) = (35/36)^(k * N_est) <= 1e-3
        k_req = math.ceil(math.log(1e-3) / (n_est * math.log(35.0 / 36.0)))
        k_clip = int(max(6, min(36, k_req)))
        return k_clip / 12.0

    def _compute_lag_heat(self, rec_prev, temp_ref):
        """Exogenous heat input u_{t-1} = G_{t-1}*(SA_{t-1} - T_ref) + Q_{t-1} (Watts)."""
        if rec_prev is None:
            return np.zeros(self.nz, dtype=np.float64)
        return rec_prev[0] * (rec_prev[1] - temp_ref) + rec_prev[2]

    # -------------------------------------------------------------- Layer 1
    def _m3_step_state(self, ta, tm, G, SA, Q, oat, mode_f, u_lag=None):
        if not self.lag_heat_enabled:
            return super()._m3_step_state(ta, tm, G, SA, Q, oat, mode_f)
        theta0_c = self.rls_theta[:, 0]
        theta5 = np.clip(self.rls_theta[:, 5], -0.45 * theta0_c, 0.45 * theta0_c)
        g = np.clip((theta0_c - theta5) / 1000.0, 0.25 * self.gain0, 3.5 * self.gain0)
        c_ext = self.rls_theta[:, 1] / 20.0
        c_am = self.rls_theta[:, 2] / 5.0
        q_lag = 0.0 if u_lag is None else (theta5 / 1000.0) * u_lag
        q_base = self.rls_theta[:, 3] + self.rls_theta[:, 4] * float(mode_f) + self.rls_bias + q_lag
        denom = 1.0 + g * G + c_ext + c_am
        ta_next = (ta + g * (G * SA + Q) + c_ext * oat + c_am * tm + q_base) / denom
        tm_next = (1.0 - self.alpha_m - self.alpha_me) * tm + self.alpha_m * ta + self.alpha_me * oat
        return ta_next, tm_next, denom, c_am, g

    def _update_m3(self, t_prev, t_curr, rec, oat_prev):
        if not self.l1_joseph_enabled and not self.lag_heat_enabled:
            return super()._update_m3(t_prev, t_curr, rec, oat_prev)

        G, SA, Q, mode_flag, _ = rec
        mode_f = 1.0 if mode_flag else 0.0
        if self.x_kf is None:
            self.x_kf = np.column_stack([t_prev, t_prev]).astype(np.float64)
        tm_prev = self.x_kf[:, 1].copy()

        # Track mode transition window (6 steps) so j=4 is only excited across transitions
        if self._rls_last_mode_flag is None:
            self._rls_last_mode_flag = bool(mode_flag)
        elif bool(mode_flag) != self._rls_last_mode_flag:
            self._rls_last_mode_flag = bool(mode_flag)
            self._rls_mode_trans_cd = 6
        elif self._rls_mode_trans_cd > 0:
            self._rls_mode_trans_cd -= 1

        # Exogenous lagged heat u_{t-1} using applied[-3] and t_prev (zero EIV endogeneity)
        u_lag = None
        if self.lag_heat_enabled:
            rec_prev = self.applied[-3] if len(self.applied) >= 3 else None
            u_lag = self._compute_lag_heat(rec_prev, t_prev)

        # Pre-update 1-step M3 forecast for causal prequential comparison & exogenous u_t
        ta_pred_pre, _, denom_pre, _, g_pre = self._m3_step_state(
            t_prev, tm_prev, G, SA, Q, oat_prev, mode_f, u_lag=u_lag
        )
        e_m3 = np.clip(t_curr - ta_pred_pre, -3.0, 3.0)
        if self.fix["nan_safe"]:
            e_m3 = np.where(np.isfinite(e_m3), e_m3, 0.0)

        # Build regressors (d=5 or d=6)
        cols = [
            (G * (SA - t_curr) + Q) / 1000.0,
            np.clip((oat_prev - t_curr) / 20.0, -5.0, 5.0),
            np.clip((tm_prev - t_curr) / 5.0, -5.0, 5.0),
            np.ones(self.nz, dtype=np.float64),
            np.full(self.nz, mode_f, dtype=np.float64),
        ]
        if self.lag_heat_enabled:
            # Exogenous orthogonalized heat difference: uses ta_pred_pre (no t_curr EIV!)
            u_t_exog = G * (SA - ta_pred_pre) + Q
            cols.append(np.clip((u_lag - u_t_exog) / 1000.0, -20.0, 20.0))
        x = np.column_stack(cols)
        d = self._rls_dim

        dy = t_curr - t_prev
        good = np.isfinite(x).all(axis=1) & np.isfinite(dy) & (np.abs(dy) <= 4.0)
        if good.any():
            idx_g = np.where(good)[0]
            p = self.rls_P[idx_g].copy()
            xg = x[idx_g]
            ng = idx_g.size

            # Per-channel excitation mask m_{z,j} in {0, 1}
            mask = np.zeros((ng, d), dtype=np.float64)
            mask[:, 0] = (np.abs(xg[:, 0]) > 0.05).astype(np.float64)
            mask[:, 1] = (np.abs(xg[:, 1]) > 0.05).astype(np.float64)
            mask[:, 2] = (np.abs(xg[:, 2]) > 0.05).astype(np.float64)
            mask[:, 3] = 1.0  # intercept always active, zero ridge
            if self._rls_mode_trans_cd > 0 and mode_f > 0.5:
                mask[:, 4] = 1.0
            if self.lag_heat_enabled:
                mask[:, 5] = (np.abs(xg[:, 5]) > 0.05).astype(np.float64)

            # Active-subspace masked Kalman gain: K_j == 0 identically when mask_j == 0
            x_tilde = mask * xg
            p_x = np.einsum("nij,nj->ni", p, x_tilde)
            p_tilde = mask * p_x
            denom_k = 1.0 + np.sum(x_tilde * p_tilde, axis=1)
            K = p_tilde / np.maximum(denom_k, 1e-9)[:, None]

            innov = np.clip(
                dy[idx_g] - self.rls_bias[idx_g] - np.sum(xg * self.rls_theta[idx_g], axis=1),
                -2.5,
                2.5,
            )
            prop = self.rls_theta[idx_g] + K * innov[:, None]

            # Channel-gated MAP ridge shrinkage (zero ridge on intercept j=3 & frozen channels)
            if np.any(self.rls_ridge > 0.0):
                ridge_mask = mask.copy()
                ridge_mask[:, 3] = 0.0
                prop = prop - (ridge_mask * self.rls_ridge[idx_g, None]) * (prop - self.theta0[idx_g])

            # Physically consistent bounds clipping
            lo = np.zeros_like(prop)
            hi = np.zeros_like(prop)
            hi[:, :5] = [4.0, 4.0, 15.0, 2.0, 3.0]
            if not self.fix["gain_prior"]:
                lo[:, 0] = 0.25 * self.g_prior[idx_g]
                hi[:, 0] = np.maximum(3.50 * self.g_prior[idx_g], 3.0)
            else:
                lo[:, 0] = 0.25 * self.gain0[idx_g] * 1000.0
                hi[:, 0] = 3.5 * self.gain0[idx_g] * 1000.0
            lo[:, 2] = 0.02
            lo[:, 3] = -2.0
            if self.lag_heat_enabled:
                theta0_clipped = np.clip(prop[:, 0], lo[:, 0], hi[:, 0])
                lo[:, 5] = -0.45 * theta0_clipped
                hi[:, 5] = 0.45 * theta0_clipped
            self.rls_theta[idx_g] = np.clip(prop, lo, hi)

            # Joseph-form covariance update + active-only diagonal forgetting
            # Guarantees strict symmetry/PSD AND bit-exact 0.0 drift on frozen diagonals!
            eye_d = np.eye(d, dtype=np.float64)[None, :, :]
            L = eye_d - np.einsum("ni,nj->nij", K, x_tilde)
            p_post = np.einsum("nik,nkl,njl->nij", L, p, L) + np.einsum("ni,nj->nij", K, K)
            p_post = 0.5 * (p_post + p_post.transpose(0, 2, 1))

            # Active-only diagonal forgetting capped so P never winds up (frozen channels get +0.0)
            diag_post = np.diagonal(p_post, axis1=1, axis2=2)
            forget_gain = (1.0 - self.rls_lam) / self.rls_lam
            can_inflate = (mask > 0.5) & (diag_post < 10.0)
            diag_inc = np.where(can_inflate, forget_gain * diag_post, 0.0)
            idx_d = np.arange(d)
            p_post[:, idx_d, idx_d] += diag_inc
            self.rls_P[idx_g] = p_post

            res_g = np.clip(dy[idx_g] - np.sum(xg * self.rls_theta[idx_g], axis=1), -3.0, 3.0)
            self.rls_bias[idx_g] = np.clip(0.80 * self.rls_bias[idx_g] + 0.20 * res_g, -2.0, 2.0)

        # 2) 2x2 Kalman Filter Predict + Update for [T_a, T_m]
        ta_pred, tm_pred, denom, c_am, _ = self._m3_step_state(
            self.x_kf[:, 0], tm_prev, G, SA, Q, oat_prev, mode_f, u_lag=u_lag
        )
        a11 = 1.0 / denom
        a12 = c_am / denom
        a21 = np.full(self.nz, self.alpha_m)
        a22 = np.full(self.nz, 1.0 - self.alpha_m - self.alpha_me)

        p00, p01, p11 = self.P_kf[:, 0, 0], self.P_kf[:, 0, 1], self.P_kf[:, 1, 1]
        ap00 = a11 * p00 + a12 * p01
        ap01 = a11 * p01 + a12 * p11
        ap10 = a21 * p00 + a22 * p01
        ap11 = a21 * p01 + a22 * p11

        pp00 = ap00 * a11 + ap01 * a12 + self.Q_kf[0, 0]
        pp01 = ap00 * a21 + ap01 * a22
        pp11 = ap10 * a21 + ap11 * a22 + self.Q_kf[1, 1]

        S = pp00 + self.R_kf
        K0 = pp00 / S
        K1 = pp01 / S
        kf_ok = np.isfinite(ta_pred) & np.isfinite(tm_pred) & np.isfinite(t_curr)
        if kf_ok.any():
            y_err = np.clip(t_curr[kf_ok] - ta_pred[kf_ok], -4.0, 4.0)
            self.x_kf[kf_ok, 0] = ta_pred[kf_ok] + K0[kf_ok] * y_err
            self.x_kf[kf_ok, 1] = np.clip(tm_pred[kf_ok] + K1[kf_ok] * y_err, 240.0, 330.0)
            self.P_kf[kf_ok, 0, 0] = np.maximum((1.0 - K0[kf_ok]) * pp00[kf_ok], 1e-6)
            self.P_kf[kf_ok, 0, 1] = (1.0 - K0[kf_ok]) * pp01[kf_ok]
            self.P_kf[kf_ok, 1, 0] = self.P_kf[kf_ok, 0, 1]
            self.P_kf[kf_ok, 1, 1] = np.maximum(pp11[kf_ok] - K1[kf_ok] * pp01[kf_ok], 1e-5)

        return e_m3, g_pre / np.maximum(denom_pre, 1e-9)

    def _observe(self, reading):
        super()._observe(reading)
        # L1b: Online Adaptive Conformal (ACI) update strictly on occupied non-released steps
        if self.aci_margin_enabled and len(self._aci_elig_q) >= 2:
            elig = self._aci_elig_q[-2]
            if np.any(elig):
                if self.observer_mode == "m2_only":
                    e_eff = self._last_e_m2 if self._last_e_m2 is not None else self.innovation
                elif self._last_e_m2 is not None and self._last_e_m3 is not None:
                    w3 = self.last_w3
                    e_eff = (1.0 - w3) * self._last_e_m2 + w3 * self._last_e_m3
                else:
                    e_eff = None
                if e_eff is not None:
                    ok = elig & np.isfinite(e_eff)
                    if np.any(ok):
                        s_lo = np.maximum(0.0, -e_eff[ok])
                        s_hi = np.maximum(0.0, e_eff[ok])
                        self.aci_q_lo[ok] = np.clip(
                            self.aci_q_lo[ok] + self.aci_eta * ((s_lo > self.aci_q_lo[ok]).astype(np.float64) - self.aci_alpha),
                            0.0,
                            0.50,
                        )
                        self.aci_q_hi[ok] = np.clip(
                            self.aci_q_hi[ok] + self.aci_eta * ((s_hi > self.aci_q_hi[ok]).astype(np.float64) - self.aci_alpha),
                            0.0,
                            0.50,
                        )
                        self._aci_updates += 1

    def _effective_model_params(self, now_flag, outside_z, tm_now, mass_now, estimate=None):
        if not self.lag_heat_enabled:
            return super()._effective_model_params(now_flag, outside_z, tm_now, mass_now)

        load_m2 = self._mode_load(now_flag)
        g2 = self.gain
        tie2 = self.coupling
        pull2 = load_m2 + tie2 * mass_now

        if self.observer_mode == "m2_only":
            return g2, tie2, pull2

        w3 = self._current_w3()
        self.last_w3 = w3
        mode_f = 1.0 if now_flag else 0.0
        theta0_c = self.rls_theta[:, 0]
        theta5 = np.clip(self.rls_theta[:, 5], -0.45 * theta0_c, 0.45 * theta0_c)
        g3 = np.clip((theta0_c - theta5) / 1000.0, 0.25 * self.gain0, 3.5 * self.gain0)
        c_ext = self.rls_theta[:, 1] / 20.0
        c_am = self.rls_theta[:, 2] / 5.0
        u_lag = (
            self._compute_lag_heat(self.applied[-1], estimate)
            if (self.applied and estimate is not None)
            else np.zeros(self.nz, dtype=np.float64)
        )
        q_lag = (theta5 / 1000.0) * u_lag
        q_base = self.rls_theta[:, 3] + self.rls_theta[:, 4] * mode_f + self.rls_bias + q_lag
        tie3 = (c_ext + c_am) / np.maximum(g3, 1e-9)
        pull3 = (c_ext * outside_z + c_am * tm_now + q_base) / np.maximum(g3, 1e-9)

        g_eff = (1.0 - w3) * g2 + w3 * g3
        if not self.fix["phys_blend"]:
            tie_eff = (1.0 - w3) * tie2 + w3 * tie3
            pull_eff = (1.0 - w3) * pull2 + w3 * pull3
        else:
            tie_eff = ((1.0 - w3) * g2 * tie2 + w3 * g3 * tie3) / np.maximum(g_eff, 1e-9)
            pull_eff = ((1.0 - w3) * g2 * pull2 + w3 * g3 * pull3) / np.maximum(g_eff, 1e-9)
        return g_eff, tie_eff, pull_eff

    # -------------------------------------------------------------- L1b Margins
    def _compute_comfort_margins(self, hour, g_eff=None, tie_eff=None):
        """Return (margin_lo, margin_hi) per zone."""
        if not self.aci_margin_enabled:
            m = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            return m, m

        # Law-of-Total-Variance BMA predictive std
        w3 = self.last_w3
        if self.observer_mode == "m2_only":
            var_bma = np.maximum(self.mse_m2, 0.0)
        else:
            diff_sq = 0.0
            if self._last_e_m2 is not None and self._last_e_m3 is not None:
                diff = self._last_e_m2 - self._last_e_m3
                diff_sq = np.where(np.isfinite(diff), diff * diff, 0.0)
            var_bma = (1.0 - w3) * self.mse_m2 + w3 * self.mse_m3 + w3 * (1.0 - w3) * diff_sq
        sigma_bma = np.sqrt(np.maximum(var_bma, 0.0))

        # Exact total-stiffness 70 W occupant step: 70 / (1/g_eff + tie_eff + G_last)
        g_use = self.gain if g_eff is None else g_eff
        tie_use = self.coupling if tie_eff is None else tie_eff
        g_air_last = self.AIR_WK * np.maximum(self.last_flow, 0.0)
        stiffness_tot = 1.0 / np.maximum(g_use, 1e-9) + np.maximum(tie_use, 0.0) + g_air_last
        dt_occ = self.PERSON_W / np.maximum(stiffness_tot, 1.0)

        mid_hour = 0.5 * (float(self.day_start) + float(self.day_end))
        if hour < mid_hour:
            k_lo, k_hi = 0.25, 0.50
        else:
            k_lo, k_hi = 0.50, 0.25

        use_floor = self.aci_use_bma_floor or (self._aci_updates < 288)
        base_lo = np.maximum(self.aci_q_lo, sigma_bma) if use_floor else self.aci_q_lo
        base_hi = np.maximum(self.aci_q_hi, sigma_bma) if use_floor else self.aci_q_hi
        m_lo = np.clip(base_lo + k_lo * dt_occ, 0.02, 0.50)
        m_hi = np.clip(base_hi + k_hi * dt_occ, 0.02, 0.50)
        return m_lo, m_hi

    # -------------------------------------------------------------- L3a_v2
    def _ahu_dynamics_params(self, group, mode_f):
        """Extract 2-state dynamics for AHU `group` at given mode_f (0.0 night / 1.0 day)."""
        w3 = self._current_w3()[group]
        load2 = self._mode_load(bool(mode_f > 0.5))[group]
        g2 = self.gain[group]
        c_ext2 = np.zeros_like(g2)
        c_am2 = g2 * self.coupling[group]
        q02 = g2 * load2
        if self.observer_mode == "m2_only":
            return g2, c_ext2, c_am2, q02, np.full_like(g2, self.MASS_RATE), np.zeros_like(g2)

        if self.lag_heat_enabled:
            theta0_c = self.rls_theta[group, 0]
            theta5 = np.clip(self.rls_theta[group, 5], -0.45 * theta0_c, 0.45 * theta0_c)
            g3 = np.clip((theta0_c - theta5) / 1000.0, 0.25 * self.gain0[group], 3.5 * self.gain0[group])
        else:
            g3 = np.clip(self.rls_theta[group, 0] / 1000.0, 0.25 * self.gain0[group], 3.5 * self.gain0[group])
        c_ext3 = self.rls_theta[group, 1] / 20.0
        c_am3 = self.rls_theta[group, 2] / 5.0
        q03 = self.rls_theta[group, 3] + self.rls_theta[group, 4] * float(mode_f) + self.rls_bias[group]

        g = (1.0 - w3) * g2 + w3 * g3
        c_ext = (1.0 - w3) * c_ext2 + w3 * c_ext3
        c_am = (1.0 - w3) * c_am2 + w3 * c_am3
        q0 = (1.0 - w3) * q02 + w3 * q03
        am = (1.0 - w3) * self.MASS_RATE + w3 * self.alpha_m
        ame = w3 * self.alpha_me
        return g, c_ext, c_am, q0, am, ame

    def _solve_ahu_late_start_v2(self, a, group, ta0, tm0, comfort_lo_g, oat_now, water, max_flow_g, H):
        """Vectorized (3*B, Z_a) exact-reward minimum-expected-cost late-start optimizer."""
        t0 = time.perf_counter()
        g_n, c_ext_n, c_am_n, q0_n, am, ame = self._ahu_dynamics_params(group, mode_f=0.0)
        g_d, c_ext_d, c_am_d, q0_d, _, _ = self._ahu_dynamics_params(group, mode_f=1.0)

        keep_m = 1.0 - am - ame
        oat_c = float(oat_now) - self.late_start_oat_guard_k
        base_n = c_ext_n * oat_c + q0_n
        base_d = c_ext_d * oat_c + q0_d
        denom_off_n = 1.0 + c_ext_n + c_am_n
        denom_off_d = 1.0 + c_ext_d + c_am_d
        inv_g_off_n = denom_off_n / np.maximum(g_n, 1e-9)
        inv_g_off_d = denom_off_d / np.maximum(g_d, 1e-9)
        ame_oat = ame * oat_c

        area_g = self.area[group]
        area_w = area_g / max(float(area_g.sum()), 1e-9)
        inv_mf = 1.0 / np.maximum(max_flow_g, 0.01)
        tw0 = float(np.clip(water, 310.0, 350.0))
        recirc = self.RECIRCULATION_CAP
        oa_term = (1.0 - recirc) * oat_c
        w_const = self.COIL_WK * math.sqrt(20.0)
        air_wk = self.AIR_WK
        t_dis = self.DISCHARGE_LIMIT
        e_wt = self.ELECTRIC_WEIGHT
        inv_09 = (2.0 - recirc) / self.FAN_EFFICIENCY
        fl = None if self.standby_floor_k is None else float(self.standby_floor_k)

        # Quick check whether free-floating to 06:00 would arrive > 0.5 K cold
        ta_chk = ta0.copy()
        tm_chk = tm0.copy()
        for _ in range(H):
            ta_chk = (ta_chk + base_n + c_am_n * tm_chk) / denom_off_n
            tm_chk = keep_m * tm_chk + am * ta_chk + ame_oat
        cold_at_open = float(np.max(comfort_lo_g - ta_chk)) > 0.5

        # Build compact candidate lead grid L in [min_L..H] (B <= 6 -> M <= 18 for fast solve)
        # Never allow L=0 (zero preheat) when building would arrive > 0.5 K cold at 06:00
        min_lead = min(3, H) if cold_at_open else 0
        raw_leads = [min_lead, 3, 6, 12, 24, 36, H]
        leads = sorted({int(x) for x in raw_leads if min_lead <= int(x) <= H})
        if len(leads) > 6:
            interior = [int(round(x)) for x in np.linspace(max(min_lead, 3), max(3, H - 3), 4)]
            leads = sorted(set([min_lead, H] + [x for x in interior if min_lead < x < H]))

        B = len(leads)
        M = 3 * B  # modes: 0=paced, 1=mid_cap (<=800 Pa), 2=full_cap (<=2000 Pa)
        Z = group.size

        lead_arr = np.repeat(np.asarray(leads, dtype=np.int32), 3)  # (M,)
        mode_arr = np.tile(np.array([0, 1, 2], dtype=np.int32), B)  # (M,)
        start_arr = H - lead_arr  # step index t in [0..H] when preheat starts
        cap_p_arr = np.where(mode_arr == 1, self.late_start_mid_cap_pa, 2000.0)  # (M,)

        ta = np.broadcast_to(ta0, (M, Z)).copy()
        tm = np.broadcast_to(tm0, (M, Z)).copy()
        tw_m = np.full(M, tw0, dtype=np.float64)
        ta_at_start = ta.copy()
        total_energy = np.zeros(M, dtype=np.float64)
        total_comf = np.zeros(M, dtype=np.float64)

        W = self.late_start_post_window
        n_est = self._n_occ_est()
        c_comf = self.c0_comf_w_per_k * (10.0 * max(float(self.na), 1.0) / max(float(self.nz), 1.0))

        # Pre-reshape 1D vectors to (1, Z) once to cut inner-loop overhead
        g_n2, base_n2, c_am_n2 = g_n[None, :], base_n[None, :], c_am_n[None, :]
        denom_off_n2, inv_g_off_n2 = denom_off_n[None, :], inv_g_off_n[None, :]
        g_d2, base_d2, c_am_d2 = g_d[None, :], base_d[None, :], c_am_d[None, :]
        denom_off_d2, inv_g_off_d2 = denom_off_d[None, :], inv_g_off_d[None, :]
        keep_m2, am2, ame_oat2 = keep_m[None, :], am[None, :], ame_oat[None, :]
        inv_mf2, mf2 = inv_mf[None, :], max_flow_g[None, :]

        def vec_step(ta_m, tm_m, tw_v, tgt_m, active_m, p_cap_m, g_v, base_v, c_am_v, denom_off_v, inv_g_off_v):
            """Vectorized control + 2-state plant + PR #2 boiler tank inertia rollout."""
            ta_off = (ta_m + base_v + c_am_v * tm_m) / denom_off_v
            tm_next = keep_m2 * tm_m + am2 * ta_m + ame_oat2

            gap_req = np.maximum(tgt_m - ta_off, 0.0)
            need_run = active_m & np.any(gap_req > 1e-4, axis=1)
            if not np.any(need_run):
                tw_next = np.maximum(310.0, tw_v - 0.03 * (tw_v - 310.0))
                return ta_off, tm_next, tw_next, np.zeros(M, dtype=np.float64)

            t_ret = ta_m @ area_w  # (M,)
            t_sa = np.minimum(recirc * t_ret + oa_term, 305.0)  # (M,)
            q_net_req = gap_req * inv_g_off_v
            w_cap = w_const * np.maximum(tw_v - t_sa, 0.0)[:, None]  # (M, 1)
            denom_air = np.maximum(t_dis - tgt_m, 0.5)
            f_req = np.minimum(
                q_net_req / (air_wk * denom_air),
                w_cap / (air_wk * np.maximum(t_dis - t_sa[:, None], 0.5)),
            )
            ratio = np.max(f_req * inv_mf2, axis=1)  # (M,)
            p_raw = np.where(
                ratio <= 0.316227766,
                200.0,
                np.where(ratio >= 1.0, 2000.0, 2000.0 * ratio * ratio),
            )
            pressure = np.minimum(p_raw, p_cap_m)  # (M,)
            f_full = mf2 * np.sqrt(pressure[:, None] / 2000.0)
            damper = np.clip(f_req / np.maximum(f_full, 1e-6), self.DAMPER_FLOOR, 1.0)
            F = damper * f_full
            G_z = air_wk * F
            Q_coil = np.minimum(
                np.maximum(q_net_req + G_z * (tgt_m - t_sa[:, None]), 0.0),
                np.minimum(G_z * np.maximum(t_dis - t_sa[:, None], 0.0), w_cap),
            )
            ta_on = (ta_m + g_v * (G_z * t_sa[:, None] + Q_coil) + base_v + c_am_v * tm_m) / (
                denom_off_v + g_v * G_z
            )
            p_fan = np.sum(F, axis=1) * pressure * inv_09
            q_sum = np.sum(Q_coil, axis=1)
            step_e = np.where(need_run, e_wt * p_fan + q_sum, 0.0)
            ta_next = np.where(need_run[:, None], ta_on, ta_off)
            # Boiler tank warms up gradually (~20-30 min) only once coil demand activates
            boiler_on = need_run & (q_sum > 100.0)
            tw_next = np.where(
                boiler_on,
                tw_v + 0.25 * (340.0 - tw_v),
                np.maximum(310.0, tw_v - 0.03 * (tw_v - 310.0)),
            )
            return ta_next, tm_next, tw_next, step_e

        # Pre-06:00 rollout (t = 0 .. H-1)
        fl_vec = None if fl is None else np.full((M, Z), fl, dtype=np.float64)
        comfort_row = comfort_lo_g[None, :]
        raw_comfort_lo = float(self.comfort[0])
        p_full_vec = np.full(M, 2000.0, dtype=np.float64)

        for t in range(H):
            just_started = (t == start_arr) & (lead_arr > 0)
            if np.any(just_started):
                ta_at_start[just_started] = ta[just_started]
            in_preheat = (t >= start_arr) & (lead_arr > 0)

            # Target vector per candidate row
            if fl_vec is None:
                if not np.any(in_preheat):
                    # Pure 1D free-float step (skips full (M, Z) dispatch!)
                    ta = (ta + base_n2 + c_am_n2 * tm) / denom_off_n2
                    tm = keep_m2 * tm + am2 * ta + ame_oat2
                    tw_m = np.maximum(310.0, tw_m - 0.03 * (tw_m - 310.0))
                    continue
                tgt = np.broadcast_to(comfort_row, (M, Z)).copy()
                active = in_preheat
            else:
                tgt = fl_vec.copy()
                active = np.ones(M, dtype=bool)

            # Overwrite active preheat rows with mode-specific target
            if np.any(in_preheat):
                paced_rows = in_preheat & (mode_arr == 0)
                if np.any(paced_rows):
                    frac = ((t - start_arr[paced_rows] + 1.0) / np.maximum(lead_arr[paced_rows], 1.0))[:, None]
                    tgt[paced_rows] = np.minimum(
                        ta_at_start[paced_rows] + frac * (comfort_row - ta_at_start[paced_rows]),
                        comfort_row,
                    )
                direct_rows = in_preheat & (mode_arr != 0)
                if np.any(direct_rows):
                    tgt[direct_rows] = comfort_row

            p_cap_t = np.where(in_preheat, cap_p_arr, p_full_vec)
            ta, tm, tw_m, e_step = vec_step(
                ta, tm, tw_m, tgt, active, p_cap_t, g_n2, base_n2, c_am_n2, denom_off_n2, inv_g_off_n2
            )
            total_energy += e_step

        # Post-06:00 rollout (m = 0 .. W-1): penalize arrival state BEFORE daytime step!
        tgt_day = np.broadcast_to(comfort_row, (M, Z))
        active_day = np.ones(M, dtype=bool)
        for m in range(W):
            p_any_m = 1.0 - (35.0 / 36.0) ** ((m + 1) * n_est)
            delta = np.maximum(raw_comfort_lo - ta, 0.0)
            # Exact simulator piecewise penalty (linear up to 5 K, quadratic above 5 K)
            phi = np.minimum(delta, 5.0) + np.maximum(delta - 5.0, 0.0) ** 2 / 5.0
            total_comf += p_any_m * c_comf * np.sum(phi, axis=1)
            ta, tm, tw_m, e_step = vec_step(
                ta, tm, tw_m, tgt_day, active_day, p_full_vec, g_d2, base_d2, c_am_d2, denom_off_d2, inv_g_off_d2
            )
            total_energy += e_step

        obj = total_energy + total_comf
        best_idx = int(np.argmin(obj))
        best_start = int(start_arr[best_idx])
        best_mode_id = int(mode_arr[best_idx])
        mode_names = ("paced", "mid_cap", "full_cap")
        best_mode = mode_names[best_mode_id]

        self._l3v2_mode_picks[best_mode] += 1
        self._l3v2_sched_ms_total += (time.perf_counter() - t0) * 1000.0
        self._l3v2_sched_calls += 1
        return {
            "start_abs": self.k + best_start,
            "end_abs": self.k + H,
            "mode": best_mode,
            "solved_step": self.k,
            "solved_oat": float(oat_now),
        }

    # -------------------------------------------------------------- Targets
    def _targets_per_ahu(self, obs, estimate, hour, day, outside, water, max_flow, g_eff=None, tie_eff=None):
        # Fast path: when all Direction B target/margin/hygiene flags are OFF, stay 100% bit-exact to Phase A
        if (
            (not self.aci_margin_enabled)
            and (not self.binomial_holiday_enabled)
            and (not self.late_start_v2_enabled)
            and (not self.evening_trim_enabled)
        ):
            self._l3v2_ahu_pressure_cap[:] = np.inf
            return super()._targets_per_ahu(obs, estimate, hour, day, outside, water, max_flow)

        self._l3v2_ahu_pressure_cap[:] = np.inf
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        self.last_comfort_now = bool(now)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        m_lo, m_hi = self._compute_comfort_margins(hour, g_eff=g_eff, tie_eff=tie_eff)
        comfort_low = self.comfort[0] + m_lo
        comfort_high = self.comfort[1] - m_hi
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        # H2: Phase-aligned evening trim (action at 18:55 governs T(19:00) where comfort_mode_now == 0)
        evening_trimmed = bool(
            self.evening_trim_enabled
            and now
            and (hour < self.day_end)
            and ((self.day_end - hour) <= (1.0 / 12.0 + 1e-3))
        )
        if evening_trimmed:
            self._h2_trim_steps += 1
            self.last_release_active = False
            self.last_released_mask = np.zeros(self.nz, dtype=bool)
            engaged_ahu = np.zeros(self.na, dtype=bool)
            low, high = idle_low, idle_high
            if self.standby_floor_k is not None:
                floor_low = np.full(self.nz, self.standby_floor_k)
                low = floor_low
                for a, group in enumerate(self.members):
                    if group.size and np.any(estimate[group] < floor_low[group] + 1.0):
                        engaged_ahu[a] = True
            return low, high, False, engaged_ahu

        if now:
            self._l3v2_plan_cache.clear()
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            confirm_h = self._holiday_confirm_hours()
            empty = np.isfinite(count) and count == 0.0 and elapsed >= confirm_h
            if empty:
                if self.binomial_holiday_enabled and elapsed < self.EMPTY_CONFIRM_HOURS:
                    self._l2a_holiday_steps += 1
                self.last_release_active = False
                self.last_released_mask = np.zeros(self.nz, dtype=bool)
                engaged_ahu = np.zeros(self.na, dtype=bool)
                low, high = idle_low, idle_high
                if self.standby_floor_k is not None:
                    floor_low = np.full(self.nz, self.standby_floor_k)
                    low = floor_low
                    for a, group in enumerate(self.members):
                        if group.size and np.any(estimate[group] < floor_low[group] + 1.0):
                            engaged_ahu[a] = True
                return low, high, True, engaged_ahu

            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.stats["released_zone_steps"] += int(gone.sum())
                self.last_release_active = True
                self.last_released_mask = gone.copy()
            else:
                self.last_release_active = False
                self.last_released_mask = np.zeros(self.nz, dtype=bool)
            return low, high, True, np.ones(self.na, dtype=bool)

        # Unoccupied / Pre-morning window
        self.last_release_active = False
        self.last_released_mask = np.zeros(self.nz, dtype=bool)
        wait = self._hours_to_start(hour, day)

        if not self.late_start_v2_enabled:
            gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
            lead = float(
                np.clip(
                    (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scale,
                    self.LEAD_MIN_HOURS,
                    self.LEAD_MAX_HOURS,
                )
            )
            if wait <= lead:
                self.morning_checked = False
                steps_left = max(1.0, wait * 12.0 - 3.0)
                low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
                high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
                return np.minimum(low, comfort_low), np.maximum(high, comfort_high), False, np.ones(self.na, dtype=bool)
            engaged_ahu = np.zeros(self.na, dtype=bool)
            low, high = idle_low, idle_high
            if self.standby_floor_k is not None:
                floor_low = np.full(self.nz, self.standby_floor_k)
                low = floor_low
                for a, group in enumerate(self.members):
                    if group.size and np.any(estimate[group] < floor_low[group] + 1.0):
                        engaged_ahu[a] = True
            return low, high, False, engaged_ahu

        # --- L3a_v2 Per-AHU Vectorized Minimum-Expected-Reward Late-Start ---
        global_heat_gap = float(np.max(comfort_low - estimate))
        if global_heat_gap > 10.0:
            max_wait = self.late_start_cold_ext_h
            if self.late_start_max_wait_h < wait <= max_wait:
                self._l3v2_monday_exts += 1
        else:
            max_wait = self.late_start_max_wait_h

        if wait > max_wait:
            self._l3v2_plan_cache.clear()

        low = idle_low.copy()
        high = idle_high.copy()
        engaged_ahu = np.zeros(self.na, dtype=bool)
        if self.standby_floor_k is not None:
            low[:] = self.standby_floor_k
            for a, group in enumerate(self.members):
                if group.size and np.any(estimate[group] < self.standby_floor_k + 1.0):
                    engaged_ahu[a] = True

        tm_now = getattr(self, "_tm_now_est", self.mass)
        H_rem = max(1, int(round(wait * 12.0)))
        period = max(self.na, 6)
        solved_this_step = 0

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            gap_heat_a = float(np.max(comfort_low[group] - estimate[group]))
            gap_cool_a = float(np.max(estimate[group] - comfort_high[group]))

            # Warm / cooling pre-morning fallback: exact nmindui baseline pre-conditioning
            if gap_heat_a <= 0.25 or float(outside[a]) >= 288.15:
                gap_a = max(gap_heat_a, gap_cool_a, 0.0)
                lead_c = float(
                    np.clip(
                        (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * gap_a) * self.lead_scale,
                        self.LEAD_MIN_HOURS,
                        self.LEAD_MAX_HOURS,
                    )
                )
                # Trim only the minimum lead on warm mornings with no heating deficit.
                # Leave the gap-dependent recovery time intact for larger loads.
                if self.cooling_trim_steps and gap_heat_a <= 0 and outside[a] >= 288.15:
                    lead_c = max(
                        lead_c - self.cooling_trim_steps / 12.0,
                        min(lead_c, (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * gap_a) * self.lead_scale),
                    )
                if wait <= lead_c:
                    self.morning_checked = False
                    engaged_ahu[a] = True
                    steps_left = max(1.0, wait * 12.0 - 3.0)
                    ramp_lo = np.where(
                        estimate[group] < comfort_low[group],
                        estimate[group] + (comfort_low[group] - estimate[group]) / steps_left,
                        comfort_low[group],
                    )
                    ramp_hi = np.where(
                        estimate[group] > comfort_high[group],
                        estimate[group] - (estimate[group] - comfort_high[group]) / steps_left,
                        comfort_high[group],
                    )
                    low[group] = np.minimum(ramp_lo, comfort_low[group])
                    high[group] = np.maximum(ramp_hi, comfort_high[group])
                continue

            if not (0.0 < wait <= max_wait):
                continue

            plan = self._l3v2_plan_cache.get(a)
            already_started = (plan is not None) and (self.k >= plan["start_abs"])
            # Strictly <= 1 AHU replans per step on any building (prevents 8-12 AHU stampedes)
            stagger_hit = (self.k % period) == a
            urgent_init = (plan is None) and (wait <= 1.0)
            stale = (
                urgent_init
                or (plan is None and stagger_hit)
                or ((plan is not None) and (not already_started) and stagger_hit and (self.k > plan["solved_step"]))
                or ((plan is not None) and (abs(float(outside[a]) - plan["solved_oat"]) > 3.0) and (solved_this_step == 0))
                or ((plan is not None) and (self.k >= plan["end_abs"]) and (solved_this_step == 0))
            )
            if stale and H_rem >= 1 and (solved_this_step == 0 or urgent_init):
                plan = self._solve_ahu_late_start_v2(
                    a, group, estimate[group], tm_now[group],
                    comfort_low[group], float(outside[a]), water, max_flow[group], H_rem,
                )
                self._l3v2_plan_cache[a] = plan
                solved_this_step += 1

            if plan is None:
                continue

            if self.k >= plan["start_abs"]:
                self.morning_checked = False
                engaged_ahu[a] = True
                high[group] = comfort_high[group]
                if plan["mode"] == "paced":
                    steps_left = max(1.0, float(plan["end_abs"] - self.k))
                    ramp_lo = np.where(
                        estimate[group] < comfort_low[group],
                        estimate[group] + (comfort_low[group] - estimate[group]) / steps_left,
                        comfort_low[group],
                    )
                    low[group] = np.minimum(ramp_lo, comfort_low[group])
                elif plan["mode"] == "mid_cap":
                    low[group] = comfort_low[group]
                    self._l3v2_ahu_pressure_cap[a] = self.late_start_mid_cap_pa
                else:
                    low[group] = comfort_low[group]

        return low, high, False, engaged_ahu

    # -------------------------------------------------------------- Dispatch
    def _dispatch_eff(
        self, group, temp, low, high, gain, tie, pull, outside, water, max_flow, engaged, max_pressure_cap=None
    ):
        if max_pressure_cap is None or not np.isfinite(max_pressure_cap):
            return super()._dispatch_eff(group, temp, low, high, gain, tie, pull, outside, water, max_flow, engaged)

        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum()),
        }
        if cost_off <= 0.0 or not engaged:
            return off

        p_mask = self.grid_p <= (float(max_pressure_cap) + 1e-6)
        if not np.any(p_mask):
            return super()._dispatch_eff(group, temp, low, high, gain, tie, pull, outside, water, max_flow, engaged)

        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        p, s, r = self.grid_p[p_mask], self.grid_s[p_mask], self.grid_r[p_mask]
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(
            nl + g_heat * (lo - supply), 0.0,
            np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap),
        )
        cool = least * (supply - hi) > nh
        g_cool = np.where(
            supply < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
            np.where(supply < temp[None, :], full, least),
        )
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = self.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1) + self.COMFORT_W_PER_K * miss.sum(axis=1)
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {
            "run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
            "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best], "miss": float(miss[best].sum()),
        }

    def _can_night_flush_ahu(self, a, group, estimate, outside_a, wait, now, engaged_a):
        if (not self.night_flush_enabled) or now or engaged_a or (not self._prev_day_cooling_net):
            return False
        if not (0.0 < wait <= 4.0):
            return False
        if float(outside_a) >= 304.0:
            return False
        t_g = estimate[group]
        c_lo = float(self.comfort[0])
        if float(np.min(t_g)) <= c_lo + 0.5:
            return False
        if float(np.mean(t_g)) - float(outside_a) <= 3.22:
            return False
        return bool(np.any(t_g > c_lo + 1.0))

    # -------------------------------------------------------------- Main step
    def _decide(self, obs):
        # Fast path when all Direction B runtime extensions are OFF -> bit-exact to ScaleAdaptive2StatePolicy
        if (
            (not self.lag_heat_enabled)
            and (not self.aci_margin_enabled)
            and (not self.binomial_holiday_enabled)
            and (not self.late_start_v2_enabled)
            and (not self.evening_trim_enabled)
            and (not self.night_flush_enabled)
        ):
            return super()._decide(obs)

        obs = np.asarray(obs, dtype=float).reshape(-1)
        self._update_regime(obs)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False
        hour, day = self._clock(obs)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)

        outside = np.array([
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ])
        outside_z = outside[self.zone_ahu] if self.na > 0 else np.full(self.nz, 290.0)
        self._last_outside_obs = outside_z.copy()
        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        # Bridge the 1-step sensor reading delay
        est_m2 = reading
        if self.applied:
            est_m2 = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            est_m2 = np.clip(est_m2, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (est_m2 - self.mass)

        if self.observer_mode == "m2_only":
            estimate = est_m2
            tm_now = mass_now
        else:
            tm_now = self.x_kf[:, 1] if self.x_kf is not None else mass_now
            if self.applied and self.applied_oat:
                rec1 = self.applied[-1]
                oat1 = self.applied_oat[-1]
                u_lag_bridge = None
                if self.lag_heat_enabled:
                    rec2 = self.applied[-2] if len(self.applied) >= 2 else None
                    u_lag_bridge = self._compute_lag_heat(rec2, reading)
                est_m3, tm_next_m3, _, _, _ = self._m3_step_state(
                    reading, tm_now, rec1[0], rec1[1], rec1[2], oat1, 1.0 if rec1[3] else 0.0, u_lag=u_lag_bridge
                )
                est_m3 = np.clip(est_m3, reading - 6.0, reading + 6.0)
                w3 = self._current_w3()
                estimate = (1.0 - w3) * est_m2 + w3 * est_m3
                tm_now = tm_next_m3
            else:
                estimate = est_m2

        self._tm_now_est = tm_now
        g_eff, tie_eff, pull_eff = self._effective_model_params(
            now_flag, outside_z, tm_now, mass_now, estimate=estimate
        )
        low, high, now, engaged_ahu = self._targets_per_ahu(
            obs, estimate, hour, day, outside, water, max_flow, g_eff=g_eff, tie_eff=tie_eff
        )
        self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())

        # Record ACI eligibility mask for this step (only occupied non-released comfort steps!)
        if self.aci_margin_enabled:
            count_val = float(obs[self.count_col]) if self.count_col is not None else 1.0
            elapsed = (hour - self.day_start) % 24.0
            empty_now = np.isfinite(count_val) and count_val == 0.0 and elapsed >= self._holiday_confirm_hours()
            elig_now = np.full(self.nz, bool(now and (not empty_now)), dtype=bool) & (~self.last_released_mask)
            self._aci_elig_q.append(elig_now)
            if len(self._aci_elig_q) > 4:
                del self._aci_elig_q[0]

        # Latch prior-day net cooling vs heating when transitioning out of daytime
        if self._prev_now_flag and (not now_flag):
            self._prev_day_cooling_net = self._day_chiller_wh > self._day_reheat_wh
            self._day_chiller_wh = 0.0
            self._day_reheat_wh = 0.0
        self._prev_now_flag = now_flag

        wait = self._hours_to_start(hour, day) if not now else 0.0
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)
        step_chiller_w = 0.0

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            if self._can_night_flush_ahu(a, group, estimate, float(outside[a]), wait, now, bool(engaged_ahu[a])):
                # H3: Direct free-cooling night flush branch (chiller OFF, P=200 Pa, r=0, per-zone damper)
                c_lo = float(self.comfort[0])
                damper_g = np.where(estimate[group] > c_lo + 1.0, 1.0, self.DAMPER_FLOOR)
                full_200 = self.AIR_WK * max_flow[group] * math.sqrt(200.0 / self.DESIGN_PRESSURE)
                cond_g = damper_g * full_200
                plan = {
                    "run": 1,
                    "pressure": 200.0,
                    "setpoint": 305.0,
                    "recirc": 0.0,
                    "damper": damper_g,
                    "conductance": cond_g,
                    "supply": np.full(group.size, float(outside[a])),
                    "coil": np.zeros(group.size),
                    "miss": 0.0,
                }
                self._h3_flush_ahu_steps += 1
            else:
                p_cap = float(self._l3v2_ahu_pressure_cap[a]) if self.late_start_v2_enabled else None
                plan = self._dispatch_eff(
                    group, estimate[group], low[group], high[group],
                    g_eff[group], tie_eff[group], pull_eff[group],
                    float(outside[a]), water, max_flow[group], bool(engaged_ahu[a]),
                    max_pressure_cap=p_cap,
                )
                if plan["run"] and now_flag:
                    weights = self.last_flow[group]
                    back = float(np.sum(weights * estimate[group]) / max(np.sum(weights), 1e-9))
                    mixed = plan["recirc"] * back + (1.0 - plan["recirc"]) * float(outside[a])
                    step_chiller_w += float(np.sum(plan["conductance"])) * max(mixed - float(plan["supply"][0]), 0.0) / self.COOLING_COP

            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]

        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip(np.max(want) ** 2 * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz)
            self.heat_clock += 1
        delivered = np.minimum(
            self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        if now_flag:
            self._day_chiller_wh += step_chiller_w / 12.0
            self._day_reheat_wh += float(np.sum(delivered)) / 12.0

        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)
        if self.water_slot:
            if pressure > 9.0:
                self.boost_until = self.k + 36
            target = self.HOT_WATER_IDLE
            if self.heat_clock < 24:
                if self.k < self.boost_until:
                    target = self.HOT_WATER_BOOST
                elif self.hot_water_oar_enabled:
                    oat_mean = float(np.mean(outside))
                    target = float(np.clip(332.0 - 0.8 * (oat_mean - 270.0), 320.0, 336.0))
                else:
                    target = self.HOT_WATER_ACTIVE
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)

        if self.occ_innov_source == "m2_slow":
            est_slow = reading
            if self.applied and self._slow_applied_mass:
                rec1 = self.applied[-1]
                m1 = self._slow_applied_mass[-1]
                tot1 = self._slow_load + (self._slow_mode_step if rec1[3] else 0.0)
                est_slow = (
                    reading
                    + self._slow_gain * (rec1[2] + rec1[0] * rec1[1] + self._slow_coupling * m1 + tot1)
                ) / (1.0 + self._slow_gain * (rec1[0] + self._slow_coupling))
                est_slow = np.clip(est_slow, reading - 6.0, reading + 6.0)
            slow_mass_now = self._slow_mass + self._SLOW_MASS_RATE * (est_slow - self._slow_mass)
            self._slow_applied_mass.append(slow_mass_now)
            if len(self._slow_applied_mass) > 4:
                del self._slow_applied_mass[0]

        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        self.applied_oat.append(outside_z.copy())
        if len(self.applied) > 4:
            del self.applied[0]
        if len(self.applied_oat) > 4:
            del self.applied_oat[0]

        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {
            "continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": discrete.astype(np.int32),
        }

    def experiment_diagnostics(self):
        out = super().experiment_diagnostics()
        out["dirb_l1_joseph"] = 1.0 if self.l1_joseph_enabled else 0.0
        out["dirb_l1a_lag"] = 1.0 if self.lag_heat_enabled else 0.0
        out["dirb_l1b_aci"] = 1.0 if self.aci_margin_enabled else 0.0
        out["dirb_l2a_binom"] = 1.0 if self.binomial_holiday_enabled else 0.0
        out["dirb_l3a_v2"] = 1.0 if self.late_start_v2_enabled else 0.0
        out["dirb_aci_q_lo_mean"] = float(np.mean(self.aci_q_lo))
        out["dirb_aci_q_hi_mean"] = float(np.mean(self.aci_q_hi))
        out["dirb_aci_updates"] = float(self._aci_updates)
        out["dirb_l3v2_calls"] = float(self._l3v2_sched_calls)
        out["dirb_l3v2_ms_per_call"] = float(self._l3v2_sched_ms_total / max(self._l3v2_sched_calls, 1))
        out["dirb_l3v2_ms_amortized"] = float(self._l3v2_sched_ms_total / max(self.k, 1))
        out["dirb_l3v2_picks_paced"] = float(self._l3v2_mode_picks["paced"])
        out["dirb_l3v2_picks_mid_cap"] = float(self._l3v2_mode_picks["mid_cap"])
        out["dirb_l3v2_picks_full_cap"] = float(self._l3v2_mode_picks["full_cap"])
        out["dirb_l3v2_monday_exts"] = float(self._l3v2_monday_exts)
        out["dirb_h2_trim_steps"] = float(self._h2_trim_steps)
        out["dirb_h3_flush_ahu_steps"] = float(self._h3_flush_ahu_steps)
        out["dirb_l2a_holiday_steps"] = float(self._l2a_holiday_steps)
        if self.lag_heat_enabled:
            out["dirb_theta5_mean"] = float(np.mean(self.rls_theta[:, 5]))
            out["dirb_theta5_abs_mean"] = float(np.mean(np.abs(self.rls_theta[:, 5])))
        return out


class RegimeDirectionBPolicy(_RegimeSwitching, DirectionBPolicy):
    """DirectionBPolicy + RegimeHBD weather-regime switching via `_update_regime(obs)`."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, Any] | None = None,
        occ_enabled: bool = True,
        occ_innov_source: str = "m2_slow",
        **kwargs,
    ) -> None:
        self._regime_configure(REGIME_PARAMS if params is None else params)
        super().__init__(
            building_meta_data,
            action_spec=action_spec,
            occ_enabled=occ_enabled,
            occ_innov_source=occ_innov_source,
            **kwargs,
        )

    def _reapply_dirb_overrides(self) -> None:
        if self.electric_weight_override is not None:
            self.ELECTRIC_WEIGHT = self.electric_weight_override
        if self.occ_release_cold_k is not None:
            self.OCC_RELEASE_COLD = self.occ_release_cold_k

    def reset(self):
        super().reset()
        self._regime_reset()
        self._reapply_dirb_overrides()

    def _switch(self, regime: str) -> None:
        old_zone_j = self.ZONE_J_PER_M2K
        super()._switch(regime)
        self._reapply_dirb_overrides()
        ratio = old_zone_j / self.ZONE_J_PER_M2K
        if self.fix["gain_prior"] and ratio != 1.0:
            self.g_prior = self.gain0 * 1000.0
            self.theta0[:, 0] = self.g_prior
            self.rls_theta[:, 0] = np.clip(self.rls_theta[:, 0] * ratio, 0.25 * self.g_prior, 3.5 * self.g_prior)

    def _update_regime(self, obs):
        self._regime_step(obs)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), **self._regime_diagnostics()}
