"""Exchange rates of the challenge reward, computed from the shipped reward code.

Answers, per AHU-normalised building (the reward's energy denominators scale
with the number of air handlers K):

  * what one kW of electricity / of boiler gas costs in score per step, by hour;
  * what 1 K of comfort shortfall for every present occupant costs per step;
  * the "cold-delivery law": gas burned per watt of net heat delivered to a
    zone when the reheat coil discharges at its 308.15 K cap and the AHU mixes
    30 % outside air, as a function of zone and outdoor temperature.

Run from the starter-kit root:  python /path/to/reward_economics.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from smart_buildings.smart_control.reward.electricity_energy_cost import ElectricityEnergyCost  # noqa: E402
from smart_buildings.smart_control.reward.natural_gas_energy_cost import NaturalGasEnergyCost  # noqa: E402

E_MAX_PER_AHU = 80_000.0     # W, max_electricity_rate per AHU in every config
G_MAX_PER_AHU = 205_000.0    # W, max_natural_gas_rate per AHU
W_E, W_C, W_P = 0.2, 0.2, 0.6
DT = pd.Timedelta(minutes=5)


def per_kw(ts: pd.Timestamp, K: int = 1) -> tuple[float, float]:
    """Score cost per step of 1 kW electricity and 1 kW gas (building with K AHUs)."""
    e, g = ElectricityEnergyCost(), NaturalGasEnergyCost()
    end = ts + DT
    cmax = e.cost(ts, end, E_MAX_PER_AHU * K) + g.cost(ts, end, G_MAX_PER_AHU * K)
    kmax = e.carbon(ts, end, E_MAX_PER_AHU * K) + g.carbon(ts, end, G_MAX_PER_AHU * K)
    elec = W_E * e.cost(ts, end, 1000.0) / cmax + W_C * e.carbon(ts, end, 1000.0) / kmax
    gas = W_E * g.cost(ts, end, 1000.0) / cmax + W_C * g.carbon(ts, end, 1000.0) / kmax
    return elec, gas


def main() -> None:
    print("== score per step for 1 kW sustained, building with K = 1 AHU (divide by K) ==")
    rows = []
    for month, day in ((1, 9), (7, 10)):           # a winter and a summer Monday
        for hour in (3, 6, 10, 14, 18, 22):
            ts = pd.Timestamp(2023, month, day, hour)
            e, g = per_kw(ts)
            rows.append((ts.strftime("%b %a %H:00"), e, g, e / g))
    df = pd.DataFrame(rows, columns=["time", "elec_per_kW", "gas_per_kW", "elec/gas"])
    print(df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\n== comfort: every present occupant 1 K outside the band ==")
    print(f"  per-step cost = {W_P} * 1/5 = {W_P / 5:.3f} (independent of headcount: regret is averaged over present people)")
    e, g = per_kw(pd.Timestamp(2023, 1, 9, 10))
    print(f"  = {W_P / 5 / g:,.0f} kW of gas per AHU, or {W_P / 5 / e:,.0f} kW of electricity per AHU (winter 10:00)")
    print(f"  0.1 K for everyone = {W_P / 50:.3f} per step (the whole Fairbanks mean loss of a strong controller is ~0.04)")

    print("\n== cold-delivery law: gas per W of net zone heat, discharge capped at 308.15 K, 30 % outside air ==")
    t_dis = 308.15
    zones = [283.15, 288.15, 291.15, 294.15]
    outs = [-40, -25, -10, 0, 10]
    tab = pd.DataFrame(index=[f"T_out {o:+d} C" for o in outs],
                       columns=[f"T_zone {z - 273.15:.0f} C" for z in zones], dtype=float)
    for o in outs:
        for z in zones:
            to = o + 273.15
            tab.loc[f"T_out {o:+d} C", f"T_zone {z - 273.15:.0f} C"] = 1.0 + 0.3 * (z - to) / (t_dis - z)
    print(tab.round(2).to_string())


if __name__ == "__main__":
    main()
