from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class DeviceParams:
    # Parametric route inputs
    p1: float      # 1Q error-per-gate
    p2: float      # 2Q error-per-gate
    g1: float      # avg 1Q gates per cycle
    g2: float      # avg 2Q gates per cycle
    tau_cyc: float # cycle time
    T1: float      # relaxation time
    T2: float      # dephasing time (incl. T1 contribution)


def tphi_from_t1_t2(T1: float, T2: float) -> float:
    # From 1/T2 = 1/(2T1) + 1/Tphi  ->  Tphi = 1 / (1/T2 - 1/(2T1)).
    denom = (1.0 / T2) - (1.0 / (2.0 * T1))
    if denom <= 0:
        return float("inf")
    return 1.0 / denom


def cycle_survival(params: DeviceParams) -> float:
    # 1 - eps_cyc ≈ (1-p1)^g1 (1-p2)^g2 exp(-tau/T1) exp(-tau/Tphi)
    Tphi = tphi_from_t1_t2(params.T1, params.T2)
    gate_term = (1.0 - params.p1) ** params.g1 * (1.0 - params.p2) ** params.g2
    relax_term = math.exp(-params.tau_cyc / params.T1) if params.T1 > 0 else 0.0
    deph_term = math.exp(-params.tau_cyc / Tphi) if math.isfinite(Tphi) and Tphi > 0 else 1.0
    return gate_term * relax_term * deph_term


def epsilon_eff_from_layers(eps_layers: Iterable[float]) -> float:
    # eps_eff := 1 - exp( (1/D) sum_l ln(1 - eps_l) )
    vals = list(eps_layers)
    if not vals:
        raise ValueError("eps_layers must be non-empty")
    s = 0.0
    for e in vals:
        if e >= 1.0:
            return 1.0
        s += math.log(max(1e-15, 1.0 - e))
    avg = s / len(vals)
    return 1.0 - math.exp(avg)


def epsilon_eff_parametric(params: DeviceParams, D: int) -> float:
    surv = cycle_survival(params)
    eps_cyc = 1.0 - surv
    return epsilon_eff_from_layers([eps_cyc] * max(1, int(D)))


def epsilon_eff_depth_sweep(depths: Iterable[int], survivals: Iterable[float]) -> float:
    # Fit ln(P_surv) ≈ -lambda D  -> eps_eff = 1 - exp(-lambda)
    ds = list(depths)
    ps = list(survivals)
    if len(ds) != len(ps) or len(ds) < 2:
        raise ValueError("Need >=2 matched (depth, survival) points.")
    xs, ys = [], []
    for d, p in zip(ds, ps):
        if d <= 0 or p <= 0:
            continue
        xs.append(d)
        ys.append(math.log(p))
    if len(xs) < 2:
        raise ValueError("Not enough valid points after filtering.")
    n = len(xs)
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    num = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
    den = sum((x - xbar) ** 2 for x in xs)
    b = num / den if den > 0 else 0.0
    lam = -b
    return 1.0 - math.exp(-lam)
