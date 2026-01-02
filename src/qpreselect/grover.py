from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class GroverParams:
    tau: float
    D_prep: int
    D_iter: int
    D_max: int
    T_oracle_frac: float = 0.5

    @property
    def T_prep(self) -> float:
        return self.D_prep * self.tau

    @property
    def T_iter(self) -> float:
        return self.D_iter * self.tau


def survival(eps_eff: float, D: int) -> float:
    return (1.0 - eps_eff) ** max(0, int(D))


def grover_hit_probability(k: int, marked_fraction: float, eps_eff: float, D_prep: int, D_iter: int) -> float:
    # p_k ≈ (1 - eps_eff)^{D_prep + k D_iter} * sin^2((2k+1) theta), sin^2(theta)=marked_fraction
    if marked_fraction <= 0:
        return 0.0
    if marked_fraction >= 1:
        return 1.0
    theta = math.asin(math.sqrt(marked_fraction))
    Dk = D_prep + k * D_iter
    amp = math.sin((2 * k + 1) * theta) ** 2
    return survival(eps_eff, Dk) * amp


def k_star(marked_fraction: float, eps_eff: float, gp: GroverParams, T_verify: float) -> Dict[str, float]:
    # k* = argmax_{D(k) <= D_max} p_k / (T_prep + k T_iter + T_verify)
    best = {"k": 0, "score": -1.0, "p_k": 0.0, "cost": gp.T_prep + T_verify}
    k = 0
    while gp.D_prep + k * gp.D_iter <= gp.D_max:
        pk = grover_hit_probability(k, marked_fraction, eps_eff, gp.D_prep, gp.D_iter)
        cost = gp.T_prep + T_verify + k * gp.T_iter
        score = pk / cost if cost > 0 else 0.0
        if score > best["score"]:
            best = {"k": k, "score": score, "p_k": pk, "cost": cost}
        k += 1
    return best
