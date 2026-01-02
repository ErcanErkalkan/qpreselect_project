from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

from .grover import GroverParams, k_star, survival


def coprime_candidates(N: int) -> List[int]:
    return [a for a in range(2, N - 1) if math.gcd(a, N) == 1]


def multiplicative_order(a: int, N: int) -> int | None:
    x = 1
    for r in range(1, N):
        x = (x * a) % N
        if x == 1:
            return r
    return None


def shor_postprocess_good(a: int, N: int) -> bool:
    if math.gcd(a, N) != 1:
        return False
    r = multiplicative_order(a, N)
    if r is None or r % 2 == 1:
        return False
    ar2 = pow(a, r // 2, N)
    if ar2 in (1, N - 1):
        return False
    p = math.gcd(ar2 - 1, N)
    q = math.gcd(ar2 + 1, N)
    if p in (1, N) or q in (1, N):
        return False
    return True


def factoring_stats(N: int, r_max: int) -> Dict[str, float]:
    A = coprime_candidates(N)
    good = [a for a in A if shor_postprocess_good(a, N)]
    marked = [a for a in good if (multiplicative_order(a, N) or 10**9) <= r_max]
    return {
        "N": N,
        "n": int(math.ceil(math.log2(N))),
        "A_size": len(A),
        "G_size": len(marked),
        "M_over_N": len(marked) / len(A) if A else 0.0,
        "P_good": len(good) / len(A) if A else 0.0,
    }


@dataclass(frozen=True)
class ShorProxyParams:
    delta: float  # D_shor(t,n)=delta*t*n^2


def D_shor(t: int, n: int, delta: float) -> int:
    return int(round(float(delta) * float(t) * float(n) * float(n)))


def expected_times(
    *,
    N: int,
    r_max: int,
    eps_eff: float,
    gp: GroverParams,
    T_verify: float,
    sp: ShorProxyParams,
    conditional_shor: bool,
) -> Dict[str, float]:
    st = factoring_stats(N, r_max)
    n = int(st["n"])
    marked_fraction = float(st["M_over_N"])
    P_good = float(st["P_good"])

    ks = k_star(marked_fraction, eps_eff, gp, T_verify)
    k = int(ks["k"])
    pk = float(ks["p_k"])

    t_base = 2 * n
    t_small = int(math.ceil(2 * math.log2(r_max)))

    D_base = D_shor(t_base, n, sp.delta)
    D_small = D_shor(t_small, n, sp.delta)

    T_shor = D_base * gp.tau
    T_shor_p = D_small * gp.tau

    P_shor = survival(eps_eff, D_base)
    P_shor_p = survival(eps_eff, D_small)

    T_G = gp.T_prep + k * gp.T_iter

    if conditional_shor:
        C_fac = T_G + T_verify + pk * T_shor_p
    else:
        C_fac = T_G + T_verify + T_shor_p

    S_fac = pk * P_shor_p
    E_fac = C_fac / S_fac if S_fac > 0 else float("inf")

    C_base = gp.T_prep + T_verify + T_shor
    S_base = P_good * P_shor
    E_base = C_base / S_base if S_base > 0 else float("inf")

    C_B2 = gp.T_prep + T_verify + T_shor_p
    S_B2 = marked_fraction * P_shor_p
    E_B2 = C_B2 / S_B2 if S_B2 > 0 else float("inf")

    return {
        **st,
        "eps_eff": eps_eff,
        "r_max": r_max,
        "k_star": k,
        "p_k": pk,
        "D_shor_base": D_base,
        "D_shor_small": D_small,
        "P_shor": P_shor,
        "P_shor_small": P_shor_p,
        "E_fac": E_fac,
        "E_base": E_base,
        "E_B2": E_B2,
        "ratio_fac_over_base": E_fac / E_base if E_base > 0 else float("inf"),
        "ratio_fac_over_B2": E_fac / E_B2 if E_B2 > 0 else float("inf"),
    }
