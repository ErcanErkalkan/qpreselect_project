from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Iterable, Tuple, Dict, List

def gcd(a: int, b: int) -> int:
    return math.gcd(a, b)

def order_mod(a: int, N: int, *, max_steps: int = 100000) -> int:
    """
    Multiplicative order ord_N(a) for gcd(a,N)=1.
    """
    x = a % N
    r = 1
    while x != 1:
        x = (x * a) % N
        r += 1
        if r > max_steps:
            raise RuntimeError("order_mod: exceeded max_steps (unexpected for micro-instances).")
    return r

def shor_postprocess_success(a: int, N: int) -> bool:
    """
    Classical success predicate for Shor postprocessing given exact order r:
    success if r even and a^(r/2) != -1 (mod N) and gcd(a^(r/2) ± 1, N) yields nontrivial factor.
    Assumes gcd(a,N)=1.
    """
    r = order_mod(a, N)
    if r % 2 == 1:
        return False
    x = pow(a, r // 2, N)
    if x == N - 1:
        return False
    p = math.gcd(x - 1, N)
    q = math.gcd(x + 1, N)
    return (1 < p < N) or (1 < q < N)

def candidate_sets(N: int, r_max: int) -> Tuple[List[int], List[int], List[int]]:
    """
    A: {a in [2..N-2] : gcd(a,N)=1}
    S: {a in A : ord(a) <= r_max}
    G: {a in S : shor_postprocess_success(a,N)}
    """
    A = [a for a in range(2, N - 1) if math.gcd(a, N) == 1]
    S = [a for a in A if order_mod(a, N) <= r_max]
    G = [a for a in S if shor_postprocess_success(a, N)]
    return A, S, G

def P_good(N: int) -> float:
    """
    P_good := Pr[Shor postprocessing yields nontrivial factors | a ~ Unif(A)].
    """
    A = [a for a in range(2, N - 1) if math.gcd(a, N) == 1]
    good = [a for a in A if shor_postprocess_success(a, N)]
    return len(good) / len(A)

def grover_pk_effective(rho: float, eps_eff: float, D_prep: int, D_iter: int, k: int) -> float:
    """
    Effective hit probability model:
      p_k ≈ (1-eps)^D(k) * sin^2((2k+1)theta),  theta=asin(sqrt(rho)), D(k)=D_prep + k D_iter
    """
    if rho <= 0.0:
        return 0.0
    if rho >= 1.0:
        return 1.0
    theta = math.asin(math.sqrt(rho))
    D = D_prep + k * D_iter
    surv = (1.0 - eps_eff) ** D
    return surv * (math.sin((2 * k + 1) * theta) ** 2)

def select_k_star_scan(
    rho: float,
    eps_eff: float,
    *,
    D_prep: int,
    D_iter: int,
    D_max: int,
    A_front: float,
    B_iter_time: float,
) -> int:
    """
    Cost-aware selection:
      k* = argmax_{k>=0, D_prep + k D_iter <= D_max}  p_k / (A_front + B_iter_time * k)
    """
    if D_iter <= 0:
        return 0
    K_budget = max(0, (D_max - D_prep) // D_iter)
    best_k = 0
    best_val = -1.0
    for k in range(K_budget + 1):
        pk = grover_pk_effective(rho, eps_eff, D_prep, D_iter, k)
        denom = A_front + B_iter_time * k
        val = pk / denom if denom > 0 else 0.0
        if val > best_val:
            best_val = val
            best_k = k
    return best_k

def shor_depth_proxy(n_bits: int, t: int, delta: float = 5.0) -> int:
    """
    Proxy depth used in the manuscript: D_shor(t,n) = delta * t * n^2.
    """
    return int(round(delta * t * (n_bits ** 2)))

def shor_times_and_survival(
    n_bits: int,
    r_max: int,
    eps_eff_of: float,
    *,
    delta: float = 5.0,
    tau_cyc: float = 1.0,
) -> Dict[str, float]:
    """
    Returns:
      t_base=2n, t_small=ceil(2 log2 r_max)
      D_base, D_small
      T_base, T_small
      P_base=(1-eps)^D_base, P_small=(1-eps)^D_small
    """
    t_base = 2 * n_bits
    t_small = int(math.ceil(2.0 * math.log2(r_max)))
    D_base = shor_depth_proxy(n_bits, t_base, delta=delta)
    D_small = shor_depth_proxy(n_bits, t_small, delta=delta)
    T_base = D_base * tau_cyc
    T_small = D_small * tau_cyc
    P_base = (1.0 - eps_eff_of) ** D_base
    P_small = (1.0 - eps_eff_of) ** D_small
    return dict(
        t_base=t_base,
        t_small=t_small,
        D_base=D_base,
        D_small=D_small,
        T_base=T_base,
        T_small=T_small,
        P_base=P_base,
        P_small=P_small,
    )
