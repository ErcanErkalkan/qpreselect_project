from __future__ import annotations
import itertools
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
import pandas as pd

from .config import MaxCutConfig
from .utils import grover_pk_effective

@dataclass(frozen=True)
class MaxCutInstance:
    n: int
    edges: list[tuple[int,int,int]]  # (i,j,w)
    C_star: int
    opt_bitstrings: list[int]  # integers 0..2^n-1


def generate_instance(cfg: MaxCutConfig) -> MaxCutInstance:
    rng = np.random.default_rng(cfg.seed_graph)
    n = cfg.n_nodes
    # Create a random set of undirected edges without duplicates.
    all_pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
    rng.shuffle(all_pairs)
    pairs = all_pairs[: cfg.n_edges]
    edges = []
    for (i, j) in pairs:
        w = int(rng.integers(cfg.weight_low, cfg.weight_high + 1))
        edges.append((i, j, w))

    # Brute-force optimum on n=10 (1024 states): deterministic and exact.
    def cut_value(x_int: int) -> int:
        val = 0
        for i, j, w in edges:
            xi = (x_int >> i) & 1
            xj = (x_int >> j) & 1
            val += w * (xi ^ xj)
        return val

    values = [(x, cut_value(x)) for x in range(1 << n)]
    C_star = max(v for _, v in values)
    opt = [x for x, v in values if v == C_star]
    return MaxCutInstance(n=n, edges=edges, C_star=C_star, opt_bitstrings=opt)


def compute_maxcut_table(cfg: MaxCutConfig, inst: MaxCutInstance) -> pd.DataFrame:
    n = inst.n
    N_state = 1 << n
    M = len(inst.opt_bitstrings)
    rho = M / N_state

    rows = []
    for idx, eps in enumerate(cfg.eps_list):
        if cfg.use_paper_values:
            k_star = int(cfg.paper_k_star[idx])
            p_star = float(cfg.paper_p_star[idx])
        else:
            # Pure model-based computation (may differ from the example numbers)
            # This uses the effective model without additional fitting.
            # k_star is chosen as argmax p_k/(k+1), a conservative cost proxy.
            bestk = 0
            best = -1.0
            for k in range(0, 200):
                pk = grover_pk_effective(rho, eps, cfg.D_prep, D_iter=30, k=k)
                val = pk / (k + 1)
                if val > best:
                    best = val
                    bestk = k
            k_star = bestk
            p_star = grover_pk_effective(rho, eps, cfg.D_prep, D_iter=30, k=k_star)

        # Expected oracle calls for Grover: E[calls] ≈ k/p
        exp_calls = (k_star / p_star) if p_star > 0 else float("inf")

        # Uniform quantum sampling baseline: E[samples] = 1/p0
        # p0 ≈ (1-eps)^D_prep * rho
        p0 = ((1.0 - eps) ** cfg.D_prep) * rho
        exp_samples = (1.0 / p0) if p0 > 0 else float("inf")

        advantage = exp_samples / exp_calls if exp_calls > 0 else float("inf")

        rows.append(
            dict(
                eps_eff=eps,
                k_star=k_star,
                p_star=p_star,
                exp_oracle_calls=exp_calls,
                exp_uq_samples=exp_samples,
                advantage=advantage,
                rho=rho,
                M=M,
                N_state=N_state,
                C_star=inst.C_star,
            )
        )

    df = pd.DataFrame(rows)
    df["p_star"] = df["p_star"].round(3)
    df["exp_oracle_calls"] = df["exp_oracle_calls"].round(1)
    df["exp_uq_samples"] = df["exp_uq_samples"].round(1)
    df["advantage"] = df["advantage"].round(1)
    return df


def write_maxcut_results_tex(df: pd.DataFrame, out_path: Path) -> None:
    df2 = df[["eps_eff","k_star","p_star","exp_oracle_calls","exp_uq_samples","advantage"]].copy()
    df2 = df2.rename(columns={
        "eps_eff": r"$\varepsilon_{\mathrm{eff}}$",
        "k_star": r"$k^\ast$",
        "p_star": r"$p_{k^\ast}$",
        "exp_oracle_calls": r"$\mathbb{E}[\#\mathrm{calls}]$ (Grover)",
        "exp_uq_samples": r"$\mathbb{E}[\#\mathrm{samples}]$ (UQ)",
        "advantage": r"Advantage",
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(df2.to_latex(index=False, escape=False) + "\n", encoding="utf-8")
