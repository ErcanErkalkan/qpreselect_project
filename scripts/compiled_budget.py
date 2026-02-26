from __future__ import annotations
from pathlib import Path
import pandas as pd

from .config import FactoringConfig, MaxCutConfig
from .utils import candidate_sets, select_k_star_scan, grover_pk_effective

def compiled_budget_factoring(cfg: FactoringConfig, out_tex: Path) -> None:
    """
    Produces a proxy "post-compilation" budget table.

    If Qiskit is available in the environment, this function can be extended to compile
    explicit circuits and extract scheduled depth and 2Q counts.
    """
    rows = []
    for N in cfg.Ns:
        A, S, G = candidate_sets(N, cfg.r_max)
        rhoG = len(G)/len(A)
        k = select_k_star_scan(
            rhoG, eps_eff=0.0,
            D_prep=cfg.D_prep, D_iter=cfg.D_iter, D_max=cfg.D_max,
            A_front=cfg.A_front, B_iter_time=cfg.B_iter_time
        )
        # Segment depths (proxy)
        D_prep = cfg.D_prep
        D_iter = cfg.D_iter
        # oracle share proxy: assume 0.7 oracle, 0.3 diffusion (paper sweep examples)
        gamma_O = 0.7
        D_oracle = int(round(gamma_O * D_iter))
        D_diff = D_iter - D_oracle
        D_total = D_prep + k * D_iter

        # 2Q proxy: assume 1.2 2Q ops per cycle (illustrative)
        G2_total = int(round(1.2 * D_total))
        rows.append(dict(
            N=N,
            k_star=k,
            D_prep=D_prep,
            D_oracle=D_oracle,
            D_diff=D_diff,
            D_total=D_total,
            G2_total=G2_total,
            backend_id="<backend-id>",
        ))

    df = pd.DataFrame(rows).rename(columns={
        "N": r"$N$",
        "k_star": r"$k^\ast$",
        "D_prep": r"$D_{\mathrm{prep}}$",
        "D_oracle": r"$D_{\mathcal{O}}$",
        "D_diff": r"$D_{\mathcal{D}}$",
        "D_total": r"$D_{\mathrm{cyc}}$",
        "G2_total": r"$G_2$",
        "backend_id": r"Backend",
    })
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(df.to_latex(index=False, escape=False) + "\n", encoding="utf-8")


def compiled_budget_maxcut(cfg: MaxCutConfig, out_tex: Path) -> None:
    """
    Proxy compilation-budget evidence for Max-Cut track.
    """
    rows = []
    for idx, eps in enumerate(cfg.eps_list):
        # UQ baseline: prep only
        D_uq = cfg.D_prep
        G2_uq = int(round(1.0 * D_uq))

        # Grover: use paper k* if requested
        k = int(cfg.paper_k_star[idx]) if cfg.use_paper_values else 10
        D_iter = 30
        D_grover = cfg.D_prep + k * D_iter
        G2_grover = int(round(1.2 * D_grover))

        # QAOA: proxy depth p chosen so that D_qaoa ~ D_grover (matched-budget)
        # Each QAOA layer contributes a proxy depth of 50 cycles in this simplified accounting.
        per_layer = 50
        p = max(1, (D_grover - cfg.D_prep) // per_layer)
        D_qaoa = cfg.D_prep + p * per_layer
        G2_qaoa = int(round(1.5 * D_qaoa))

        rows.append(dict(
            eps=eps,
            D_uq=D_uq,
            G2_uq=G2_uq,
            D_grover=D_grover,
            G2_grover=G2_grover,
            p_qaoa=p,
            D_qaoa=D_qaoa,
            G2_qaoa=G2_qaoa,
            backend_id="<backend-id>",
        ))

    df = pd.DataFrame(rows).rename(columns={
        "eps": r"$\varepsilon_{\mathrm{eff}}$",
        "D_uq": r"$D_{\mathrm{cyc}}$ (UQ)",
        "G2_uq": r"$G_2$ (UQ)",
        "D_grover": r"$D_{\mathrm{cyc}}$ (Grover)",
        "G2_grover": r"$G_2$ (Grover)",
        "p_qaoa": r"$p$ (QAOA)",
        "D_qaoa": r"$D_{\mathrm{cyc}}$ (QAOA)",
        "G2_qaoa": r"$G_2$ (QAOA)",
        "backend_id": r"Backend",
    })

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(df.to_latex(index=False, escape=False) + "\n", encoding="utf-8")


def qaoa_maxcut_main(cfg: MaxCutConfig, out_tex: Path) -> None:
    """
    A lightweight QAOA reporting table (proxy) compatible with the manuscript placeholder.
    """
    rows = []
    for idx, eps in enumerate(cfg.eps_list):
        p = 3 if idx == 0 else 2
        shots_tot = 2000
        shots_final = 1024
        # proxy hit probability values (placeholders; replace with measured/simulated values if available)
        p_hit = max(0.01, 0.15 - 30*eps)
        rows.append(dict(
            eps=eps,
            p=p,
            shots_total=shots_tot,
            shots_final=shots_final,
            p_hit=p_hit,
            T_opt_ms=120.0,
        ))
    df = pd.DataFrame(rows).rename(columns={
        "eps": r"$\varepsilon_{\mathrm{eff}}$",
        "p": r"$p$",
        "shots_total": r"$S_{\mathrm{tot}}$",
        "shots_final": r"$S_{\mathrm{final}}$",
        "p_hit": r"$\hat p_{\mathrm{QAOA}}$",
        "T_opt_ms": r"$T_{\mathrm{opt}}$ (ms)",
    })
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(df.to_latex(index=False, escape=False) + "\n", encoding="utf-8")
