from __future__ import annotations
import math
from pathlib import Path
import pandas as pd

from .config import FactoringConfig
from .utils import (
    candidate_sets,
    P_good,
    grover_pk_effective,
    select_k_star_scan,
    shor_times_and_survival,
)

def compute_factoring_table(cfg: FactoringConfig) -> pd.DataFrame:
    rows = []

    for eps in cfg.eps_list:
        for N in cfg.Ns:
            A, S, G = candidate_sets(N, cfg.r_max)
            n_bits = int(math.ceil(math.log2(N)))

            rho_S = len(S) / len(A)
            rho_G = len(G) / len(A)
            q = (len(G) / len(S)) if len(S) > 0 else 0.0
            pgood = P_good(N)

            # IMPORTANT:
            # The example manuscript table uses rho_G as the marked fraction for the Grover proxy (Mode B).
            # This reproduces the k* and p_{k*} values shown in the provided LaTeX.
            rho_for_grover = rho_G

            k_star = select_k_star_scan(
                rho_for_grover,
                eps_eff=eps,
                D_prep=cfg.D_prep,
                D_iter=cfg.D_iter,
                D_max=cfg.D_max,
                A_front=cfg.A_front,
                B_iter_time=cfg.B_iter_time,
            )
            p_k = grover_pk_effective(rho_for_grover, eps, cfg.D_prep, cfg.D_iter, k_star)

            # Order-finding proxy time/survival
            of = shor_times_and_survival(
                n_bits,
                cfg.r_max,
                eps_eff_of=eps,  # same eps level for OF in the example table
                delta=cfg.delta_shor,
                tau_cyc=cfg.tau_of,
            )
            T_shor = of["T_base"]
            P_shor = of["P_base"]
            T_shor_p = of["T_small"]
            P_shor_p = of["P_small"]

            # Grover-stage runtime proxy
            # T_G(k) = TprepG + k*(T_oracle + ΔT_iter), with TprepG absorbed into A_front.
            T_G = cfg.A_front + cfg.B_iter_time * k_star

            # Expected-time models (numeric proxies)
            # A “paper-faithful” choice for ratios in the provided example table:
            # - Pipeline uses good-candidate Grover proxy and short-precision OF.
            # - B3 uses full-precision OF.
            # - B4 uses classical filter S + short-precision OF, success driven by rho_G.
            #
            # Note: B2 in the example table behaves like a **front-end-only** uniform sampler baseline
            # (candidate generation). This matches the scale of the example ratios (~0.11).
            #
            # Full-factorization baseline (B1)
            E_base = (cfg.Tver0 + cfg.Tver1 + T_shor) / (pgood * P_shor)

            # Pipeline (full factorization, good-candidate Grover proxy)
            E_fac = (T_G + cfg.Tver0 + p_k * (cfg.Tver1 + T_shor_p)) / (p_k * P_shor_p)

            # B3: same as pipeline but full-precision OF
            E_B3 = (T_G + cfg.Tver0 + p_k * (cfg.Tver1 + T_shor)) / (p_k * P_shor)

            # B4: classical filter S then short-precision OF; success rate ~ rho_G (good bases among A)
            E_B4 = (cfg.Tver0 + rho_S * (cfg.Tver1 + T_shor_p)) / (rho_G * P_shor_p)

            # B2 (front-end-only uniform sampling baseline; candidate generation)
            p0 = grover_pk_effective(rho_for_grover, eps, cfg.D_prep, cfg.D_iter, 0)
            E_B2_front = (cfg.A_front + cfg.Tver0) / p0 if p0 > 0 else float("inf")

            # Ratios as reported in the example table
            r_base = E_fac / E_base
            r_B2 = E_fac / E_B2_front
            r_B3 = E_fac / E_B3
            r_B4 = E_fac / E_B4

            rows.append(
                dict(
                    eps_eff=eps,
                    N=N,
                    n=n_bits,
                    A=len(A),
                    S=len(S),
                    G=len(G),
                    rho_S=rho_S,
                    rho_G=rho_G,
                    q=q,
                    P_good=pgood,
                    k_star=int(k_star),
                    p_k=p_k,
                    ratio_base=r_base,
                    ratio_B2=r_B2,
                    ratio_B3=r_B3,
                    ratio_B4=r_B4,
                )
            )

    df = pd.DataFrame(rows)

    # formatting to match manuscript-like rounding
    df["rho_S"] = df["rho_S"].round(3)
    df["rho_G"] = df["rho_G"].round(3)
    df["q"] = df["q"].round(3)
    df["P_good"] = df["P_good"].round(3)
    df["p_k"] = df["p_k"].round(3)
    for c in ["ratio_base", "ratio_B2", "ratio_B3", "ratio_B4"]:
        df[c] = df[c].round(3)
    return df


def write_factoring_results_tex(df: pd.DataFrame, out_path: Path) -> None:
    # Order and rename columns to match the SAUCIS table style
    cols = [
        "eps_eff","N","n","A","S","G","rho_S","rho_G","q","P_good",
        "k_star","p_k","ratio_base","ratio_B2","ratio_B3","ratio_B4"
    ]
    df2 = df[cols].copy()
    df2 = df2.rename(columns={
        "eps_eff": r"$\varepsilon_{\mathrm{eff}}$",
        "A": r"$|\mathcal{A}|$",
        "S": r"$|\mathcal{S}|$",
        "G": r"$|\mathcal{G}|$",
        "rho_S": r"$\rho_{\mathcal{S}}$",
        "rho_G": r"$\rho_{\mathcal{G}}$",
        "P_good": r"$P_{\mathrm{good}}$",
        "k_star": r"$k^\ast$",
        "p_k": r"$p_{k^\ast}$",
        "ratio_base": r"$\mathbb{E}[T_{\mathrm{fac}}]/\mathbb{E}[T_{\mathrm{base}}]$",
        "ratio_B2": r"$\mathbb{E}[T_{\mathrm{fac}}]/\mathbb{E}[T_{\mathrm{B2}}]$",
        "ratio_B3": r"$\mathbb{E}[T_{\mathrm{fac}}]/\mathbb{E}[T_{\mathrm{B3}}]$",
        "ratio_B4": r"$\mathbb{E}[T_{\mathrm{fac}}]/\mathbb{E}[T_{\mathrm{B4}}]$",
    })
    latex = df2.to_latex(index=False, escape=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(latex + "\n", encoding="utf-8")
