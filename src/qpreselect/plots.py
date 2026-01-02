from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np

from .grover import GroverParams, grover_hit_probability
from .factoring import expected_times, ShorProxyParams
from .maxcut import load_maxcut_instance, brute_force_optimum


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def plot_pipeline_figure(out_pdf: Path) -> None:
    ensure_dir(out_pdf.parent)
    fig = plt.figure(figsize=(10, 3))
    ax = fig.add_subplot(111)
    ax.axis("off")

    def box(x, y, w, h, text):
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, linewidth=1.5))
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=10)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", linewidth=1.5))

    box(0.05, 0.35, 0.25, 0.3, "Grover preselection\n(noise-aware k*)")
    box(0.35, 0.35, 0.22, 0.3, "Classical verify /\nscore")
    box(0.62, 0.55, 0.33, 0.18, "Factoring track:\nShor order finding")
    box(0.62, 0.27, 0.33, 0.18, "Optimization track:\nMax-Cut scoring")
    arrow(0.30, 0.50, 0.35, 0.50)
    arrow(0.57, 0.50, 0.62, 0.64)
    arrow(0.57, 0.50, 0.62, 0.36)
    ax.text(0.62, 0.86, "Two-track scope", fontsize=10, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_psucc_curve(
    *,
    out_pdf: Path,
    gp: GroverParams,
    marked_fraction: float,
    eps_list: List[float],
    k_max_cap: int = 25,
) -> None:
    ensure_dir(out_pdf.parent)
    k_max_budget = (gp.D_max - gp.D_prep) // gp.D_iter
    k_max = int(min(k_max_cap, k_max_budget))
    ks = np.arange(0, k_max + 1)

    plt.figure(figsize=(8, 4))
    for eps in eps_list:
        ps = [grover_hit_probability(int(k), marked_fraction, float(eps), gp.D_prep, gp.D_iter) for k in ks]
        plt.plot(ks, ps, label=f"eps={eps:g}")
    plt.xlabel("Grover iterations k")
    plt.ylabel("hit probability p_k")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_pdf)
    plt.close()


def plot_speedup_curve(
    *,
    out_pdf: Path,
    N: int,
    r_max: int,
    gp: GroverParams,
    T_verify: float,
    sp: ShorProxyParams,
    conditional_shor: bool,
    eps_min: float,
    eps_max: float,
    eps_points: int,
) -> None:
    ensure_dir(out_pdf.parent)
    epss = np.linspace(eps_min, eps_max, eps_points)

    ratios = []
    for eps in epss:
        res = expected_times(
            N=N,
            r_max=r_max,
            eps_eff=float(eps),
            gp=gp,
            T_verify=T_verify,
            sp=sp,
            conditional_shor=conditional_shor,
        )
        ratios.append(res["ratio_fac_over_base"])

    plt.figure(figsize=(8, 4))
    plt.plot(epss, ratios)
    plt.xlabel("effective per-layer failure rate eps_eff")
    plt.ylabel("speedup ratio  E[T_fac] / E[T_base]")
    plt.tight_layout()
    plt.savefig(out_pdf)
    plt.close()
