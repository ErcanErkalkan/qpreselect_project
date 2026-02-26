from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

@dataclass(frozen=True)
class CalibrationConfig:
    # Synthetic calibration defaults (can be replaced by a real CSV later)
    seed: int = 123
    depths: tuple[int, ...] = (50, 100, 150, 200, 250, 300, 350, 400)
    shots: int = 2000
    lambda_true: float = 0.0012  # per-cycle decay rate for synthetic generation


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2 * n)) / denom
    half = (z / denom) * math.sqrt((phat * (1 - phat)) / n + (z * z) / (4 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def generate_synthetic_calibration(cfg: CalibrationConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for D in cfg.depths:
        p = math.exp(-cfg.lambda_true * D)
        h = int(rng.binomial(cfg.shots, p))
        lo, hi = wilson_ci(h, cfg.shots)
        rows.append(dict(D=D, h=h, shots=cfg.shots, p_hat=h/cfg.shots, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def fit_lambda(df: pd.DataFrame) -> dict:
    """
    Weighted least squares fit on log scale:
      ln p_hat ≈ -lambda * D
    """
    # Avoid log(0)
    df = df.copy()
    df["p_hat_clip"] = df["p_hat"].clip(lower=1e-9)
    y = np.log(df["p_hat_clip"].to_numpy())
    x = df["D"].to_numpy()

    # Binomial variance approx: Var(p_hat) = p(1-p)/n; delta method for log
    n = df["shots"].to_numpy()
    p = df["p_hat_clip"].to_numpy()
    var_p = np.maximum(p * (1 - p) / n, 1e-12)
    var_log = var_p / (p ** 2)
    w = 1.0 / var_log

    # Fit y = a + b x, where b = -lambda
    X = np.vstack([np.ones_like(x), x]).T
    W = np.diag(w)
    beta = np.linalg.inv(X.T @ W @ X) @ (X.T @ W @ y)
    a, b = beta[0], beta[1]
    lam = -b

    # Standard error of b
    yhat = X @ beta
    resid = y - yhat
    dof = max(1, len(y) - 2)
    s2 = float((resid.T @ W @ resid) / dof)
    cov = s2 * np.linalg.inv(X.T @ W @ X)
    se_b = math.sqrt(cov[1, 1])
    se_lam = se_b

    # 95% CI
    z = 1.96
    lam_lo = lam - z * se_lam
    lam_hi = lam + z * se_lam

    # R^2 on log scale (unweighted)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    rmse = math.sqrt(ss_res / len(y))

    eps_eff = 1.0 - math.exp(-lam)
    eps_lo = 1.0 - math.exp(-lam_lo)
    eps_hi = 1.0 - math.exp(-lam_hi)

    return dict(
        lambda_hat=lam,
        lambda_ci_lo=lam_lo,
        lambda_ci_hi=lam_hi,
        eps_eff=eps_eff,
        eps_ci_lo=eps_lo,
        eps_ci_hi=eps_hi,
        r2=r2,
        rmse=rmse,
        a=a,
        b=b,
    )


def write_calibration_table(df: pd.DataFrame, fit: dict, out_tex: Path) -> None:
    row = dict(
        lambda_hat=f"{fit['lambda_hat']:.4g}",
        lambda_ci=f"[{fit['lambda_ci_lo']:.4g}, {fit['lambda_ci_hi']:.4g}]",
        eps_eff=f"{fit['eps_eff']:.4g}",
        eps_ci=f"[{fit['eps_ci_lo']:.4g}, {fit['eps_ci_hi']:.4g}]",
        r2=f"{fit['r2']:.3f}",
        rmse=f"{fit['rmse']:.3f}",
        shots=int(df["shots"].iloc[0]),
        depths=f"{int(df['D'].min())}–{int(df['D'].max())}",
    )
    tab = pd.DataFrame([row])
    tab = tab.rename(columns={
        "lambda_hat": r"$\hat{\lambda}$",
        "lambda_ci": r"$95\%$ CI ($\lambda$)",
        "eps_eff": r"$\hat{\varepsilon}_{\mathrm{eff}}$",
        "eps_ci": r"$95\%$ CI ($\varepsilon_{\mathrm{eff}}$)",
        "r2": r"$R^2$ (log-scale)",
        "rmse": r"RMSE (log-scale)",
        "shots": r"$N_{\mathrm{shots}}^{\mathrm{cal}}$",
        "depths": r"Depth range $D$",
    })
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(tab.to_latex(index=False, escape=False) + "\n", encoding="utf-8")


def plot_calibration_curve(df: pd.DataFrame, fit: dict, out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    x = df["D"].to_numpy()
    y = df["p_hat"].to_numpy()
    yerr_lo = y - df["ci_lo"].to_numpy()
    yerr_hi = df["ci_hi"].to_numpy() - y

    plt.figure()
    plt.errorbar(x, y, yerr=[yerr_lo, yerr_hi], fmt="o", capsize=3)

    # fitted curve
    xs = np.linspace(float(x.min()), float(x.max()), 200)
    lam = fit["lambda_hat"]
    ys = np.exp(-lam * xs)
    plt.plot(xs, ys)

    plt.xlabel("Depth $D$")
    plt.ylabel(r"Estimated survival $\widehat{P}_{\mathrm{surv}}(D)$")
    plt.ylim(0.0, 1.05)
    plt.tight_layout()
    plt.savefig(out_pdf)
    plt.close()


def run_calibration(out_dir_tables: Path, out_dir_figs: Path) -> None:
    cfg = CalibrationConfig()
    df = generate_synthetic_calibration(cfg)
    fit = fit_lambda(df)
    write_calibration_table(df, fit, out_dir_tables / "epsilon_calibration.tex")
    plot_calibration_curve(df, fit, out_dir_figs / "epsilon_calibration_curve.pdf")
    # also store raw calibration dataset
    (out_dir_tables.parent / "data" / "epsilon_calibration.csv").parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir_tables.parent / "data" / "epsilon_calibration.csv", index=False)
