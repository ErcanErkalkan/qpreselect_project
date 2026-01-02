from __future__ import annotations

from pathlib import Path
import pandas as pd


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def write_table(df: pd.DataFrame, out_csv: Path, out_tex: Path, floatfmt: str = "%.3f") -> None:
    ensure_dir(out_csv.parent)
    ensure_dir(out_tex.parent)
    df.to_csv(out_csv, index=False)
    tex = df.to_latex(index=False, float_format=lambda x: floatfmt % x)
    out_tex.write_text(tex, encoding="utf-8")
