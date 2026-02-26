from __future__ import annotations
import pandas as pd
from pathlib import Path

def df_to_latex_table(
    df: pd.DataFrame,
    out_path: Path,
    *,
    caption: str | None = None,
    label: str | None = None,
    float_env: str = "table",
    column_format: str | None = None,
    index: bool = False,
    escape: bool = False,
    fontsize_cmd: str = r"\footnotesize",
    booktabs: bool = True,
) -> None:
    """
    Write a LaTeX table fragment compatible with \SafeInput{...}.

    Produces a complete float (table environment) so it can be directly included,
    or can be changed to a fragment by setting float_env=None in the future.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    latex = df.to_latex(
        index=index,
        escape=escape,
        column_format=column_format,
        longtable=False,
        bold_rows=False,
        multicolumn=True,
        multicolumn_format="c",
        na_rep="",
        float_format=None,
    )
    # pandas uses \toprule etc only if booktabs is available; keep as-is.
    lines = []
    if float_env:
        lines.append(rf"\begin{{{float_env}}}[!t]")
        lines.append(r"\centering")
        if fontsize_cmd:
            lines.append(fontsize_cmd)
        if caption:
            lines.append(rf"\caption{{{caption}}}")
        if label:
            lines.append(rf"\label{{{label}}}")
    lines.append(latex.strip())
    if float_env:
        lines.append(rf"\end{{{float_env}}}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tabular_only(
    df: pd.DataFrame,
    out_path: Path,
    *,
    column_format: str | None = None,
    index: bool = False,
    escape: bool = False,
) -> None:
    """
    Write only the tabular (no float wrapper). Useful when the main LaTeX file
    already wraps with \begin{table}...\SafeInput{...}\end{table}.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    latex = df.to_latex(
        index=index,
        escape=escape,
        column_format=column_format,
        longtable=False,
        bold_rows=False,
        multicolumn=True,
        multicolumn_format="c",
        na_rep="",
    )
    # Remove outer table environment if any (pandas usually emits only tabular)
    out_path.write_text(latex.strip() + "\n", encoding="utf-8")
