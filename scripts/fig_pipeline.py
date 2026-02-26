from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt

def draw_pipeline(out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 3))

    ax = plt.gca()
    ax.axis("off")

    # Boxes
    boxes = [
        (0.05, 0.35, 0.25, 0.3, "Grover preselection\n(noise-aware $k^*$)"),
        (0.35, 0.35, 0.25, 0.3, "Classical verification\n(accept–reject)"),
        (0.65, 0.55, 0.3, 0.25, "Factoring track:\nconditional order finding"),
        (0.65, 0.15, 0.3, 0.25, "Optimization track:\nclassical scoring (Max-Cut)"),
    ]
    for x, y, w, h, txt in boxes:
        rect = plt.Rectangle((x, y), w, h, fill=False, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, txt, ha="center", va="center")

    # Arrows
    def arrow(x1,y1,x2,y2):
        ax.annotate("", xy=(x2,y2), xytext=(x1,y1),
                    arrowprops=dict(arrowstyle="->", linewidth=1.5))

    arrow(0.30, 0.50, 0.35, 0.50)
    arrow(0.60, 0.50, 0.65, 0.675)
    arrow(0.60, 0.50, 0.65, 0.275)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(out_pdf)
    plt.close()
