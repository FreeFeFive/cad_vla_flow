#!/usr/bin/env python3
"""Render the current online FreeCAD Q-only RL architecture as a PNG."""
from __future__ import annotations

import argparse
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, patches
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]


def _font():
    candidates = (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return font_manager.FontProperties(fname=candidate)
    return font_manager.FontProperties()


FONT = _font()


def box(ax, x, y, width, height, title, body, color, *, edge="#263238",
        dashed=False, title_color="#102027"):
    style = "--" if dashed else "-"
    patch = patches.FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.025,rounding_size=0.12",
        linewidth=2.0, linestyle=style, edgecolor=edge, facecolor=color,
        transform=ax.transData, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + 0.18, y + height - 0.30, title, ha="left", va="top",
            fontsize=13, fontweight="bold", color=title_color,
            fontproperties=FONT, zorder=3)
    wrapped = "\n".join(textwrap.fill(line, width=max(26, int(width * 7)),
                                  replace_whitespace=False)
                         for line in body.split("\n"))
    ax.text(x + 0.18, y + height - 0.70, wrapped, ha="left", va="top",
            fontsize=9.5, linespacing=1.35, color="#263238",
            fontproperties=FONT, zorder=3)


def arrow(ax, start, end, *, color="#455a64", style="-", connection="arc3,rad=0"):
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops={"arrowstyle": "-|>", "lw": 2.0, "color": color,
                    "linestyle": style, "connectionstyle": connection},
        zorder=4,
    )


def label(ax, x, y, text, color="#455a64", size=9.5):
    ax.text(x, y, text, ha="center", va="center", fontsize=size,
            color=color, fontproperties=FONT,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white",
                  "edgecolor": "none", "alpha": 0.88}, zorder=5)


def draw(output: Path):
    fig, ax = plt.subplots(figsize=(22, 13), dpi=150)
    fig.patch.set_facecolor("#f7fafb")
    ax.set_facecolor("#f7fafb")
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 13)
    ax.axis("off")

    ax.text(11, 12.55, "Online FreeCAD RL: current Q-only smoke architecture",
            ha="center", va="center", fontsize=23, fontweight="bold",
            color="#102027", fontproperties=FONT)
    ax.text(11, 12.12,
            "Actor generates candidates -> FreeCAD supplies terminal reward -> Q ranks candidates -> baseline-safe output",
            ha="center", va="center", fontsize=11, color="#546e7a", fontproperties=FONT)

    frozen = "#e5f4ea"
    input_color = "#e7f0fb"
    env_color = "#dff3f7"
    trainable = "#fff0d7"
    output_color = "#fde8e7"
    neutral = "#eef2f4"

    box(ax, 0.45, 8.70, 3.35, 2.50, "Inputs", 
        "Current + goal point clouds\nxyz / normals: [B,512,3] x 4\nCurrent BRep: faces, edges, adjacency\nMasks: points / entities / support faces",
        input_color)
    box(ax, 0.45, 5.70, 3.35, 2.20, "Holdout validation", 
        "Seen parts with partial counterfactual edits\nprofile / support / operation / distance\n4 cases; labels are for evaluation only",
        neutral, dashed=True)

    box(ax, 4.25, 8.00, 4.05, 3.15, "01 Geometry observation (FROZEN)",
        "R20-C + Sonata point features\nBRep CNN/GNN entity features\nMemory: [B,1236,1088] -> [B,1236,192]\nVisual blocks produce action context and hierarchy queries",
        frozen, edge="#2e7d32", dashed=True)
    box(ax, 8.8, 8.00, 4.05, 3.15, "02 Actor + hierarchy (FROZEN)",
        "Global/action queries -> operation, pointer, extent, direction\nProfile -> loop -> curve decoder\nDiscrete FSQ codes and topology\nCandidate 0 is the supervised Actor baseline",
        frozen, edge="#2e7d32", dashed=True)
    box(ax, 8.8, 5.00, 4.05, 2.55, "Frozen Profile / Distance Flow",
        "Each discrete candidate conditions the frozen flows\nbounded residual -> profile_values / distance_mm\nComplete prediction is sent to the executor",
        frozen, edge="#2e7d32", dashed=True)

    box(ax, 13.45, 8.00, 4.05, 3.15, "FreeCAD environment (REAL)",
        "Compile predicted action\nExecute Boolean / extrusion\nReturn executed, solid_valid, output STEP\nGeometry: chamfer, F-score, volume/area, kernel diff",
        env_color, edge="#0277bd")
    box(ax, 13.45, 5.00, 4.05, 2.55, "Terminal reward", 
        "compile failure -> 0\nexecution / solid failure -> low reward\nvalid geometry -> graded reward\nstrict CAD success -> reward 1\nReplay stored in replay.jsonl",
        env_color, edge="#0277bd")

    box(ax, 7.0, 1.55, 5.1, 2.65, "Trainable Q critic", 
        "State = pooled memory + action context\nStructured action embedding\nQ(s,a) for K candidates\nLoss = SmoothL1 reward regression\n      + pairwise ranking loss",
        trainable, edge="#ef6c00")
    box(ax, 13.45, 1.55, 4.05, 2.65, "Baseline-safe gate / output", 
        "Choose argmax Q only if predicted gain >= 0.10\nOtherwise keep candidate 0\nOutput: selected discrete action + frozen Flow STEP\nCurrent smoke: Actor and Flow unchanged",
        output_color, edge="#c62828")
    box(ax, 18.15, 1.55, 3.35, 2.65, "Update scope", 
        "Updated: Q critic only\nFrozen: 01 frontend\nFrozen: 02 Actor / hierarchy\nFrozen: Profile Flow\nFrozen: Distance Flow",
        neutral, edge="#546e7a", dashed=True)

    arrow(ax, (3.8, 10.1), (4.25, 9.75))
    label(ax, 4.02, 10.48, "observation")
    arrow(ax, (8.3, 9.65), (8.8, 9.65))
    label(ax, 8.55, 10.02, "context + queries")
    arrow(ax, (10.8, 8.0), (10.8, 7.55))
    label(ax, 11.45, 7.78, "K discrete candidates")
    arrow(ax, (12.85, 9.65), (13.45, 9.65))
    label(ax, 13.15, 10.02, "candidate actions")
    arrow(ax, (12.85, 6.25), (13.45, 6.25))
    label(ax, 13.15, 6.63, "complete prediction")
    arrow(ax, (15.48, 8.0), (15.48, 7.55))
    label(ax, 16.18, 7.78, "execution feedback")
    arrow(ax, (15.48, 5.0), (15.48, 4.2), color="#0277bd")
    arrow(ax, (13.45, 6.15), (12.1, 3.35), color="#ef6c00", style="--", connection="arc3,rad=0.2")
    label(ax, 12.8, 4.65, "terminal reward r(s,a)", color="#ef6c00")
    arrow(ax, (7.0, 2.88), (5.2, 2.88), color="#ef6c00", style="--", connection="arc3,rad=0.15")
    label(ax, 5.95, 3.28, "Q update")
    arrow(ax, (12.1, 2.88), (13.45, 2.88), color="#c62828")
    label(ax, 12.78, 3.28, "Q values + gate", color="#c62828")
    arrow(ax, (17.5, 2.88), (18.15, 2.88), color="#546e7a", style="--")
    arrow(ax, (15.48, 1.55), (10.8, 5.15), color="#c62828", style="--", connection="arc3,rad=0.22")
    label(ax, 13.0, 1.85, "selected action / STEP", color="#c62828")

    ax.text(0.55, 0.72,
            "Smoke receipt: train=2, val=4 holdout variations, candidates=4, Q steps=20.  "
            "No GT action labels are used to select candidates; target STEP is only the FreeCAD comparison context.",
            ha="left", va="center", fontsize=10.5, color="#37474f", fontproperties=FONT)
    ax.text(0.55, 0.28,
            "Green dashed = frozen module    Orange = trainable Q    Blue = external FreeCAD feedback    Red = conservative output gate",
            ha="left", va="center", fontsize=10, color="#546e7a", fontproperties=FONT)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"PNG_COMPLETE={output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "online_rl_architecture.png")
    args = parser.parse_args()
    draw(args.output.resolve())


if __name__ == "__main__":
    main()
