"""Plot the output of scripts/eval_tum.py: camera positions in the reference map's frame
(estimated vs ground truth) and the localisation rate by viewing angle.

    python scripts/plot_eval.py results/match_xyz_to_desk docs/eval_xyz_to_desk.png
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#c4c4c4", "#191919", "#666666"


def main(result_dir: str, out: str) -> None:
    d = Path(result_dir)
    ev = json.loads((d / "eval.json").read_text())
    z = np.load(d / "positions.npz")
    gt_all, est, gt = z["gt_all"], z["est"], z["gt"]

    # top view: the two axes along which the query camera moves most
    ax_ids = np.argsort(gt_all.std(0))[::-1][:2]
    names = "xyz"

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})

    a.plot(gt_all[:, ax_ids[0]], gt_all[:, ax_ids[1]], color=GREY, lw=2, label="query camera, ground truth")
    a.scatter(gt[:, ax_ids[0]], gt[:, ax_ids[1]], s=10, color=ORANGE, label="ground truth at localised frames",
              zorder=3)
    a.scatter(est[:, ax_ids[0]], est[:, ax_ids[1]], s=10, color=BLUE, edgecolor="white", linewidth=0.4,
              label="estimated by the matcher", zorder=4)
    a.set_aspect("equal", adjustable="datalim")
    a.set_xlabel(f"{names[ax_ids[0]]} (m)")
    a.set_ylabel(f"{names[ax_ids[1]]} (m)")
    pe = ev["position_error_cm"]
    a.set_title(f"Camera position, top view · median error {pe['median']:.2f} cm",
                color=INK, fontsize=11, loc="left")
    a.grid(color="#eeeeee", lw=0.8)
    a.legend(frameon=False, fontsize=9, loc="best")

    bins = ev["localized_by_view_angle"]
    labels = [k.replace("45-180", ">45").replace("-", "–") for k in bins]
    rate = [100 * v["localized_ratio"] for v in bins.values()]
    n = [v["frames"] for v in bins.values()]
    bars = b.bar(labels, rate, color=BLUE, width=0.6)
    for bar, r, k in zip(bars, rate, n):
        b.text(bar.get_x() + bar.get_width() / 2, r + 2, f"{r:.0f}%\n({k} frames)", ha="center",
               va="bottom", fontsize=9, color=INK)
    b.set_ylim(0, 110)
    b.set_ylabel("frames localised (%)")
    b.set_xlabel("angle between query view and nearest reference view")
    b.set_title("Localisation rate by viewing angle", color=INK, fontsize=11, loc="left")
    b.spines[["top", "right"]].set_visible(False)
    a.spines[["top", "right"]].set_visible(False)
    b.grid(axis="y", color="#eeeeee", lw=0.8)
    b.set_axisbelow(True)

    fig.suptitle(f"Model built from {ev['reference'].split('_', 2)[-1]}, matched in {ev['query'].split('_', 2)[-1]} "
                 f"({ev['localized']}/{ev['frames']} frames localised)", x=0.01, ha="left", color=INK2, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
