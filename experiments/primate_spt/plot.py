"""Anonymous region IDs throughout. Reference labels are overlaid after fitting."""

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from evaluate import lca, reference
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from run import HERE, N, read_table
from scipy.cluster.hierarchy import leaves_list

# Single palette, scheme 6. Boxes and heatmaps encode separate quantities.
NAVY, TEAL, GRAY, INK = "#56669E", "#50B9AE", "#B8BEC5", "#202733"
TINT = ["#F5DDB5", "#F5CCBC", "#F5B5BF", "#CEA2B5", "#9A9AB9", "#728AB9", NAVY, TEAL]
STYLE = {
    "font.family": "Arial",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
}


def title(ax, panel, label, x=0.0, y=1.06):
    ax.text(x, y, panel, va="bottom", transform=ax.transAxes, fontsize=9.5, weight="bold")
    ax.annotate(
        label,
        xy=(x, y),
        xycoords="axes fraction",
        xytext=(12, 0),
        textcoords="offset points",
        fontsize=8.3,
        weight="bold",
        va="bottom",
    )


def comparison(ref, boxes, z, nodes, results):
    fig = plt.figure(figsize=(7.65, 5.13))
    axes = [fig.add_axes([0.045 + i * 0.322, 0.502, 0.274, 0.41]) for i in range(3)]
    cmap = LinearSegmentedColormap.from_list("nested", [NAVY, "#FFFFFF"])
    order = leaves_list(z)[::-1].astype(int)
    names = ["Jaccard reference", "Multiway SPT   /   sources", "Multiway RPT   /   targets"]
    groups = [ref] + [[n["members"] for n in ns] for ns in nodes]
    for ax, panel, name, g in zip(axes, "abc", names, groups, strict=True):
        M = lca(g)[np.ix_(order, order)]
        im = ax.imshow(M, vmin=1, vmax=N, cmap=cmap, interpolation="nearest")
        ax.set(xticks=[], yticks=[], ylim=(N - 0.5, -0.5))
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(GRAY)
        title(ax, panel, name, y=1.105)
        for i, box in enumerate(boxes, 1):
            inds = np.flatnonzero(np.isin(order + 1, list(box)))
            assert inds[-1] - inds[0] + 1 == len(inds)
            ax.plot(
                [inds[0] - 0.4, inds[-1] + 0.4],
                [-2.1, -2.1],
                clip_on=False,
                lw=1,
                color=INK,
                solid_capstyle="butt",
            )
            ax.text(inds.mean(), -3.6, str(i), size=6.5, ha="center", va="bottom")
            ax.add_patch(
                mpl.patches.Rectangle(
                    (inds[0] - 0.5, inds[0] - 0.5),
                    len(inds),
                    len(inds),
                    fill=False,
                    lw=0.45,
                    ec=INK,
                    clip_on=False,
                )
            )
    cax = fig.add_axes([0.484, 0.453, 0.237, 0.016])
    fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[1, 25, 50, 75, 103])
    cax.tick_params(labelsize=6.5, pad=1)
    fig.text(0.456, 0.457, "Smallest shared branch (regions)", ha="right", va="center")
    left = fig.add_axes([0.142, 0.096, 0.284, 0.245])
    right = fig.add_axes([0.564, 0.096, 0.395, 0.245])
    title(left, "d", "Triplet agreement", x=-0.32)
    controls = json.loads((HERE / "input_audit.json").read_text())["controls"]
    assert controls["rpt"]["same_pair"] == results["transpose"]["triplet_same"]
    labels = ["Out-degree", "SPT", "In-degree", "RPT", "Output corr.", "Input cosine"]
    methods = [results[k] for k in ("out_degree", "forward", "in_degree", "transpose")]
    methods.extend([controls["response_correlation_single"], controls["cosine_single"]])
    values = [100 * entry["agreement"] for entry in methods]
    y = np.arange(len(values))[::-1]
    left.barh(y, values, 0.62, color=[GRAY, NAVY, GRAY, TEAL, GRAY, GRAY])
    left.set(yticks=y, yticklabels=labels, xlim=(0, 100), xticks=np.arange(0, 101, 25), ylim=(-0.60, 5.60))
    left.set_xlabel("Same closest pair as reference (%)")
    left.tick_params(axis="y", length=0)
    for yc, v in zip(y, values, strict=True):
        left.text(v + 1.5, yc, f"{v:.1f}", va="center", fontsize=6.7, clip_on=False)
    title(right, "e", "Best branch overlap", x=-0.11)
    for j, (key, color, symbol, shift) in enumerate(
        [("forward", NAVY, "o", -0.12), ("transpose", TEAL, "D", 0.12)]
    ):
        scores = [g["j"] for g in results[key]["boxes"]]
        xs = np.arange(1, 7) + shift
        right.vlines(xs, 0, scores, color=color, lw=1.4)
        right.scatter(xs, scores, s=20, marker=symbol, c=color, zorder=3, edgecolors=INK, linewidths=0.35)
    right.set(
        ylim=(-0.05, 1.09),
        xlim=(0.47, 6.53),
        yticks=[0, 0.25, 0.5, 0.75, 1.0],
        xticks=range(1, 7),
        xticklabels=[f"{i}\n({len(b)})" for i, b in enumerate(boxes, 1)],
    )
    right.set_ylabel("Jaccard index", labelpad=2)
    right.set_xlabel("Fig. 8A subtree (regions)", labelpad=3)
    right.set_axisbelow(True)
    right.grid(axis="y", color=GRAY, lw=0.4, alpha=0.6)
    for x, marker, c, name in [(0.745, "o", NAVY, "SPT"), (0.905, "D", TEAL, "RPT")]:
        right.plot(
            x, 1.1, marker, ms=4.5, mec=INK, mew=0.35, color=c, clip_on=False, transform=right.transAxes
        )
        right.text(x + 0.038, 1.1, name, transform=right.transAxes, va="center", fontsize=7)
    fig.savefig(HERE / "comparison.png", dpi=350)
    plt.close(fig)


def trees(ref, boxes, z, nodes):
    fig = plt.figure(figsize=(12, 7.1))
    ref_order = leaves_list(z)[::-1] + 1
    palette = [TINT[6], TINT[7], TINT[2], TINT[0], TINT[4], TINT[3]]
    boxmap = {k: i for i, b in enumerate(boxes) for k in b}
    ranks = {k: i for i, k in enumerate(ref_order)}
    names = [
        "Reconstructed Fig. 8A   /   Jaccard, single linkage",
        "Multiway SPT   /   source regions",
        "Multiway RPT   /   target regions",
    ]
    for k, ns in enumerate([None, *nodes]):
        ax = fig.add_axes([0.065, 0.723 - 0.312 * k, 0.917, 0.205])
        title(ax, "abc"[k], names[k], x=-0.034, y=1.045)
        # Orient sibling branches only for readability. Vertical coordinate
        # equals the size of the containing set, never a putative time scale.
        sets = {frozenset([i]) for i in range(1, N + 1)}
        sets.update(ref if ns is None else [frozenset(n["members"]) for n in ns])
        kids = {s: [] for s in sets}
        root = frozenset(range(1, N + 1))
        for s in sets - {root}:
            par = min((v for v in sets if v > s), key=len)
            kids[par].append(s)
        leaves = []

        def draw(s, ax=ax, kids=kids, leaves=leaves, is_ref=ns is None):
            if len(s) == 1:
                leaves.append(next(iter(s)))
                return len(leaves) - 1
            child = sorted(kids[s], key=lambda a: (0 if is_ref else -len(a), min(ranks[v] for v in a)))
            xs = [draw(c) for c in child]
            h = len(s)
            ax.plot([xs[0], xs[-1]], [h, h], lw=0.65, c=INK)
            ax.vlines(xs, [len(c) for c in child], h, colors=INK, linewidths=0.5)
            return (xs[0] + xs[-1]) / 2

        draw(root)
        for x, v in enumerate(leaves):
            color = palette[boxmap[v]] if v in boxmap else "#F3F3F3"
            ax.add_patch(
                mpl.patches.Rectangle(
                    (x - 0.48, -6), 0.96, 6.5, facecolor=color, edgecolor="none", clip_on=False
                )
            )
        ax.set(
            xlim=(-0.5, N - 0.5),
            ylim=(0, N + 2),
            yticks=[1, 25, 50, 75, 103],
            xticks=range(N),
            ylabel="Branch size",
        )
        ax.set_xticklabels(leaves, rotation=90, fontsize=6.6)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.spines["bottom"].set_visible(False)
        assert sorted(leaves) == list(range(1, N + 1))
    legend = [
        Line2D([], [], ls="none", marker="s", mfc=c, mec=INK, mew=0.35, ms=7) for c in [*palette, "#F3F3F3"]
    ]
    fig.legend(
        legend,
        [f"T{i + 1}   ({len(b)})" for i, b in enumerate(boxes)] + ["Outside boxes   (26)"],
        loc="upper center",
        bbox_to_anchor=(0.714, 0.99),
        frameon=False,
        ncol=7,
        handletextpad=0.25,
        columnspacing=0.9,
    )
    fig.text(
        0.51,
        0.031,
        "Region ID in S1 (one-based).  Each tree uses its own leaf order.  Color marks membership in the reconstructed Fig. 8A boxes.",
        ha="center",
        fontsize=8,
    )
    fig.savefig(HERE / "trees.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    with plt.rc_context(STYLE):
        ref, boxes, z = reference(read_table("s001"))
        nodes = [json.loads((HERE / (k + ".json")).read_text())["nodes"] for k in ("forward", "transpose")]
        comparison(ref, boxes, z, nodes, json.loads((HERE / "comparison.json").read_text()))
        trees(ref, boxes, z, nodes)
