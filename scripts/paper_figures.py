"""Vector and 300 dpi raster editions from identical Matplotlib figures."""

import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

from paper_data import METHODS, clearance, margin, score, theta

BLUE, ORANGE, TEAL, PURPLE, GREY, INK = (
    "#006AA5",
    "#BB4B0A",
    "#007A62",
    "#85588B",
    "#777D83",
    "#202C36",
)
NAMES = ("fig1_rank_two_nist", "fig2_certificates_and_padic_tree", "fig3_exterior_bkz_and_arakelov")


def axes(ax, title, ylabel=""):
    ax.set_title(title, loc="left", fontweight="bold", pad=8)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.24, linewidth=0.55)
    ax.set_axisbelow(True)


def degrees(ax, ns):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel("Real field degree  $N$")


def first(d):
    fig = plt.figure(figsize=(8.6, 5.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.12, 1], height_ratios=[1.27, 0.73])
    ax, speed, pair = (
        fig.add_subplot(grid[:, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 1]),
    )
    axes(ax, "A   Certified approximation factor", "Factor (log scale)")
    ns = sorted(d.nist)
    alln = sorted({n for s, n in d.direct} | set(ns))
    xs = np.arange(1, max(alln) + 1)
    ax.plot(xs, [theta(n) for n in xs], c=GREY, ls="--", label=r"Benchmark $\Theta_0^4$")
    for solver, lab, style, c in [
        ("tower", "Tower", "s-", PURPLE),
        ("direct", "Partial-unit direct", "D-", ORANGE),
    ]:
        nx = sorted(n for s, n in d.direct if s == solver)
        ax.plot(nx, [d.direct[solver, n]["alpha_median"] for n in nx], style, c=c, label=lab)
    for k, lab, style, c in [
        ("scalar", "Full units, scalar", "^-", BLUE),
        ("field", "Full units, field norm", "o-", TEAL),
    ]:
        ax.plot(ns, [d.nist[n][k] for n in ns], style, c=c, label=lab)
    last = ns[-1]
    v = d.nist[last]
    ax.scatter([last], [v["field_max"]], marker="o", facecolor="white", edgecolor=TEAL, zorder=4)
    ax.annotate(
        f"{v['field_max']:,.1f} max",
        (last, v["field_max"]),
        xytext=(-11, 12),
        textcoords="offset points",
        ha="right",
        color=TEAL,
        arrowprops={"arrowstyle": "-", "color": TEAL},
    )
    ax.annotate(
        f"{v['field']:.1f} median",
        (last, v["field"]),
        xytext=(-3, -29),
        textcoords="offset points",
        ha="right",
        color=TEAL,
        arrowprops={"arrowstyle": "-", "color": TEAL},
    )
    ax.set_yscale("log")
    degrees(ax, alln)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    axes(speed, "B   Measured wall time", "Seconds (log scale)")
    nx = sorted(n for s, n in d.direct if s == "direct")
    speed.plot(
        nx,
        [d.direct["direct", n]["semistable_mean_time_ms"] / 1000 for n in nx],
        "D-",
        color=ORANGE,
        label="Partial units, semistable mean",
    )
    speed.plot(
        ns, [d.nist[n]["seconds"] for n in ns], "^-", color=BLUE, label="Full units, pooled median"
    )
    speed.plot(
        ns,
        [d.micro[n]["fast_exact_pd_ms"] / 1000 for n in ns],
        "o-",
        color=TEAL,
        label="PD check, order $2N$",
    )
    speed.set_yscale("log")
    degrees(speed, alln)
    speed.legend(frameon=False, fontsize=7.5)
    for value, caption, color in [
        (v["seconds"], f"{v['seconds']:.2f} s", BLUE),
        (
            d.micro[last]["fast_exact_pd_ms"] / 1000,
            f"{d.micro[last]['fast_exact_pd_ms']:.1f} ms",
            TEAL,
        ),
    ]:
        speed.annotate(
            caption,
            (last, value),
            xytext=(-8, 4),
            textcoords="offset points",
            ha="right",
            fontsize=7,
            color=color,
        )
    axes(pair, r"Paired semistable inputs, $r=4096$", "Median seconds")
    selected = [(n, u) for (n, sk), u in d.units.items() if sk == 4096]
    for i, (n, u) in enumerate(selected):
        pair.barh(i, u[3] / 1000, height=0.38, color=ORANGE, alpha=0.85)
        pair.barh(i - 0.28, u[4] / 1000, height=0.24, color=TEAL)
        pair.text(u[3] / 1000 + 0.045, i - 0.08, f"{u[3] / u[4]:.2f}×", va="center", fontsize=8)
    pair.set_yticks(range(len(selected)), [f"$N={n}$" for n, u in selected])
    pair.set_ylabel("")
    pair.grid(False)
    pair.set_xlabel("Median seconds  ·  partial (upper), full (lower)")
    pair.margins(x=0.18, y=0.23)
    return fig


def second(d):
    fig = plt.figure(figsize=(8.6, 4.9), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 0.68])
    gap = fig.add_subplot(grid[0, 0])
    small = fig.add_subplot(grid[1, 0])
    tree = fig.add_subplot(grid[:, 1])
    axes(gap, "A   Rank-four NTRU certificates", r"Upper gap $\eta$ (log scale)")
    for i, (q, seed, a, b, c) in enumerate(d.gaps):
        gap.plot(
            [0, 1, 2],
            [a, b, c],
            ["o-", "s--"][i],
            color=[BLUE, ORANGE][i],
            label=f"$q={q}$, seed {seed}",
        )
    gap.set_yscale("log")
    gap.set_xticks([0, 1, 2], ["Global", "Jacobi +\nquadric", "Field\nmultiplier"])
    gap.legend(frameon=False, fontsize=8)
    axes(small, "Rank-two gap and cutoff", r"$\eta$")
    gen = d.generic
    small.barh([1, 0], [d.hexgap, gen["eta_field"]], color=[TEAL, BLUE], height=0.35)
    small.axvline(0, c=INK, lw=0.7)
    small.axvline(gen["threshold_ln2_2N"], c=ORANGE, ls="--", lw=1)
    small.set_yticks(
        [1, 0],
        [
            f"{name}\n$N={row['N']}, m={row['m']}$"
            for name, row in (("Hexagonal", d.hexagonal), ("Generic", gen))
        ],
    )
    small.set_xlabel("Dashed line marks the generic cutoff")
    small.set_ylabel("")
    small.margins(x=0.36)
    axes(tree, "B   Primitive directions, seed 910")
    tree.axis("off")
    paths = sorted(d.leaves)
    ypos = {p: len(paths) - 1 - i for i, p in enumerate(paths)}

    def place(p):
        if p not in ypos:
            kids = [p + (i,) for i in (range(3) if not p else range(2))]
            ypos[p] = mean(place(k) for k in kids)
        return ypos[p]

    place(())
    for p, y in sorted(ypos.items(), key=lambda t: len(t[0])):
        if p:
            tree.plot([len(p) - 1, len(p)], [ypos[p[:-1]], y], color="#A3AEB4", lw=1.4, zorder=1)
        leaf = p in d.leaves
        tree.scatter(
            [len(p)],
            [y],
            c=TEAL if leaf else "white",
            edgecolor=TEAL if leaf else INK,
            s=38,
            zorder=2,
        )
        if leaf:
            tree.text(len(p) + 0.13, y, "".join(map(str, p)), va="center", fontsize=8.5)
    special = d.seeds[910]
    other = d.seeds[901]
    tree.set_xlim(-0.2, max(map(len, paths)) + 0.98)
    tree.set_ylim(-2.4, len(paths) + 0.2)
    tree.text(
        0.00, 0.98, f"Margin {margin(special):+.4f}  ·  $m=1$", transform=tree.transAxes, va="top"
    )
    aa = special["methods"]["adaptive"]
    tree.text(
        0,
        -1.0,
        f"{clearance(aa)} certified in {aa['seconds']:.2f} s   ·   real prime {clearance(special['methods']['real_prime'])}",
        fontsize=8.5,
    )
    tree.text(
        0,
        -1.62,
        f"Seed 901   {clearance(other['methods']['adaptive'])}   ·   margin {margin(other):+.6f}",
        fontsize=8.5,
    )
    tree.text(
        0,
        -2.23,
        f"Rank five   {d.counts[10]:,} → {d.counts[5]:,}  ({float(d.reduction):,.2f}×)",
        fontsize=8,
    )
    return fig


def third(d):
    fig = plt.figure(figsize=(8.6, 7.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.02, 1], width_ratios=[1, 1])
    palette = [GREY, PURPLE, BLUE, TEAL, INK, ORANGE]
    markers = ["x", "d", "o", "s", "^", "v"]
    for col, n in enumerate((64, 128)):
        ax = fig.add_subplot(grid[0, col])
        axes(
            ax,
            f"{'A   ' if col == 0 else ''}Planted recovery, $n={n}$",
            "Recovered fraction" if col == 0 else "",
        )
        for i, (method, label) in enumerate(METHODS.items()):
            runs = d.recovery.get((n, method))
            if not runs:
                continue
            pts = [
                (rho, mean(t["recovered"] for t in rows))
                for (dim, m, rho), rows in d.rho.items()
                if (dim, m) == (n, method)
            ]
            ax.plot(
                *zip(*pts),
                marker=markers[i],
                color=palette[i],
                linestyle=["--", "-.", ":", "-", "--", "-"][i],
                markersize=5,
                markerfacecolor="none" if i % 2 == 0 else palette[i],
                label=f"{label}  {score(runs)}",
            )
        ax.set_ylim(-0.06, 1.09)
        ax.set_xlabel(r"Target $\rho=\|(f,g)\|/\sqrt{q}$")
        ax.legend(
            frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2
        )
    ax = fig.add_subplot(grid[1, 0])
    axes(ax, "B   Exterior-line gaps", "")
    z = d.orbits["max_gap_by_orbit"]
    labels = [
        "Bivector, rank 6",
        "Trivector, rank 5",
        "Stable, positive",
        "Nilpotent, rank 6",
        "Stable, negative",
        "Example, line",
        "Example, polygon",
    ]
    v = [
        d.skew,
        z["rank5"],
        z["hitchin_pos"],
        z["nilpotent"],
        z["hitchin_neg"],
        -math.log(2) / 2,
        -math.log(3) / 4,
    ]
    pos = np.arange(len(v))[::-1]
    ax.hlines(pos, 0, v, color="#BDD2D4", lw=2)
    ax.scatter(v, pos, c=[BLUE] + [TEAL] * 4 + [ORANGE, PURPLE], s=25, zorder=3)
    ax.set_yticks(pos, labels)
    ax.set_xlabel("Log gap (last two rows: slope)")
    ax.set_xlim(-0.77, 0.055)
    ax.margins(y=0.1)
    ax.grid(axis="x")
    ax = fig.add_subplot(grid[1, 1])
    axes(ax, "Retained higher-rank audits")
    for i, (_, starts, checked, mx, gaps) in enumerate(d.hunts):
        y = len(d.hunts) - 1 - i
        ax.scatter(gaps, [y] * len(gaps), s=24, facecolors="none", edgecolors=BLUE, linewidths=0.8)
        ax.scatter([mx], [y], s=13, color=TEAL, zorder=3)
    ax.set_yticks(range(len(d.hunts)), [r[0] for r in reversed(d.hunts)], fontsize=7.5)
    ax.set_xscale("symlog", linthresh=1e-6)
    ax.set_xlim(-1.7, 1e-6)
    ticks = [-1, -0.01, -0.0001, 0]
    ax.set_xticks(ticks, [r"$-1$", r"$-10^{-2}$", r"$-10^{-4}$", "0"])
    ax.set_xlabel("Witness log gap (symmetric log scale)")
    ax.margins(y=0.14)
    return fig


def render(d, root: Path):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.edgecolor": "#899399",
            "lines.linewidth": 1.4,
            "lines.markersize": 4,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )
    for name, make in zip(NAMES, (first, second, third)):
        fig = make(d)
        for directory, ext, meta in [
            (
                "paper/figures",
                "pdf",
                {"CreationDate": None, "ModDate": None, "Creator": "degalaxify-filt"},
            ),
            ("docs/figures", "png", {"Software": "degalaxify-filt"}),
        ]:
            path = root / directory / (name + "." + ext)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=300, metadata=meta)
        plt.close(fig)
