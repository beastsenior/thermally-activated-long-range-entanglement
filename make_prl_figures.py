import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "generated_figures"
DATA.mkdir(exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def dimer_yield(L, beta):
    if math.isinf(beta):
        return 0.0
    y = math.exp(-beta)
    a = np.zeros(L + 2, dtype=np.float64)
    a[0] = 1.0
    for ell in range(L):
        old = a.copy()
        a.fill(0.0)
        a[0] = old[0] + y * old[1]
        upper = ell + 2
        a[1:upper] = old[1:upper] + y * (
            old[0 : upper - 1] + old[1:upper] + old[2 : upper + 1]
        )
        a /= max(a.max(), 1e-300)
    p = a[: L + 1] ** 2
    p /= p.sum()
    j = np.arange(L + 1)
    return float(np.sum(p * np.log2(2 * j + 1)))


def asymptotic_constant(beta):
    gamma = 0.5772156649015329
    kappa = math.exp(-beta) / (1.0 + 3.0 * math.exp(-beta))
    return 0.5 * math.log2(2.0 * kappa) + (1.0 - gamma / 2.0) / math.log(2.0)


PANEL_SIZE = (2.32, 2.05)
DIMER_COLORS = ["#4477AA", "#228833", "#EE6677", "#AA3377"]
BETA_COLORS = ["#4477AA", "#228833", "#CC6677"]


def set_plot_style():
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 6.4,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "font.family": "serif",
        "mathtext.fontset": "stix",
    })


def new_panel(label):
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    fig.subplots_adjust(left=0.24, right=0.97, bottom=0.23, top=0.96)
    ax.text(0.02, 0.98, label, transform=ax.transAxes,
            va="top", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def save_panel(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)


def figure_exact_model():
    set_plot_style()

    fig, ax = new_panel("(a)")
    temperatures = np.r_[0.0, np.geomspace(0.035, 2.0, 80)]
    for color, L in zip(DIMER_COLORS, (16, 64, 256, 1024)):
        vals = [0.0 if T == 0 else dimer_yield(L, 1.0 / T) for T in temperatures]
        ax.plot(temperatures, vals, color=color, label=fr"$N={4*L}$")
    ax.set_xlabel(r"$T/\Delta$")
    ax.set_ylabel(r"$E_D$ (ebits)")
    ax.set_xlim(0, 1.2)
    ax.legend(frameon=False, ncol=2, loc="lower right",
              handlelength=1.6, columnspacing=0.8)
    save_panel(fig, "fig1a_exact_activation")

    fig, ax = new_panel("(b)")
    xs = np.geomspace(0.015, 8.0, 70)
    for color, L in zip(DIMER_COLORS, (16, 64, 256, 1024)):
        vals = [dimer_yield(L, -math.log(x / L)) for x in xs]
        ax.plot(xs, vals, color=color, label=fr"$N={4*L}$")
    ax.set_xscale("log")
    ax.set_xlabel(r"$x=L e^{-\Delta/T}$")
    ax.set_ylabel(r"$E_D$ (ebits)")
    ax.legend(frameon=False, ncol=2, loc="upper left",
              bbox_to_anchor=(0.0, 0.88), handlelength=1.6,
              columnspacing=0.8)
    save_panel(fig, "fig1b_crossover_collapse")

    fig, ax = new_panel("(c)")
    Ls = np.array([8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256])
    for color, beta in zip(BETA_COLORS, (0.0, 1.0, 2.0)):
        vals = np.array([dimer_yield(int(L), beta) - 0.5 * math.log2(L) for L in Ls])
        ax.plot(1.0 / Ls, vals, "o-", ms=2.8, lw=1, color=color,
                label=fr"$\beta\Delta={beta:g}$")
        ax.axhline(asymptotic_constant(beta), color=color, ls="--", lw=0.7)
    ax.set_xlabel(r"$1/L$")
    ax.set_ylabel(r"$E_D-\frac{1}{2}\log_2L$")
    ax.legend(frameon=False, loc="center right", handlelength=1.6)
    save_panel(fig, "fig1c_exact_asymptotics")


def read_ed_data():
    data = {}
    with (DATA / "nonintegrable_ed_data.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            beta = float(row["betaJ"])
            n = int(row["N"])
            data.setdefault(beta, {})[n] = float(row["representation_yield_bits"])
    return data


def read_pj_data():
    rows = []
    with (DATA / "nonintegrable_pj_data.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append({key: float(value) for key, value in row.items()})
    return rows


ED_DATA = read_ed_data()


def figure_nonintegrable():
    set_plot_style()
    colors = {0.0: "#4477AA", 0.25: "#228833", 0.5: "#CC6677", 1.0: "#AA3377"}
    markers = {0: "o", 1: "s"}
    linestyles = {0: "-", 1: "--"}

    fig, ax = new_panel("(a)")
    for beta in (0.25, 0.5, 1.0):
        ns = np.array(sorted(ED_DATA[beta]))
        vals = np.array([ED_DATA[beta][int(n)] for n in ns])
        for parity in (0, 1):
            select = ((ns // 2).astype(int) % 2) == parity
            ax.plot(np.log2(ns[select]), vals[select], marker=markers[parity],
                    ls=linestyles[parity], ms=3.2, lw=0.8,
                    color=colors[beta])
    ax.set_xlabel(r"$\log_2N$")
    ax.set_ylabel(r"$Y_N$ (ebits)")
    temperature_handles = [
        Line2D([], [], color=colors[beta], lw=1.2,
               label=fr"$\beta J={beta:g}$")
        for beta in (0.25, 0.5, 1.0)
    ]
    ax.legend(handles=temperature_handles, frameon=False, loc="lower right",
              handlelength=1.7)
    save_panel(fig, "fig2a_nonintegrable_yield")

    fig, ax = new_panel("(b)")
    for beta in (0.25, 0.5, 1.0):
        ns = np.array(sorted(ED_DATA[beta]))
        residual = np.array([ED_DATA[beta][int(n)] - 0.5 * np.log2(n) for n in ns])
        for parity in (0, 1):
            select = ((ns // 2).astype(int) % 2) == parity
            ax.plot(1.0 / ns[select], residual[select], marker=markers[parity],
                    ls=linestyles[parity], ms=3.2, lw=0.8, color=colors[beta])
    ax.set_xlabel(r"$1/N$")
    ax.set_ylabel(r"$Y_N-\frac{1}{2}\log_2N$")
    ax.set_ylim(-0.88, 0.10)
    temperature_handles = [
        Line2D([], [], color=colors[beta], lw=1.2,
               label=fr"$\beta J={beta:g}$")
        for beta in (0.25, 0.5, 1.0)
    ]
    ax.legend(
        handles=temperature_handles, frameon=False, loc="upper right",
        bbox_to_anchor=(1.01, 0.91), ncol=3, handlelength=1.2,
        columnspacing=0.7
    )
    save_panel(fig, "fig2b_fixed_half_residual")

    fig, ax = new_panel("(c)")
    pj_rows = read_pj_data()
    size_colors = {8: "#4477AA", 12: "#228833", 16: "#AA3377"}
    for n in (8, 12, 16):
        selected = [row for row in pj_rows if row["N"] == n and row["betaJ"] == 0.5]
        xs = np.array([row["j"] / math.sqrt(n) for row in selected])
        cdf = np.cumsum([row["probability"] for row in selected])
        ax.step(xs, cdf, where="post", lw=1.1, color=size_colors[n],
                label=fr"$N={n}$")
        ax.plot(xs, cdf, "o", ms=2.6, color=size_colors[n])
    ax.set_xlabel(r"$j/\sqrt{N}$")
    ax.set_ylabel(r"$\Pr(J_A\leq j)$")
    ax.set_ylim(0, 1.04)
    ax.legend(frameon=False, loc="lower right", handlelength=1.7)
    save_panel(fig, "fig2c_rescaled_spin_cdf")


if __name__ == "__main__":
    figure_exact_model()
    figure_nonintegrable()
