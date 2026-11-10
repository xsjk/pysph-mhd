"""Plot argon mean-charge contours from the plasma EOS table."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator

from . import DATA


def main():
    root = Path(__file__).resolve().parents[2]
    with np.load(DATA / "plasma_eos.npz") as table:
        density, temperature, charge = table["n_m3"], table["T_eV"], table["Ar_Z"]
    assert charge.shape == (density.size, temperature.size)
    levels = np.arange(0.5, 18, 1)

    font = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    fontManager.addfont(font)
    mpl.rcParams.update({"font.family": ["DejaVu Sans", FontProperties(fname=font).get_name()], "font.size": 10, "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": False})
    fig = plt.figure(figsize=(5.2, 4.35))
    ax = fig.add_axes([0.15, 0.17, 0.70, 0.72])
    mesh = ax.pcolormesh(density, temperature, charge.T, cmap="YlGnBu", vmin=0, vmax=18, shading="nearest", alpha=0.85, rasterized=True)
    contours = ax.contour(density, temperature, charge.T, levels=levels, colors="black", linestyles="dashed", linewidths=0.55)
    assert np.array_equal(contours.levels, levels)
    ax.set(xscale="log", yscale="log", xlim=(1e14, 1e27), ylim=(0.3, 1e4), xlabel="数密度 n / m⁻³", ylabel="温度 T / eV")

    edge_index = np.searchsorted(density, 1e27)
    assert np.isclose(density[edge_index], 1e27, rtol=1e-14, atol=0)
    crossings = np.interp(levels, charge[edge_index], temperature)
    right_ticks = np.sqrt(crossings[:-1] * crossings[1:])
    right_axis = ax.secondary_yaxis("right")
    right_axis.set_yticks(right_ticks, labels=[str(q) if q in (1, 8, 16) else "" for q in range(1, 18)])
    right_axis.yaxis.set_minor_locator(NullLocator())
    right_axis.tick_params(length=4, labelsize=8, colors="#526a79")
    right_axis.spines["right"].set_color("#9aabb5")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="major", length=4, colors="#526a79")
    ax.tick_params(which="minor", length=2, colors="#9aabb5")
    for spine in ax.spines.values():
        spine.set_color("#9aabb5")

    color_ax = fig.add_axes([0.30, 0.905, 0.55, 0.024])
    bar = fig.colorbar(mesh, cax=color_ax, orientation="horizontal", ticks=np.arange(19))
    bar.ax.xaxis.set_ticks_position("top")
    bar.ax.tick_params(length=0, pad=3, labelsize=5.5, colors="#526a79")
    bar.outline.set_visible(False)
    for level in levels:
        bar.ax.axvline(level, color="black", linestyle="--", linewidth=0.4)
    fig.text(0.15, 0.917, r"Ar  $\overline{Z}$", color="#526a79", fontsize=11, va="center")
    output = root / "visualization/argon_eos"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"argon_mean_charge.{extension}", dpi=360, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(output / "argon_mean_charge.png")


if __name__ == "__main__":
    main()
