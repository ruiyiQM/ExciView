#!/usr/bin/env python3
"""Generate ExciView GitHub Pages showcase assets from real ETH Euler LiF data.

Reads only committed files under ``examples/conditional_density/`` and
``docs/assets/exciview-emblem.svg``. Uses strictly non-negative periodic
trilinear interpolation on the (001) plane and 27-neighbor minimum-image
convention (MIC) radial probability statistics.
"""

from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


RY_TO_EV = 27.211386245988 / 2.0


def load_lif_dataset(repo_root: Path) -> dict:
    """Load real ETH Euler LiF conditional density and excitation energies."""
    base = repo_root / "examples" / "conditional_density"
    npz_path = base / "expected" / "conditional-density.npz"
    json_path = base / "expected" / "conditional-density.json"
    tda_energy_path = base / "input" / "libbse.d" / "Excitation_Energy_singlet.dat"
    full_energy_path = base / "input" / "libbse.d" / "Excitation_Energy_full_singlet.dat"

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as data:
        arrays = {key: np.array(data[key]) for key in data.files}

    e_tda_ev = float(np.loadtxt(tda_energy_path).reshape(-1)[0]) * RY_TO_EV
    e_full_ev = float(np.loadtxt(full_energy_path).reshape(-1)[0]) * RY_TO_EV

    return {
        "meta": meta,
        "density": arrays["density"],
        "origin": arrays["origin_angstrom"],
        "cell": arrays["cell_angstrom"],
        "fixed_pos": arrays["fixed_position_angstrom"],
        "atom_positions": arrays["atom_positions_angstrom"],
        "atom_numbers": arrays["atom_numbers"],
        "kpoints": arrays["kpoints"],
        "e_tda_ev": e_tda_ev,
        "e_full_ev": e_full_ev,
    }


def periodic_trilinear_slice(
    density: np.ndarray,
    origin: np.ndarray,
    cell: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """Evaluate strictly non-negative periodic trilinear interpolation."""
    shape = np.asarray(density.shape, dtype=int)
    inv_cell = np.linalg.inv(cell)
    frac = (points - origin) @ inv_cell
    frac = frac - np.floor(frac)
    coord = frac * shape
    lower = np.floor(coord).astype(int)
    weight = coord - lower
    upper = (lower + 1) % shape
    lower = lower % shape

    out = np.zeros(points.shape[:-1], dtype=np.float64)
    for cx, cy, cz in product((0, 1), repeat=3):
        ix = upper[..., 0] if cx else lower[..., 0]
        iy = upper[..., 1] if cy else lower[..., 1]
        iz = upper[..., 2] if cz else lower[..., 2]
        wx = weight[..., 0] if cx else (1.0 - weight[..., 0])
        wy = weight[..., 1] if cy else (1.0 - weight[..., 1])
        wz = weight[..., 2] if cz else (1.0 - weight[..., 2])
        out += wx * wy * wz * density[ix, iy, iz]
    return out


def compute_mic_radial_data(
    density: np.ndarray,
    origin: np.ndarray,
    cell: np.ndarray,
    fixed_pos: np.ndarray,
    meta: dict,
) -> dict:
    """Compute 27-neighbor Euclidean MIC distances and verify against JSON."""
    shape = np.asarray(density.shape, dtype=int)
    dv = abs(float(np.linalg.det(cell))) / density.size
    inv_cell = np.linalg.inv(cell)
    offset = (origin - fixed_pos) @ inv_cell
    neighbors = np.array(list(product((-1, 0, 1), repeat=3)), dtype=float) @ cell

    ids = np.arange(density.size)
    frac = np.array(np.unravel_index(ids, density.shape)).T / shape + offset
    frac -= np.rint(frac)
    disp = frac @ cell
    disps = disp[:, None, :] + neighbors
    d2 = np.einsum("...i,...i->...", disps, disps)
    radii = np.sqrt(d2.min(axis=-1))
    mass = density.ravel() * dv

    r_rms = math.sqrt(float(mass @ (radii**2)))
    r_mean = float(mass @ radii)
    json_rms = float(meta["descriptors"]["rms_radius_angstrom"])
    json_mean = float(meta["descriptors"]["mean_distance_angstrom"])
    if not (math.isclose(r_rms, json_rms, rel_tol=1e-11)
            and math.isclose(r_mean, json_mean, rel_tol=1e-11)):
        raise ValueError(
            f"MIC descriptors disagree with JSON: computed ({r_rms}, {r_mean}) "
            f"vs JSON ({json_rms}, {json_mean})"
        )

    r_max = float(radii.max())
    edges = np.linspace(0.0, math.ceil(r_max / 0.16) * 0.16, 25)
    weights, _ = np.histogram(radii, bins=edges, weights=mass)
    dr = np.diff(edges)
    pdf = weights / dr  # Å^-1, integrates to 1.0
    centers = 0.5 * (edges[:-1] + edges[1:])

    return {
        "edges": edges,
        "centers": centers,
        "dr": dr,
        "pdf": pdf,
        "r_rms": r_rms,
        "r_mean": r_mean,
        "r_max": r_max,
    }


def extract_001_plane_geometry(dataset: dict, half_extent: float) -> dict:
    """Locate the nodal F reference site and all (001)-plane atoms in window."""
    atoms_pos = dataset["atom_positions"]
    atoms_num = dataset["atom_numbers"]
    fixed_pos = dataset["fixed_pos"]
    cell = dataset["cell"]

    # Identify the F atom closest to the fixed hole (rejected nodal site).
    dists = np.linalg.norm(atoms_pos - fixed_pos, axis=1)
    nodal_idx = int(np.argmin(dists))
    nodal_pos = atoms_pos[nodal_idx]
    hole_rel = fixed_pos - nodal_pos

    # Periodically tile all atoms in the BvK cell and select those on z = z_h.
    shifts = np.array(list(product(range(-2, 3), repeat=3)), dtype=float) @ cell
    tiled_pos = (atoms_pos[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
    tiled_num = np.repeat(atoms_num, len(shifts))
    rel = tiled_pos - nodal_pos
    in_plane = (
        (np.abs(rel[:, 2]) < 1e-5)
        & (np.abs(rel[:, 0]) <= half_extent + 1e-5)
        & (np.abs(rel[:, 1]) <= half_extent + 1e-5)
    )

    li_pts: list[np.ndarray] = []
    f_pts: list[np.ndarray] = []
    for num, pos in zip(tiled_num[in_plane], rel[in_plane]):
        bucket = li_pts if int(num) == 3 else f_pts
        if not any(np.allclose(pos, existing, atol=1e-4) for existing in bucket):
            bucket.append(pos)

    li_arr = np.asarray(li_pts, dtype=float)
    f_arr = np.asarray(f_pts, dtype=float)

    # Derive exact NN Li and NNN F distances directly from the crystal lattice.
    li_dists = np.linalg.norm(li_arr, axis=1)
    f_dists = np.linalg.norm(f_arr, axis=1)
    nn_li = float(li_dists[li_dists > 1e-5].min())
    nnn_f = float(f_dists[f_dists > 1e-5].min())

    return {
        "nodal_pos": nodal_pos,
        "hole_rel": hole_rel,
        "li_xy": li_arr[:, :2],
        "f_xy": f_arr[:, :2],
        "nn_li": nn_li,
        "nnn_f": nnn_f,
    }


def _light_colormap() -> mcolors.LinearSegmentedColormap:
    """Perceptually smooth light-paper sequential map (ivory-sky -> sapphire -> deep indigo)."""
    stops = [
        (0.00, "#f8fafc"),
        (0.14, "#e0f2fe"),
        (0.32, "#7dd3fc"),
        (0.54, "#0284c7"),
        (0.76, "#1d4ed8"),
        (0.91, "#312e81"),
        (1.00, "#0f172a"),
    ]
    return mcolors.LinearSegmentedColormap.from_list("exciview_light", stops, N=256)


def _themes() -> dict[str, dict]:
    return {
        "dark": {
            "fig_bg": "#161b22",
            "card_border": "#30363d",
            "panel_bg": "#0d1117",
            "text_primary": "#e6edf3",
            "text_secondary": "#9da7b3",
            "text_muted": "#7d8590",
            "spine": "#30363d",
            "grid": "#21262d",
            "cmap": plt.get_cmap("inferno"),
            "contour_color": "#ffffff",
            "contour_alpha": 0.20,
            "li_face": "#0d1117",
            "li_edge": "#38bdf8",
            "f_face": "#1e293b",
            "f_edge": "#cbd5e1",
            "nodal_edge": "#fb7185",
            "hole_color": "#2dd4bf",
            "hole_halo": "#0d1117",
            "bar_fill": "#38bdf8",
            "bar_alpha": 0.34,
            "bar_edge": "#38bdf8",
            "step_color": "#7dd3fc",
            "shell_line": "#6e7681",
            "shell_text": "#9da7b3",
            "mean_color": "#38bdf8",
            "rms_color": "#f97316",
            "badge_bg": "#1c2430",
            "badge_edge": "#30363d",
            "badge_text": "#e6edf3",
            "legend_bg": "#0d1117",
            "legend_edge": "#30363d",
        },
        "light": {
            "fig_bg": "#ffffff",
            "card_border": "#d0d7de",
            "panel_bg": "#f8fafc",
            "text_primary": "#0f172a",
            "text_secondary": "#475569",
            "text_muted": "#64748b",
            "spine": "#cbd5e1",
            "grid": "#e2e8f0",
            "cmap": _light_colormap(),
            "contour_color": "#0f172a",
            "contour_alpha": 0.16,
            "li_face": "#ffffff",
            "li_edge": "#0284c7",
            "f_face": "#f1f5f9",
            "f_edge": "#475569",
            "nodal_edge": "#e11d48",
            "hole_color": "#ea580c",
            "hole_halo": "#ffffff",
            "bar_fill": "#0284c7",
            "bar_alpha": 0.24,
            "bar_edge": "#0284c7",
            "step_color": "#0369a1",
            "shell_line": "#94a3b8",
            "shell_text": "#475569",
            "mean_color": "#0284c7",
            "rms_color": "#ea580c",
            "badge_bg": "#f1f5f9",
            "badge_edge": "#cbd5e1",
            "badge_text": "#0f172a",
            "legend_bg": "#ffffff",
            "legend_edge": "#cbd5e1",
        },
    }


def _format_sci(value: float) -> str:
    if value == 0.0:
        return "0"
    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = value / (10.0**exponent)
    return rf"${mantissa:.1f}\times 10^{{{exponent}}}$"


def _format_sci_html(value: float) -> str:
    if value == 0.0:
        return "0"
    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = value / (10.0**exponent)
    exp_str = f"&minus;{abs(exponent)}" if exponent < 0 else str(exponent)
    mant_str = f"&minus;{abs(mantissa):.1f}" if mantissa < 0 else f"{mantissa:.1f}"
    return f"{mant_str}&times;10<sup>{exp_str}</sup>"


def render_hero(
    theme_name: str,
    dataset: dict,
    slice_grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    geom: dict,
    radial: dict,
    half_extent: float,
    out_path: Path,
) -> None:
    """Render one publication-grade dual-panel ExciView hero figure."""
    theme = _themes()[theme_name]
    meta = dataset["meta"]
    xs, ys, rho_slice = slice_grid
    vmax = float(rho_slice.max())
    nodal_z = float(geom["nodal_pos"][2])
    parseval = float(meta["parseval_relative_error"])
    ipv = float(meta["descriptors"]["inverse_participation_volume_angstrom3"])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": True,
        "savefig.dpi": 220,
    })

    fig = plt.figure(figsize=(11.2, 4.65), dpi=220, facecolor=theme["fig_bg"])

    # Outer subtle card border so the figure frames cleanly on GitHub pages.
    card_border = mpatches.FancyBboxPatch(
        (0.004, 0.008),
        0.992,
        0.984,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure,
        facecolor=theme["fig_bg"],
        edgecolor=theme["card_border"],
        linewidth=1.1,
        zorder=-10,
    )
    fig.patches.append(card_border)

    # Top suptitle + concise provenance subtitle.
    fig.text(
        0.032,
        0.938,
        r"Rock-salt LiF Lowest Bound Singlet Exciton — Coherent Conditional Electron Density $\rho_e(\mathbf{r}\mid\mathbf{r}_h)$",
        color=theme["text_primary"],
        fontsize=11.3,
        fontweight="bold",
        va="top",
        ha="left",
    )
    fig.text(
        0.032,
        0.880,
        (
            r"Real ETH Euler FHI-aims $G_0W_0$ + HGAQ/LibBSE ($a = 4.028\,\mathrm{\AA}$, "
            r"$2\times 2\times 2$ $k$-mesh, $8^3$ primitive / $16^3$ BvK grid)  ·  "
            r"Non-negative periodic trilinear $(001)$ slice"
        ),
        color=theme["text_secondary"],
        fontsize=8.25,
        va="top",
        ha="left",
    )

    # Exact square geometry for Panel (a) so colorbar sits snugly beside it.
    ax_h = 0.545
    ax_w_map = ax_h * (4.65 / 11.2)
    ax_map = fig.add_axes([0.072, 0.215, ax_w_map, ax_h])
    ax_cbar = fig.add_axes([0.072 + ax_w_map + 0.013, 0.215, 0.0145, ax_h])
    # Right panel: radial probability density P(r).
    ax_rad = fig.add_axes([0.448, 0.215, 0.520, ax_h])

    # --- Panel (a): (001) cross-section ---
    ax_map.set_facecolor(theme["panel_bg"])
    im = ax_map.imshow(
        rho_slice,
        origin="lower",
        extent=(-half_extent, half_extent, -half_extent, half_extent),
        cmap=theme["cmap"],
        vmin=0.0,
        vmax=vmax,
        interpolation="bilinear",
        aspect="equal",
        zorder=1,
    )
    contour_levels = np.array([0.015, 0.035, 0.060, 0.080])
    contour_levels = contour_levels[contour_levels < vmax]
    if len(contour_levels):
        ax_map.contour(
            xs,
            ys,
            rho_slice,
            levels=contour_levels,
            colors=theme["contour_color"],
            alpha=theme["contour_alpha"],
            linewidths=0.75,
            zorder=2,
        )

    # Keep interior crystal sites only (avoids half-clipped markers on ±a frame edges).
    interior_limit = half_extent - 0.2
    f_xy = geom["f_xy"]
    f_non_nodal = f_xy[
        (np.linalg.norm(f_xy, axis=1) > 1e-4)
        & (np.abs(f_xy[:, 0]) < interior_limit)
        & (np.abs(f_xy[:, 1]) < interior_limit)
    ]
    li_xy = geom["li_xy"]
    li_interior = li_xy[
        (np.abs(li_xy[:, 0]) < interior_limit)
        & (np.abs(li_xy[:, 1]) < interior_limit)
    ]

    ax_map.scatter(
        li_interior[:, 0],
        li_interior[:, 1],
        s=38,
        marker="o",
        facecolor=theme["li_face"],
        edgecolor=theme["li_edge"],
        linewidths=1.45,
        zorder=4,
    )
    ax_map.scatter(
        f_non_nodal[:, 0],
        f_non_nodal[:, 1],
        s=30,
        marker="s",
        facecolor=theme["f_face"],
        edgecolor=theme["f_edge"],
        linewidths=1.1,
        zorder=4,
    )
    # Fixed hole r_h at (+0.25, 0) in F 2p lobe (subtle halo beneath ring + crisp X on top).
    hx, hy = float(geom["hole_rel"][0]), float(geom["hole_rel"][1])
    ax_map.scatter(
        [hx],
        [hy],
        s=78,
        marker="X",
        facecolor=theme["hole_halo"],
        edgecolor=theme["hole_halo"],
        linewidths=1.4,
        zorder=5,
    )
    # Rejected nodal F site at (0, 0) — complete unbroken ring matches legend identically.
    ax_map.scatter(
        [0.0],
        [0.0],
        s=62,
        marker="o",
        facecolor="none",
        edgecolor=theme["nodal_edge"],
        linewidths=1.6,
        zorder=6,
    )
    ax_map.scatter(
        [hx],
        [hy],
        s=58,
        marker="X",
        facecolor=theme["hole_color"],
        edgecolor=theme["hole_halo"],
        linewidths=0.45,
        zorder=7,
    )

    ax_map.set_xlim(-half_extent, half_extent)
    ax_map.set_ylim(-half_extent, half_extent)
    ticks = [-4.0, -2.0, 0.0, 2.0, 4.0]
    ax_map.set_xticks(ticks)
    ax_map.set_yticks(ticks)
    ax_map.set_xlabel(r"$\Delta x = x - x_{\mathrm{F}}$ ($\mathrm{\AA}$)", color=theme["text_primary"], fontsize=8.8, labelpad=4)
    ax_map.set_ylabel(r"$\Delta y = y - y_{\mathrm{F}}$ ($\mathrm{\AA}$)", color=theme["text_primary"], fontsize=8.8, labelpad=3)
    ax_map.set_title(
        f"(a) (001) Plane at z = {nodal_z:.3f} Å",
        color=theme["text_primary"],
        fontsize=9.3,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax_map.tick_params(colors=theme["text_secondary"], labelsize=8.0, length=3.2, width=0.8)
    for spine in ax_map.spines.values():
        spine.set_edgecolor(theme["spine"])
        spine.set_linewidth(0.9)

    # Colorbar
    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label(
        r"$\rho_e(\mathbf{r}\mid\mathbf{r}_h)$ ($\mathrm{\AA}^{-3}$)",
        color=theme["text_primary"],
        fontsize=8.4,
        labelpad=6,
    )
    cbar.ax.tick_params(colors=theme["text_secondary"], labelsize=7.7, length=2.8, width=0.8)
    cbar.outline.set_edgecolor(theme["spine"])
    cbar.outline.set_linewidth(0.8)

    # Dedicated clean legend strip below Panel (a) so zero data pixels are covered.
    legend_handles = [
        mlines.Line2D([], [], marker="X", linestyle="None", markersize=7.2,
                      markerfacecolor=theme["hole_color"], markeredgecolor=theme["hole_halo"],
                      markeredgewidth=0.6, label=r"Fixed hole $\mathbf{r}_h$ ($+0.25\,\mathrm{\AA}$)"),
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=6.6,
                      markerfacecolor="none", markeredgecolor=theme["nodal_edge"],
                      markeredgewidth=1.55, label="Rejected F node"),
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=5.8,
                      markerfacecolor=theme["li_face"], markeredgecolor=theme["li_edge"],
                      markeredgewidth=1.35, label="Li site"),
        mlines.Line2D([], [], marker="s", linestyle="None", markersize=5.2,
                      markerfacecolor=theme["f_face"], markeredgecolor=theme["f_edge"],
                      markeredgewidth=1.05, label="F site"),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.032, 0.028),
        ncol=4,
        frameon=True,
        fancybox=True,
        facecolor=theme["legend_bg"],
        edgecolor=theme["legend_edge"],
        framealpha=0.96,
        fontsize=7.6,
        handletextpad=0.35,
        columnspacing=1.05,
        borderpad=0.44,
    )
    for txt in leg.get_texts():
        txt.set_color(theme["text_primary"])
    leg.get_frame().set_linewidth(0.75)

    # --- Panel (b): 27-neighbor MIC radial probability distribution P(r) ---
    ax_rad.set_facecolor(theme["panel_bg"])
    edges = radial["edges"]
    pdf = radial["pdf"]
    centers = radial["centers"]
    dr = radial["dr"]

    ax_rad.bar(
        centers,
        pdf,
        width=dr * 0.92,
        color=theme["bar_fill"],
        alpha=theme["bar_alpha"],
        edgecolor=theme["bar_edge"],
        linewidth=0.75,
        zorder=2,
    )
    ax_rad.stairs(pdf, edges, color=theme["step_color"], linewidth=1.35, zorder=3)

    ymax = float(pdf.max()) * 1.29
    ax_rad.set_xlim(0.0, float(edges[-1]) + 0.08)
    ax_rad.set_ylim(0.0, ymax)

    # Crystal coordination shells: NN Li and NNN F.
    nn_li = geom["nn_li"]
    nnn_f = geom["nnn_f"]
    for shell_r, label, dx_text, ha in [
        (nn_li, f"NN Li\n{nn_li:.2f} Å", -0.06, "right"),
        (nnn_f, f"NNN F\n{nnn_f:.2f} Å", 0.07, "left"),
    ]:
        ax_rad.axvline(
            shell_r,
            color=theme["shell_line"],
            linestyle=":",
            linewidth=1.15,
            alpha=0.9,
            zorder=1,
        )
        ax_rad.text(
            shell_r + dx_text,
            ymax * 0.955,
            label,
            color=theme["shell_text"],
            fontsize=7.6,
            ha=ha,
            va="top",
            linespacing=1.18,
            zorder=5,
        )

    # Mean distance <r> and RMS radius r_rms with collision-free callouts.
    r_mean = radial["r_mean"]
    r_rms = radial["r_rms"]
    ax_rad.axvline(
        r_mean,
        color=theme["mean_color"],
        linestyle="--",
        linewidth=1.35,
        zorder=4,
    )
    ax_rad.axvline(
        r_rms,
        color=theme["rms_color"],
        linestyle="-",
        linewidth=1.65,
        zorder=4,
    )

    ax_rad.annotate(
        rf"$\langle r \rangle = {r_mean:.2f}\,\mathrm{{\AA}}$",
        xy=(r_mean, ymax * 0.66),
        xytext=(r_mean - 0.92, ymax * 0.66),
        color=theme["mean_color"],
        fontsize=8.2,
        fontweight="bold",
        ha="right",
        va="center",
        arrowprops={
            "arrowstyle": "-|>,head_length=0.45,head_width=0.22",
            "color": theme["mean_color"],
            "lw": 1.0,
        },
        zorder=6,
    )
    ax_rad.annotate(
        rf"$r_{{\mathrm{{rms}}}} = {r_rms:.2f}\,\mathrm{{\AA}}$",
        xy=(r_rms, ymax * 0.785),
        xytext=(r_rms - 0.92, ymax * 0.785),
        color=theme["rms_color"],
        fontsize=8.2,
        fontweight="bold",
        ha="right",
        va="center",
        arrowprops={
            "arrowstyle": "-|>,head_length=0.45,head_width=0.22",
            "color": theme["rms_color"],
            "lw": 1.05,
        },
        zorder=6,
    )

    # Subtle normalization note in open top-left corner of Panel (b).
    ax_rad.text(
        0.025,
        0.935,
        r"$\int_0^{r_{\max}} P(r)\,\mathrm{d}r = 1$",
        transform=ax_rad.transAxes,
        color=theme["text_muted"],
        fontsize=7.9,
        ha="left",
        va="top",
    )

    ax_rad.grid(axis="y", color=theme["grid"], linewidth=0.75, zorder=0)
    ax_rad.set_axisbelow(True)
    ax_rad.set_xlabel(r"27-neighbor MIC electron–hole distance $r$ ($\mathrm{\AA}$)", color=theme["text_primary"], fontsize=8.8, labelpad=4)
    ax_rad.set_ylabel(r"Radial probability density $P(r)$ ($\mathrm{\AA}^{-1}$)", color=theme["text_primary"], fontsize=8.8, labelpad=4)
    ax_rad.set_title(
        "(b) Radial Probability Distribution P(r)",
        color=theme["text_primary"],
        fontsize=9.3,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax_rad.tick_params(colors=theme["text_secondary"], labelsize=8.0, length=3.2, width=0.8)
    for name, spine in ax_rad.spines.items():
        if name in ("top", "right"):
            spine.set_visible(False)
        else:
            spine.set_edgecolor(theme["spine"])
            spine.set_linewidth(0.9)

    # Crisp physics summary pill aligned cleanly with the Panel (a) legend footer.
    summary_text = (
        f"TDA {dataset['e_tda_ev']:.3f} eV  ·  "
        f"Full-BSE {dataset['e_full_ev']:.3f} eV  ·  "
        f"IPV {ipv:.1f} Å³  ·  "
        f"Parseval {_format_sci(parseval)}"
    )
    fig.text(
        0.968,
        0.056,
        summary_text,
        color=theme["badge_text"],
        fontsize=7.75,
        ha="right",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.40,rounding_size=0.25",
            "facecolor": theme["badge_bg"],
            "edgecolor": theme["badge_edge"],
            "linewidth": 0.75,
        },
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=theme["fig_bg"])
    plt.close(fig)


def write_landing_page(out_dir: Path, dataset: dict, radial: dict) -> None:
    """Write a minimal static GitHub Pages showcase & redirect landing page."""
    parseval = float(dataset["meta"]["parseval_relative_error"])
    parseval_html = _format_sci_html(parseval)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ExciView — BSE Exciton Wavefunction Analysis</title>
  <link rel="canonical" href="https://github.com/ruiyiQM/ExciView">
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #ffffff;
      --fg: #0f172a;
      --muted: #475569;
      --border: #d0d7de;
      --accent: #0284c7;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0d1117;
        --fg: #e6edf3;
        --muted: #9da7b3;
        --border: #30363d;
        --accent: #38bdf8;
      }}
    }}
    body {{
      margin: 0;
      padding: 2.5rem 1.25rem;
      background: var(--bg);
      color: var(--fg);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      line-height: 1.55;
      text-align: center;
    }}
    main {{
      max-width: 960px;
      margin: 0 auto;
    }}
    header img {{
      width: 68px;
      height: 68px;
    }}
    h1 {{
      margin: 0.45rem 0 0.35rem;
      font-size: 2rem;
    }}
    p.lead {{
      margin: 0 auto 1.25rem;
      max-width: 680px;
      color: var(--muted);
    }}
    a.cta {{
      display: inline-block;
      margin-bottom: 1.75rem;
      padding: 0.55rem 1.15rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      color: var(--accent);
      text-decoration: none;
      font-weight: 600;
    }}
    figure {{
      margin: 0;
    }}
    figure img {{
      width: 100%;
      height: auto;
      border-radius: 8px;
    }}
    figcaption {{
      margin-top: 0.75rem;
      font-size: 0.9rem;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <img src="assets/v1/exciview-emblem.svg" alt="ExciView logo">
      <h1>ExciView</h1>
      <p class="lead">
        Bethe&ndash;Salpeter equation (BSE) exciton wavefunction analysis for FHI-aims and HGAQ/LibBSE.
      </p>
      <a class="cta" href="https://github.com/ruiyiQM/ExciView">View Repository on GitHub &rarr;</a>
    </header>
    <figure>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="assets/v1/lif-conditional-hero-dark.png">
        <source media="(prefers-color-scheme: light)" srcset="assets/v1/lif-conditional-hero-light.png">
        <img src="assets/v1/lif-conditional-hero-light.png" alt="Rock-salt LiF conditional electron density and radial probability distribution">
      </picture>
      <figcaption>
        Real ETH Euler FHI-aims G<sub>0</sub>W<sub>0</sub> + HGAQ/LibBSE rock-salt LiF lowest singlet exciton
        (TDA state 0 shown; TDA {dataset["e_tda_ev"]:.3f} eV, Full-BSE {dataset["e_full_ev"]:.3f} eV,
        <em>r</em><sub>rms</sub> = {radial["r_rms"]:.2f} &Aring;,
        Parseval {parseval_html}).
      </figcaption>
    </figure>
  </main>
</body>
</html>
"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")


def generate_site(repo_root: Path, out_dir: Path) -> dict:
    """Generate the complete static showcase site inside ``out_dir``."""
    dataset = load_lif_dataset(repo_root)
    half_extent = float(dataset["cell"][0, 1])  # a = 4.028 Å (2a x 2a periodic (001) window)
    geom = extract_001_plane_geometry(dataset, half_extent=half_extent)
    radial = compute_mic_radial_data(
        dataset["density"],
        dataset["origin"],
        dataset["cell"],
        dataset["fixed_pos"],
        dataset["meta"],
    )

    n_grid = 321
    xs = np.linspace(-half_extent, half_extent, n_grid)
    ys = np.linspace(-half_extent, half_extent, n_grid)
    xx, yy = np.meshgrid(xs, ys)
    nodal_pos = geom["nodal_pos"]
    pts = np.stack(
        [xx + nodal_pos[0], yy + nodal_pos[1], np.full_like(xx, nodal_pos[2])],
        axis=-1,
    )
    rho_slice = periodic_trilinear_slice(
        dataset["density"], dataset["origin"], dataset["cell"], pts
    )
    slice_min = float(rho_slice.min())
    slice_max = float(rho_slice.max())
    assert slice_min >= 0.0, f"Non-negativity violated: slice_min={slice_min}"

    out_dir.mkdir(parents=True, exist_ok=True)
    assets_v1 = out_dir / "assets" / "v1"
    assets_v1.mkdir(parents=True, exist_ok=True)

    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    shutil.copyfile(
        repo_root / "docs" / "assets" / "exciview-emblem.svg",
        assets_v1 / "exciview-emblem.svg",
    )

    for theme_name in ("dark", "light"):
        render_hero(
            theme_name=theme_name,
            dataset=dataset,
            slice_grid=(xs, ys, rho_slice),
            geom=geom,
            radial=radial,
            half_extent=half_extent,
            out_path=assets_v1 / f"lif-conditional-hero-{theme_name}.png",
        )

    write_landing_page(out_dir, dataset, radial)
    return {
        "slice_min": slice_min,
        "slice_max": slice_max,
        "r_rms": radial["r_rms"],
        "r_mean": radial["r_mean"],
        "e_tda_ev": dataset["e_tda_ev"],
        "e_full_ev": dataset["e_full_ev"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for the generated GitHub Pages site.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="ExciView repository root (default: auto-detected from script path).",
    )
    args = parser.parse_args(argv)
    summary = generate_site(args.repo_root.resolve(), args.out_dir.resolve())
    print(
        f"Generated showcase assets in {args.out_dir.resolve()} "
        f"(slice_min={summary['slice_min']:.3e}, slice_max={summary['slice_max']:.5f} A^-3, "
        f"r_rms={summary['r_rms']:.3f} A, <r>={summary['r_mean']:.3f} A, "
        f"TDA={summary['e_tda_ev']:.3f} eV, Full-BSE={summary['e_full_ev']:.3f} eV)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
