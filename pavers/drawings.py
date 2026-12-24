"""Plan drawings, joint sections and 3D views of the pavers (matplotlib)."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .geometry import Paver

INK = "#1f2933"
FILL = "#d9d2c5"
FILL2 = "#b9c4c9"
ACCENT = "#b4532a"
MM = 1000.0


def _closed(p):
    return np.vstack([p, p[:1]])


def draw_plan(ax, paver: Paver):
    t = paver.thickness
    top = paver.section(t, "-") * MM
    mid = paver.section(t / 2, "-") * MM
    bot = paver.section(0.0, "+") * MM
    ax.add_patch(Polygon(top, closed=True, fc=FILL, ec=INK, lw=1.4, zorder=2))
    if not np.allclose(mid, top):
        ax.plot(*_closed(mid).T, ls="--", color=ACCENT, lw=1.1, zorder=3, label="mid-height")
    if not np.allclose(bot, top):
        ax.plot(*_closed(bot).T, ls=":", color=INK, lw=1.1, zorder=3, label="underside")
    allp = np.vstack([top, mid, bot])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    pad = 0.12 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("mm")
    ax.set_title("Plan (top face solid)", fontsize=9)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    ax.tick_params(labelsize=7)


def draw_assembly(ax, paver: Paver, nx=3, ny=3):
    t = paver.thickness
    if len(paver.motif) > 1:
        nx, ny = 2, 2
    pts = []
    for k, (rot, off) in enumerate(paver.placements(nx, ny)):
        top = paver.placed_section(t, "-", rot, off) * MM
        mid = paver.placed_section(t / 2, "-", rot, off) * MM
        fc = FILL if (rot == 0) else FILL2
        ax.add_patch(Polygon(top, closed=True, fc=fc, ec=INK, lw=0.9, zorder=2))
        if not np.allclose(mid, top):
            ax.plot(*_closed(mid).T, ls="--", color=ACCENT, lw=0.7, zorder=3)
        pts.append(top)
        pts.append(mid)
    pts = np.vstack(pts)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = 0.04 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("mm")
    ax.set_title("Assembled patch (dashed: mid-height outline)", fontsize=9)
    ax.tick_params(labelsize=7)


def draw_joint(ax, paver: Paver):
    """Vertical cut through one joint between two neighbouring pavers."""
    t = paver.thickness
    if paver.family == "topological":
        i, j = 1, 0
    elif paver.mates:
        i, j = paver.mates[0]
    else:
        i, j = 0, 0
    zs = []
    for z, side in paver.levels():
        zs.append((z, side))
    left = np.array([[paver.profiles[i].at(z, s), z] for z, s in zs]) * MM
    right = np.array([[-paver.profiles[j].at(z, s), z] for z, s in zs]) * MM
    span = max(30.0, 3.0 * np.abs(np.vstack([left, right])[:, 0]).max())
    a = np.vstack([[-span, 0], left, [-span, t * MM]])
    b = np.vstack([[span, 0], right, [span, t * MM]])
    ax.add_patch(Polygon(a, closed=True, fc=FILL, ec=INK, lw=1.2))
    ax.add_patch(Polygon(b, closed=True, fc=FILL2, ec=INK, lw=1.2))
    ax.axhline(0, color=INK, lw=0.6)
    ax.fill_between([-span, span], -0.25 * t * MM, 0, color="#8c8577", alpha=0.35, lw=0)
    ax.text(0, -0.13 * t * MM, "compacted regolith", ha="center", va="center", fontsize=7)
    ax.set_xlim(-span, span)
    ax.set_ylim(-0.25 * t * MM, 1.15 * t * MM)
    ax.set_aspect("equal")
    ax.set_xlabel("mm")
    ax.set_title("Section through a joint", fontsize=9)
    ax.tick_params(labelsize=7)


def draw_3d(ax, paver: Paver):
    v, tri = paver.mesh()
    v = v * MM
    polys = v[tri]
    n = np.cross(polys[:, 1] - polys[:, 0], polys[:, 2] - polys[:, 0])
    ln = np.linalg.norm(n, axis=1)
    keep = ln > 1e-9
    polys, n = polys[keep], n[keep] / ln[keep, None]
    light = np.array([0.4, -0.5, 0.75])
    light = light / np.linalg.norm(light)
    shade = 0.55 + 0.45 * np.clip(n @ light, 0, 1)
    base = np.array([0.85, 0.82, 0.77])
    cols = np.clip(shade[:, None] * base[None, :], 0, 1)
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors="none"))
    lo, hi = v.min(axis=0), v.max(axis=0)
    c = 0.5 * (lo + hi)
    r = 0.5 * (hi - lo).max()
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=28, azim=-55)
    ax.set_axis_off()
    ax.set_title("3D view", fontsize=9)


def paver_sheet(paver: Paver, path: str, subtitle: str = ""):
    fig = plt.figure(figsize=(11.5, 3.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1.25, 0.9, 1])
    draw_plan(fig.add_subplot(gs[0]), paver)
    draw_assembly(fig.add_subplot(gs[1]), paver)
    draw_joint(fig.add_subplot(gs[2]), paver)
    draw_3d(fig.add_subplot(gs[3], projection="3d"), paver)
    title = paver.label
    if subtitle:
        title += "  |  " + subtitle
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", color=INK)
    fig.text(0.99, 0.01, "Model geometry only. Not built or tested.", ha="right", fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def family_overview(pavers: list[Paver], path: str):
    fig, axes = plt.subplots(2, len(pavers), figsize=(2.9 * len(pavers), 5.4),
                             gridspec_kw=dict(height_ratios=[1.6, 1]))
    for k, p in enumerate(pavers):
        draw_assembly(axes[0, k], p)
        axes[0, k].set_title(p.label, fontsize=9)
        draw_joint(axes[1, k], p)
        axes[1, k].set_title("joint section", fontsize=8)
    fig.text(0.99, 0.005, "Model geometry only. Not built or tested.", ha="right", fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
