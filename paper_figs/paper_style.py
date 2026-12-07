"""Shared figure style for the numerical section.

Every figure in Section 3 is produced through this module so that the panels,
fonts and colour maps are identical from case to case.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np

rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

CMAP_U = "viridis"
CMAP_E = "inferno"


def panel(ax, tag, pad=0.02):
    """Put an (a), (b), ... tag in the upper-left corner of a panel."""
    ax.text(0.02, 0.98 - pad, f"({tag})", transform=ax.transAxes,
            ha="left", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))


def field(ax, X, Y, Z, cmap=CMAP_U, vmin=None, vmax=None, cbar=True,
          fig=None, label=None):
    im = ax.pcolormesh(X, Y, Z, cmap=cmap, shading="auto", vmin=vmin, vmax=vmax,
                       rasterized=True)
    ax.set_aspect("equal")
    if cbar and fig is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=6.5, length=2, width=0.5)
        if label:
            cb.set_label(label, fontsize=7)
    return im


def errfield(ax, X, Y, err, floor=1e-16, cbar=True, fig=None):
    Z = np.log10(np.asarray(err) + floor)
    return field(ax, X, Y, Z, cmap=CMAP_E, cbar=cbar, fig=fig,
                 label=r"$\log_{10}|u_\theta-u^*|$")


def save(fig, path, bbox="tight"):
    if bbox is None:
        with plt.rc_context({"savefig.bbox": None}):
            fig.savefig(path)
    else:
        fig.savefig(path, bbox_inches=bbox)
    plt.close(fig)
    print("wrote", path)


def density_scatter(ax, x, y, bins=110, cmap="magma", s=0.6, fig=None, label=None,
                    vmin=None, vmax=None):
    """Scatter coloured by the local number of points per bin (log scale)."""
    from matplotlib.colors import LogNorm
    x = np.asarray(x, float); y = np.asarray(y, float)
    cnt, xe, ye = np.histogram2d(x, y, bins=bins)
    ix = np.clip(np.searchsorted(xe, x) - 1, 0, cnt.shape[0] - 1)
    iy = np.clip(np.searchsorted(ye, y) - 1, 0, cnt.shape[1] - 1)
    c = cnt[ix, iy]
    c = np.maximum(c, 1.0)
    sc = ax.scatter(x, y, c=c, s=s, cmap=cmap, linewidths=0,
                    norm=LogNorm(vmin=vmin or 1.0, vmax=vmax or c.max()))
    if fig is not None:
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=6, length=2, width=0.5)
        if label:
            cb.set_label(label, fontsize=7)
    return sc
