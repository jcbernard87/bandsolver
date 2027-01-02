"""The mesh of a separator and a cathode: uniform control volumes in each, with a node on every boundary.

Nodes (0-based): 0 = the face of the negative electrode, 1..s-1 = separator, s = separator/cathode interface,
s+1..nj-2 = cathode, nj-1 = current collector, with s = sep_node - 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Mesh:
    nj: int
    s: int              # 0-based interface node
    dx: np.ndarray      # control-volume widths (0 at the boundary nodes)
    x: np.ndarray       # node positions [cm]
    aW: np.ndarray      # west-face interpolation weight
    aE: np.ndarray
    bW: np.ndarray      # west-face gradient factor
    bE: np.ndarray


def make_mesh(p) -> Mesh:
    """The mesh for parameters p with nj, sep_node and the thicknesses L_sep and L_cath [cm]."""
    nj, s = p.nj, p.sep_node - 1
    h_sep = p.L_sep / float(p.sep_node - 2)
    h_cat = p.L_cath / float(nj - p.sep_node - 1)
    dx = np.zeros(nj)
    dx[1:s] = h_sep
    dx[s + 1:nj - 1] = h_cat
    x = np.zeros(nj)
    j = np.arange(nj)
    x[1:s] = h_sep * (j[1:s]) - h_sep / 2.0
    x[s] = p.L_sep
    x[s + 1:nj - 1] = p.L_sep + h_cat * (j[s + 1:nj - 1] - s) - h_cat / 2.0
    x[nj - 1] = p.L_cath + p.L_sep
    aW = np.zeros(nj); bW = np.zeros(nj); aE = np.zeros(nj); bE = np.zeros(nj)
    with np.errstate(invalid="ignore", divide="ignore"):
        aW[1:] = dx[:-1] / (dx[:-1] + dx[1:])
        bW[1:] = 2.0 / (dx[:-1] + dx[1:])
        aE[:-1] = dx[:-1] / (dx[1:] + dx[:-1])
        bE[:-1] = 2.0 / (dx[:-1] + dx[1:])
    return Mesh(nj, s, dx, x, aW, aE, bW, bE)
