"""Colour-distance helpers for the palette tests (NT-023): CIEDE2000 and colour-vision-deficiency simulation.

No plotly, no TensorFlow. ``delta_e00(a, b, cvd=None)`` is the CIEDE2000 distance between two hex colours as
seen with normal vision, or after simulating a full dichromacy (``"deutan"``, ``"protan"``, ``"tritan"``) by
Machado, Oliveira and Fernandes (2009), severity 1.0, applied in linear sRGB.
"""
from __future__ import annotations

import math

import numpy as np

#: Machado et al. (2009), severity 1.0, linear-RGB matrices.
CVD = {
    "deutan": np.array([[0.367322, 0.860646, -0.227968],
                        [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]]),
    "protan": np.array([[0.152286, 1.052583, -0.204868],
                        [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779],
                        [-0.078411, 0.930809, 0.147602],
                        [0.004733, 0.691367, 0.303900]]),
}
_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def _linear(hex_: str) -> np.ndarray:
    h = hex_.lstrip("#")
    c = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float) / 255
    return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)


def lab(hex_: str, cvd: str | None = None) -> np.ndarray:
    """CIELAB (D65) of a hex colour, optionally as a dichromat sees it."""
    rgb = _linear(hex_)
    if cvd is not None:
        rgb = np.clip(CVD[cvd] @ rgb, 0.0, 1.0)
    xyz = _M @ rgb / _WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _de00(lab1, lab2) -> float:
    """CIEDE2000 (Sharma, Wu and Dalal 2005), kL = kC = kH = 1."""
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
    cbar7 = ((c1 + c2) / 2) ** 7
    g = 0.5 * (1 - math.sqrt(cbar7 / (cbar7 + 25 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360 if c1p else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360 if c2p else 0.0
    dL, dC = L2 - L1, c2p - c1p
    if c1p * c2p == 0:
        dh = 0.0
    else:
        dh = h2p - h1p
        if dh > 180:
            dh -= 360
        elif dh < -180:
            dh += 360
    dH = 2 * math.sqrt(c1p * c2p) * math.sin(math.radians(dh / 2))
    Lbar, Cbar = (L1 + L2) / 2, (c1p + c2p) / 2
    if c1p * c2p == 0:
        hbar = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbar = (h1p + h2p) / 2
    else:
        hbar = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    t = (1 - 0.17 * math.cos(math.radians(hbar - 30)) + 0.24 * math.cos(math.radians(2 * hbar))
         + 0.32 * math.cos(math.radians(3 * hbar + 6)) - 0.20 * math.cos(math.radians(4 * hbar - 63)))
    d_theta = 30 * math.exp(-(((hbar - 275) / 25) ** 2))
    rc = 2 * math.sqrt(Cbar ** 7 / (Cbar ** 7 + 25 ** 7))
    sl = 1 + 0.015 * (Lbar - 50) ** 2 / math.sqrt(20 + (Lbar - 50) ** 2)
    sc = 1 + 0.045 * Cbar
    sh = 1 + 0.015 * Cbar * t
    rt = -math.sin(math.radians(2 * d_theta)) * rc
    return math.sqrt((dL / sl) ** 2 + (dC / sc) ** 2 + (dH / sh) ** 2 + rt * (dC / sc) * (dH / sh))


def delta_e00(a: str, b: str, cvd: str | None = None) -> float:
    """CIEDE2000 distance between hex colours ``a`` and ``b`` (after a dichromacy simulation when ``cvd``)."""
    return _de00(lab(a, cvd), lab(b, cvd))


def min_distance(colours, others=(), cvd: str | None = None):
    """The smallest CIEDE2000 distance among ``colours`` and from each of them to ``others``:
    (distance, colour, other)."""
    best = (math.inf, None, None)
    cs = list(colours)
    for i, c in enumerate(cs):
        for o in list(cs[i + 1:]) + list(others):
            d = delta_e00(c, o, cvd)
            if d < best[0]:
                best = (d, c, o)
    return best
