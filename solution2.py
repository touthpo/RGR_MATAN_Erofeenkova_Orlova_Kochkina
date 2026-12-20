import numpy as np

# ============================================================
# Раздел 2. Тройные интегралы и замена координат (вариант 7)
# Параметры из приложения А: a=3, b=2, c=1, alpha=pi/3, R=2, H=3
# ============================================================

A_INT = 3.0
B_INT = 2.0
C_INT = 1.0
ALPHA_INT = np.pi / 3.0
R_INT = 2.0
H_INT = 3.0


def f_rot(u, v, w):
    return u**2 + v**2 + w**2


def volume_rot(u, v, w):
    return np.ones_like(u)


def mid_rect_box(g, a, b, c, n):
    h1, h2, h3 = a / n, b / n, c / n
    u = (np.arange(n) + 0.5) * h1
    v = (np.arange(n) + 0.5) * h2
    w = (np.arange(n) + 0.5) * h3
    U, V, W = np.meshgrid(u, v, w, indexing="ij")
    return h1 * h2 * h3 * np.sum(g(U, V, W))


def mid_rect_cyl(n, R, H):
    hr, hth, hz = R / n, np.pi / n, H / n
    r = (np.arange(n) + 0.5) * hr
    th = (np.arange(n) + 0.5) * hth
    z = (np.arange(n) + 0.5) * hz
    Rg, TH, Z = np.meshgrid(r, th, z, indexing="ij")
    return hr * hth * hz * np.sum((1.0 + Rg**2 + Z) * Rg)


def mid_rect_cyl_volume(n, R, H):
    hr, hth, hz = R / n, np.pi / n, H / n
    r = (np.arange(n) + 0.5) * hr
    th = (np.arange(n) + 0.5) * hth
    z = (np.arange(n) + 0.5) * hz
    Rg, TH, Z = np.meshgrid(r, th, z, indexing="ij")
    return hr * hth * hz * np.sum(Rg)


def mid_rect_sph(n, R):
    hr, hth, hph = R / n, 2.0 * np.pi / n, (np.pi / 2.0) / n
    r = (np.arange(n) + 0.5) * hr
    th = (np.arange(n) + 0.5) * hth
    ph = (np.arange(n) + 0.5) * hph
    Rg, TH, PH = np.meshgrid(r, th, ph, indexing="ij")
    return hr * hth * hph * np.sum(Rg**4 * np.cos(PH)**2 * np.sin(PH))


def mid_rect_sph_volume(n, R):
    hr, hth, hph = R / n, 2.0 * np.pi / n, (np.pi / 2.0) / n
    r = (np.arange(n) + 0.5) * hr
    th = (np.arange(n) + 0.5) * hth
    ph = (np.arange(n) + 0.5) * hph
    Rg, TH, PH = np.meshgrid(r, th, ph, indexing="ij")
    return hr * hth * hph * np.sum(Rg**2 * np.sin(PH))
