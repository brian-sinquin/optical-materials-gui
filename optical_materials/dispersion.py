from __future__ import annotations

import numpy as np

from .models import MaterialModel

C = 299_792_458.0


def fresnel_coefficients(
    n_incident: complex, n_transmitted: complex, angle_deg
) -> dict[str, np.ndarray]:
    """Complex Fresnel amplitudes and power coefficients for a planar interface.

    Angles are measured from the surface normal. ``r_s``, ``r_p``, ``t_s`` and
    ``t_p`` are electric-field amplitude coefficients; R and T are normal
    Poynting-flux ratios. Complex indices and total internal reflection are
    supported for non-magnetic, isotropic media.
    """
    theta_i = np.deg2rad(np.asarray(angle_deg, dtype=float))
    n1, n2 = complex(n_incident), complex(n_transmitted)
    cos_i = np.cos(theta_i).astype(complex)
    sin_t = (n1 / n2) * np.sin(theta_i)
    cos_t = np.sqrt(1 - sin_t**2 + 0j)

    # Select the passive/forward branch: transmitted normal wavevector should
    # carry energy away from the interface and decay, not grow, in medium 2.
    kz2 = n2 * cos_t
    flip = (np.real(kz2) < 0) | ((np.isclose(np.real(kz2), 0)) & (np.imag(kz2) < 0))
    cos_t = np.where(flip, -cos_t, cos_t)

    den_s = n1 * cos_i + n2 * cos_t
    den_p = n2 * cos_i + n1 * cos_t
    r_s = (n1 * cos_i - n2 * cos_t) / den_s
    r_p = (n2 * cos_i - n1 * cos_t) / den_p
    t_s = 2 * n1 * cos_i / den_s
    t_p = 2 * n1 * cos_i / den_p
    rflux = np.real(n1 * cos_i)
    tflux = np.real(n2 * cos_t)
    flux_ratio = np.divide(
        tflux, rflux, out=np.full_like(tflux, np.nan, dtype=float), where=np.abs(rflux) > 1e-15
    )
    R_s, R_p = np.abs(r_s) ** 2, np.abs(r_p) ** 2
    T_s, T_p = flux_ratio * np.abs(t_s) ** 2, flux_ratio * np.abs(t_p) ** 2
    rho = np.divide(r_p, r_s, out=np.full_like(r_p, np.nan + 0j), where=np.abs(r_s) > 1e-15)
    return {
        "theta_i_deg": np.asarray(angle_deg, dtype=float),
        "theta_t_deg": np.arcsin(sin_t) * (180 / np.pi),
        "r_s": r_s,
        "r_p": r_p,
        "t_s": t_s,
        "t_p": t_p,
        "R_s": R_s,
        "R_p": R_p,
        "T_s": T_s,
        "T_p": T_p,
        "R_unpolarized": (R_s + R_p) / 2,
        "T_unpolarized": (T_s + T_p) / 2,
        "phase_r_s_deg": np.rad2deg(np.angle(r_s)),
        "phase_r_p_deg": np.rad2deg(np.angle(r_p)),
        "psi_deg": np.rad2deg(np.arctan(np.abs(rho))),
        "delta_deg": np.rad2deg(np.angle(rho)),
    }


def _formula_derivatives(model: MaterialModel, wavelength_um: float) -> tuple[float, float, float]:
    """Derivatives dn/dλ through d³n/dλ³, λ in metres, via a local high-order fit."""
    # A dimensionless local coordinate avoids the catastrophic scaling of SI derivatives.
    x = np.linspace(-1.0, 1.0, 17)
    relative_half_width = 2e-3
    wl_um = wavelength_um * (1 + relative_half_width * x)
    p = np.polynomial.Polynomial.fit(x, model.n(wl_um), deg=10).convert()
    scale_m = wavelength_um * 1e-6 * relative_half_width
    return (
        float(p.deriv(1)(0) / scale_m),
        float(p.deriv(2)(0) / scale_m**2),
        float(p.deriv(3)(0) / scale_m**3),
    )


def _tabulated_derivatives(
    model: MaterialModel, wavelength_um: float
) -> tuple[float, float, float]:
    if model.n_table is None:
        return np.nan, np.nan, np.nan
    wl, n = model.n_table
    idx = int(np.searchsorted(wl, wavelength_um))
    count = min(11, len(wl))
    start = max(0, min(len(wl) - count, idx - count // 2))
    xs, ys = wl[start : start + count], n[start : start + count]
    degree = min(5, count - 1)
    scale_um = max(float(np.ptp(xs)) / 2, 1e-12)
    x = (xs - wavelength_um) / scale_um
    p = np.polynomial.Polynomial.fit(x, ys, deg=degree).convert()
    scale_m = scale_um * 1e-6
    return (
        float(p.deriv(1)(0) / scale_m),
        float(p.deriv(2)(0) / scale_m**2),
        float(p.deriv(3)(0) / scale_m**3),
    )


def calculate_dispersion(
    model: MaterialModel, wavelengths_nm, thickness_mm: float = 1.0
) -> dict[str, np.ndarray]:
    wl_nm = np.asarray(wavelengths_nm, dtype=float)
    wl_um = wl_nm / 1000.0
    wl_m = wl_nm * 1e-9
    n = model.n(wl_um)
    k = model.k(wl_um)
    derivs = np.asarray(
        [
            (_formula_derivatives if model.is_formula else _tabulated_derivatives)(model, x)
            for x in wl_um
        ]
    )
    d1, d2, d3 = derivs.T
    ng = n - wl_m * d1
    beta2 = wl_m**3 * d2 / (2 * np.pi * C**2)
    beta3 = -(wl_m**4) * (3 * d2 + wl_m * d3) / (4 * np.pi**2 * C**3)
    length_m = thickness_mm * 1e-3
    alpha_m = 4 * np.pi * k / wl_m
    reflectance = ((n - 1) ** 2 + k**2) / ((n + 1) ** 2 + k**2)
    internal = np.exp(-alpha_m * length_m)
    slab_t = (
        (1 - reflectance) ** 2 * internal / np.maximum(1 - reflectance**2 * internal**2, 1e-300)
    )
    return {
        "wavelength_nm": wl_nm,
        "n": n,
        "k": k,
        "dn_dlambda_per_um": d1 * 1e-6,
        "group_index": ng,
        "group_velocity_m_s": C / ng,
        "beta2_fs2_mm": beta2 * 1e27,
        "beta3_fs3_mm": beta3 * 1e42,
        "GDD_fs2": beta2 * length_m * 1e30,
        "TOD_fs3": beta3 * length_m * 1e45,
        "D_ps_nm_km": -(2 * np.pi * C / wl_m**2) * beta2 * 1e6,
        "phase_delay_fs": n * length_m / C * 1e15,
        "group_delay_fs": ng * length_m / C * 1e15,
        "group_delay_vs_vacuum_fs": (ng - 1) * length_m / C * 1e15,
        "optical_path_mm": n * thickness_mm,
        "phase_rad": 2 * np.pi * n * length_m / wl_m,
        "absorption_cm-1": alpha_m / 100,
        "surface_R": reflectance,
        "slab_T_incoherent": slab_t,
    }


def abbe_number(model: MaterialModel) -> float:
    c, d, f = model.n(np.array([0.6562725, 0.5875618, 0.4861327]))
    return float((d - 1) / (f - c))


def zero_crossings(x, y) -> np.ndarray:
    x, y = np.asarray(x), np.asarray(y)
    valid = np.isfinite(y)
    x, y = x[valid], y[valid]
    hits = []
    for i in np.where(np.signbit(y[:-1]) != np.signbit(y[1:]))[0]:
        hits.append(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return np.asarray(hits)


def pulse_broadening(fwhm_fs: float, gdd_fs2) -> np.ndarray:
    gdd = np.asarray(gdd_fs2, dtype=float)
    return fwhm_fs * np.sqrt(1 + (4 * np.log(2) * gdd / fwhm_fs**2) ** 2)
