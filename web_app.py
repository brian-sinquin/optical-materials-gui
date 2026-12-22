"""Fast, stateless ASGI web server for Optical Materials Lab.

Replaces Streamlit's stateful WebSocket rerun loop with a lightweight
Starlette JSON API backed by the vectorized ``optical_materials`` core and a
zero-build static SPA frontend.
"""

from __future__ import annotations

import functools
import html
import re
from pathlib import Path
from typing import Any

import numpy as np
from starlette.applications import Starlette
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from optical_materials.database import CatalogEntry, RiiDatabase
from optical_materials.dispersion import (
    abbe_number,
    brewster_angle_deg,
    calculate_dispersion,
    critical_angle_deg,
    fresnel_coefficients,
    pulse_broadening,
    zero_crossings,
)

STATIC_DIR = Path(__file__).parent / "static"

_db = RiiDatabase()
_catalog: list[CatalogEntry] = _db.catalog()
_catalog_by_key: dict[str, CatalogEntry] = {entry.key: entry for entry in _catalog}


def _float_param(params, name: str, default: float, min_val: float | None = None, max_val: float | None = None) -> float:
    val = float(params.get(name, str(default)))
    if min_val is not None:
        val = max(min_val, val)
    if max_val is not None:
        val = min(max_val, val)
    return val


def _int_param(params, name: str, default: int, min_val: int | None = None, max_val: int | None = None) -> int:
    val = int(params.get(name, str(default)))
    if min_val is not None:
        val = max(min_val, val)
    if max_val is not None:
        val = min(max_val, val)
    return val


def _clean_markup(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text).strip()


def _to_json_list(arr: np.ndarray) -> list[float | None]:
    out: list[float | None] = []
    for v in np.asarray(arr, dtype=float).ravel():
        out.append(float(v) if np.isfinite(v) else None)
    return out


@functools.lru_cache(maxsize=256)
def _get_material(key: str):
    entry = _catalog_by_key.get(key)
    if entry is None:
        raise KeyError(f"Unknown material key: {key}")
    return _db.material(entry)


async def index(_request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "materials": len(_catalog)})


async def api_catalog(request: Request) -> JSONResponse:
    q = request.query_params.get("q", "").strip().lower()
    limit = min(int(request.query_params.get("limit", "200")), 5000)
    if q:
        matches = [
            e for e in _catalog if q in e.label.lower() or q in e.key.lower()
        ]
    else:
        matches = _catalog
    items = [
        {"key": e.key, "label": _clean_markup(e.label), "shelf": e.shelf, "book": e.book, "page": e.page}
        for e in matches[:limit]
    ]
    return JSONResponse({"total": len(matches), "items": items})


async def api_dispersion(request: Request) -> JSONResponse:
    key = request.query_params.get("key", "main/SiO2/Malitson")
    p = request.query_params
    try:
        thickness_mm = _float_param(p, "thickness_mm", 1.0, min_val=1e-6)
        center_nm = _float_param(p, "center_nm", 800.0, min_val=1.0)
        wl_min = _float_param(p, "wl_min", 400.0)
        wl_max = _float_param(p, "wl_max", 1600.0)
        samples = _int_param(p, "samples", 401, min_val=11, max_val=2001)
        fwhm_fs = _float_param(p, "fwhm_fs", 50.0, min_val=1.0)
    except ValueError as exc:
        return JSONResponse({"error": f"Invalid numeric parameter: {exc}"}, status_code=400)

    try:
        material = _get_material(key)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)

    valid_lo, valid_hi = (float(x) * 1000.0 for x in material.wavelength_range_um)
    plot_lo, plot_hi = max(wl_min, valid_lo), min(wl_max, valid_hi)
    if plot_lo >= plot_hi:
        return JSONResponse(
            {"error": f"Sweep does not overlap validity range ({valid_lo:g}-{valid_hi:g} nm)."},
            status_code=400,
        )

    wavelengths = np.linspace(plot_lo, plot_hi, samples)
    probe = calculate_dispersion(material, [center_nm], thickness_mm)
    series = calculate_dispersion(material, wavelengths, thickness_mm)
    zdws = zero_crossings(wavelengths, series["beta2_fs2_mm"])
    out_fwhm = pulse_broadening(fwhm_fs, probe["GDD_fs2"][0])

    try:
        vd = abbe_number(material)
        vd_val = float(vd) if np.isfinite(vd) else None
    except Exception:
        vd_val = None

    entry = _catalog_by_key[key]
    return JSONResponse(
        {
            "material": {
                "key": key,
                "label": _clean_markup(entry.label),
                "model_name": material.model_name,
                "backend_name": material.backend_name,
                "is_formula": material.is_formula,
                "valid_min_nm": valid_lo,
                "valid_max_nm": valid_hi,
                "comments": _clean_markup(material.comments),
                "provenance_url": _db.provenance(entry),
                "abbe_number": vd_val,
                "latex": material.latex,
            },
            "probe": {k: (float(v[0]) if np.isfinite(v[0]) else None) for k, v in probe.items()},
            "pulse": {
                "input_fwhm_fs": fwhm_fs,
                "output_fwhm_fs": float(out_fwhm) if np.isfinite(out_fwhm) else None,
            },
            "zero_dispersion_nm": _to_json_list(zdws),
            "series": {
                "wavelength_nm": _to_json_list(series["wavelength_nm"]),
                "n": _to_json_list(series["n"]),
                "k": _to_json_list(series["k"]),
                "group_index": _to_json_list(series["group_index"]),
                "beta2_fs2_mm": _to_json_list(series["beta2_fs2_mm"]),
                "beta3_fs3_mm": _to_json_list(series["beta3_fs3_mm"]),
                "GDD_fs2": _to_json_list(series["GDD_fs2"]),
                "TOD_fs3": _to_json_list(series["TOD_fs3"]),
                "D_ps_nm_km": _to_json_list(series["D_ps_nm_km"]),
                "absorption_cm-1": _to_json_list(series["absorption_cm-1"]),
                "surface_R": _to_json_list(series["surface_R"]),
                "slab_T_incoherent": _to_json_list(series["slab_T_incoherent"]),
            },
        }
    )


async def api_fresnel(request: Request) -> JSONResponse:
    key = request.query_params.get("key", "main/SiO2/Malitson")
    p = request.query_params
    try:
        center_nm = _float_param(p, "center_nm", 800.0, min_val=1.0)
        n_inc = _float_param(p, "n_incident", 1.0)
        samples = _int_param(p, "samples", 181, min_val=19, max_val=361)
    except ValueError as exc:
        return JSONResponse({"error": f"Invalid numeric parameter: {exc}"}, status_code=400)

    try:
        material = _get_material(key)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)

    wl_um = center_nm / 1000.0
    n2 = complex(float(material.n(np.array([wl_um]))[0]), float(material.k(np.array([wl_um]))[0]))
    angles = np.linspace(0.0, 90.0, samples)
    res = fresnel_coefficients(n_inc, n2, angles)
    brewster = brewster_angle_deg(n_inc, n2)
    critical = critical_angle_deg(n_inc, n2)
    return JSONResponse(
        {
            "n_incident": n_inc,
            "n_transmitted_real": float(n2.real),
            "n_transmitted_imag": float(n2.imag),
            "brewster_deg": brewster,
            "critical_deg": critical,
            "angle_deg": _to_json_list(res["theta_i_deg"]),
            "R_s": _to_json_list(res["R_s"]),
            "R_p": _to_json_list(res["R_p"]),
            "T_s": _to_json_list(res["T_s"]),
            "T_p": _to_json_list(res["T_p"]),
            "R_unpolarized": _to_json_list(res["R_unpolarized"]),
            "T_unpolarized": _to_json_list(res["T_unpolarized"]),
        }
    )


routes = [
    Route("/", index),
    Route("/health", health),
    Route("/api/catalog", api_catalog),
    Route("/api/dispersion", api_dispersion),
    Route("/api/fresnel", api_fresnel),
    Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(routes=routes)
app.add_middleware(GZipMiddleware, minimum_size=500)
