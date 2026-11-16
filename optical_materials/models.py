from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

FORMULA_NAMES = {
    1: "Sellmeier",
    2: "Sellmeier-2",
    3: "Polynomial",
    4: "RefractiveIndex.INFO",
    5: "Cauchy",
    6: "Gas",
    7: "Herzberger",
    8: "Retro",
    9: "Exotic",
}


def evaluate_formula(formula_id: int, coefficients: list[float], wavelength_um: Any) -> np.ndarray:
    """Evaluate one of the nine formula conventions used by RefractiveIndex.INFO."""
    wl = np.asarray(wavelength_um, dtype=float)
    c = list(coefficients)
    cp = c + [0.0] * 20
    with np.errstate(divide="ignore", invalid="ignore"):
        if formula_id == 1:
            n2 = 1.0 + cp[0]
            for i in range(1, len(c), 2):
                n2 = n2 + c[i] * wl**2 / (wl**2 - c[i + 1] ** 2)
            return np.sqrt(n2)
        if formula_id == 2:
            n2 = 1.0 + cp[0]
            for i in range(1, len(c), 2):
                n2 = n2 + c[i] * wl**2 / (wl**2 - c[i + 1])
            return np.sqrt(n2)
        if formula_id == 3:
            n2 = cp[0]
            for i in range(1, len(c), 2):
                n2 = n2 + c[i] * wl ** c[i + 1]
            return np.sqrt(n2)
        if formula_id == 4:
            n2 = cp[0]
            for i in range(1, min(8, len(c)), 4):
                n2 = n2 + c[i] * wl ** c[i + 1] / (wl**2 - c[i + 2] ** c[i + 3])
            for i in range(9, len(c), 2):
                n2 = n2 + c[i] * wl ** c[i + 1]
            return np.sqrt(n2)
        if formula_id == 5:
            n = np.zeros_like(wl) + cp[0]
            for i in range(1, len(c), 2):
                n = n + c[i] * wl ** c[i + 1]
            return n
        if formula_id == 6:
            n = np.zeros_like(wl) + 1.0 + cp[0]
            for i in range(1, len(c), 2):
                n = n + c[i] / (c[i + 1] - wl**-2)
            return n
        if formula_id == 7:
            n = cp[0] + cp[1] / (wl**2 - 0.028) + cp[2] / (wl**2 - 0.028) ** 2
            for i in range(3, len(c)):
                n = n + c[i] * wl ** (2 * (i - 2))
            return n
        if formula_id == 8:
            g = cp[0] + cp[1] * wl**2 / (wl**2 - cp[2]) + cp[3] * wl**2
            return np.sqrt((2 * g + 1) / (1 - g))
        if formula_id == 9:
            return np.sqrt(
                cp[0] + cp[1] / (wl**2 - cp[2]) + cp[3] * (wl - cp[4]) / ((wl - cp[4]) ** 2 + cp[5])
            )
    raise ValueError(f"Unsupported dispersion formula {formula_id}")


def _parse_table(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    rows = [[float(v) for v in line.split()] for line in text.strip().splitlines() if line.strip()]
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0], arr[:, 1], arr[:, 2] if arr.shape[1] > 2 else None


@dataclass
class MaterialModel:
    key: str
    label: str
    source_path: str
    wavelength_range_um: tuple[float, float]
    formula_id: int | None = None
    coefficients: list[float] | None = None
    n_table: tuple[np.ndarray, np.ndarray] | None = None
    k_table: tuple[np.ndarray, np.ndarray] | None = None
    references: str = ""
    comments: str = ""
    conditions: dict[str, Any] = field(default_factory=dict)
    properties: dict[str, Any] = field(default_factory=dict)
    n_backend: Callable[[Any], Any] | None = field(default=None, repr=False)
    k_backend: Callable[[Any], Any] | None = field(default=None, repr=False)
    backend_name: str = "built-in evaluator"

    @property
    def model_name(self) -> str:
        return FORMULA_NAMES.get(self.formula_id, "Tabulated data")

    @property
    def is_formula(self) -> bool:
        return self.formula_id is not None

    def n(self, wavelength_um: Any) -> np.ndarray:
        wl = np.asarray(wavelength_um, dtype=float)
        if self.n_backend is not None:
            return np.asarray(self.n_backend(wl), dtype=float)
        if self.formula_id is not None and self.coefficients is not None:
            return evaluate_formula(self.formula_id, self.coefficients, wl)
        if self.n_table is None:
            return np.full_like(wl, np.nan)
        return np.interp(wl, self.n_table[0], self.n_table[1], left=np.nan, right=np.nan)

    def k(self, wavelength_um: Any) -> np.ndarray:
        wl = np.asarray(wavelength_um, dtype=float)
        if self.k_backend is not None:
            return np.asarray(self.k_backend(wl), dtype=float)
        if self.k_table is None:
            return np.zeros_like(wl)
        return np.interp(wl, self.k_table[0], self.k_table[1], left=np.nan, right=np.nan)

    @classmethod
    def from_yaml(
        cls, key: str, label: str, source_path: str, payload: dict[str, Any]
    ) -> MaterialModel:
        formula_id = None
        coefficients = None
        n_table = None
        k_table = None
        ranges: list[tuple[float, float]] = []
        for block in payload.get("DATA", []):
            dtype = str(block.get("type", "")).split()
            if not dtype:
                continue
            if dtype[0] == "formula":
                formula_id = int(dtype[1])
                coefficients = [float(x) for x in str(block["coefficients"]).split()]
                raw_range = block.get("wavelength_range", block.get("range"))
                lo, hi = (float(x) for x in str(raw_range).split())
                ranges.append((lo, hi))
            elif dtype[0] == "tabulated":
                wl, first, second = _parse_table(str(block["data"]))
                ranges.append((float(wl.min()), float(wl.max())))
                subtype = dtype[1]
                if subtype == "n":
                    n_table = (wl, first)
                elif subtype == "k":
                    k_table = (wl, first)
                elif subtype == "nk":
                    n_table = (wl, first)
                    k_table = (wl, second if second is not None else np.zeros_like(first))
        if not ranges:
            raise ValueError("This dataset contains no supported n/k data")
        n_ranges = []
        if formula_id is not None:
            n_ranges.extend(ranges[:1])
        elif n_table is not None:
            n_ranges.append((float(n_table[0].min()), float(n_table[0].max())))
        if not n_ranges:
            raise ValueError("This dataset has extinction data but no refractive index")
        return cls(
            key=key,
            label=label,
            source_path=source_path,
            wavelength_range_um=n_ranges[0],
            formula_id=formula_id,
            coefficients=coefficients,
            n_table=n_table,
            k_table=k_table,
            references=str(payload.get("REFERENCES", "")),
            comments=str(payload.get("COMMENTS", "")),
            conditions=payload.get("CONDITIONS", {}) or {},
            properties=payload.get("PROPERTIES", {}) or {},
        )
