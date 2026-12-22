from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from refractiveindex import NoExtinctionCoefficient, RefractiveIndexMaterial

from .models import MaterialModel


def _plain_label(value: Any) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", str(value)))


FALLBACKS: dict[str, dict[str, Any]] = {
    "main/SiO2/Malitson": {
        "label": "SiO₂ — Malitson 1965 (fused silica)",
        "path": "main/SiO2/nk/Malitson.yml",
        "payload": {
            "REFERENCES": "I. H. Malitson, JOSA 55, 1205–1208 (1965).",
            "COMMENTS": "Fused silica, 20 °C",
            "CONDITIONS": {"temperature": 293},
            "DATA": [
                {
                    "type": "formula 1",
                    "wavelength_range": "0.21 6.7",
                    "coefficients": "0 0.6961663 0.0684043 0.4079426 0.1162414 0.8974794 9.896161",
                }
            ],
        },
    },
    "specs/schott/N-BK7": {
        "label": "SCHOTT N-BK7 — catalog 2017",
        "path": "specs/schott/optical/N-BK7.yml",
        "payload": {
            "REFERENCES": "SCHOTT optical glass catalog (2017).",
            "CONDITIONS": {"temperature": 293},
            "PROPERTIES": {"nd": 1.5168, "Vd": 64.17, "density": [{"value": 2510}]},
            "DATA": [
                {
                    "type": "formula 2",
                    "wavelength_range": "0.3 2.5",
                    "coefficients": "0 1.03961212 0.00600069867 0.231792344 0.0200179144 1.01046945 103.560653",
                }
            ],
        },
    },
    "main/CaF2/Malitson": {
        "label": "CaF₂ — Malitson 1963",
        "path": "main/CaF2/nk/Malitson.yml",
        "payload": {
            "REFERENCES": "I. H. Malitson, Applied Optics 2, 1103–1107 (1963).",
            "DATA": [
                {
                    "type": "formula 1",
                    "wavelength_range": "0.23 9.7",
                    "coefficients": "0 0.5675888 0.050263605 0.4710914 0.1003909 3.8484723 34.649040",
                }
            ],
        },
    },
}


@dataclass(frozen=True)
class CatalogEntry:
    key: str
    shelf: str
    book: str
    page: str
    label: str
    path: str


class RiiDatabase:
    """Catalog and metadata adapter around the ``refractiveindex`` package."""

    def __init__(self, cache_dir: str | Path | None = None):
        if cache_dir is not None:
            self.db_path = Path(cache_dir).resolve()
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            import refractiveindex as _rii

            bundled = Path(_rii.__file__).parent / "database"
            if (bundled / "catalog-nk.yml").exists():
                self.db_path = bundled
            else:
                self.db_path = Path(".cache/refractiveindex.info-database").resolve()
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_warning = ""

    def _ensure_package_database(self, refresh: bool = False) -> None:
        """Let the package download/update its database into the app-local cache."""
        RefractiveIndexMaterial(
            shelf="main",
            book="SiO2",
            page="Malitson",
            db_path=self.db_path,
            auto_download=True,
            update_database=refresh,
        )

    def catalog(self, refresh: bool = False) -> list[CatalogEntry]:
        try:
            self._ensure_package_database(refresh=refresh)
            catalog_file = self.db_path / "catalog-nk.yml"
            raw = yaml.safe_load(catalog_file.read_text(encoding="utf-8"))
            entries: list[CatalogEntry] = []
            for shelf_block in raw:
                if "SHELF" not in shelf_block:
                    continue
                shelf = str(shelf_block["SHELF"])
                shelf_name = _plain_label(shelf_block.get("name", shelf))
                for book_block in shelf_block.get("content", []):
                    if "BOOK" not in book_block:
                        continue
                    book = str(book_block["BOOK"])
                    book_name = _plain_label(book_block.get("name", book))
                    for page_block in book_block.get("content", []):
                        if "PAGE" not in page_block or "data" not in page_block:
                            continue
                        page = str(page_block["PAGE"])
                        page_name = _plain_label(page_block.get("name", page))
                        key = f"{shelf}/{book}/{page}"
                        label = f"{book_name} · {page_name} [{shelf_name}]"
                        entries.append(
                            CatalogEntry(key, shelf, book, page, label, str(page_block["data"]))
                        )
            self.last_warning = ""
            return entries
        except Exception as exc:
            self.last_warning = (
                "The refractiveindex package could not initialize its database; "
                f"using bundled starter materials ({exc})."
            )
            return [
                CatalogEntry(
                    k, k.split("/")[0], k.split("/")[1], k.split("/")[2], v["label"], v["path"]
                )
                for k, v in FALLBACKS.items()
            ]

    def material(self, entry: CatalogEntry, refresh: bool = False) -> MaterialModel:
        try:
            package_material = RefractiveIndexMaterial(
                shelf=entry.shelf,
                book=entry.book,
                page=entry.page,
                db_path=self.db_path,
                auto_download=True,
                update_database=refresh,
            )
            source = self.db_path / "data" / entry.path
            payload = yaml.safe_load(source.read_text(encoding="utf-8"))
            model = MaterialModel.from_yaml(entry.key, entry.label, entry.path, payload)
            model.n_backend = lambda wl: package_material.get_refractive_index(wl, unit="um")

            def package_k(wl):
                try:
                    return package_material.get_extinction_coefficient(wl, unit="um")
                except NoExtinctionCoefficient:
                    import numpy as np

                    return np.zeros_like(np.asarray(wl, dtype=float))

            model.k_backend = package_k
            model.backend_name = "refractiveindex Python package"
            return model
        except Exception as exc:
            fallback = FALLBACKS.get(entry.key)
            if fallback is None:
                raise RuntimeError(f"refractiveindex could not load {entry.key}: {exc}") from exc
            payload = fallback["payload"]
            model = MaterialModel.from_yaml(entry.key, entry.label, entry.path, payload)
            model.backend_name = "bundled offline fallback"
            return model

    @staticmethod
    def provenance(entry: CatalogEntry) -> str:
        return f"https://github.com/polyanskiy/refractiveindex.info-database/blob/main/database/data/{entry.path}"
