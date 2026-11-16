import unittest

import numpy as np

from optical_materials.database import FALLBACKS, CatalogEntry, RiiDatabase
from optical_materials.dispersion import (
    abbe_number,
    calculate_dispersion,
    fresnel_coefficients,
    pulse_broadening,
    zero_crossings,
)
from optical_materials.models import MaterialModel, evaluate_formula


def fallback(key):
    data = FALLBACKS[key]
    return MaterialModel.from_yaml(key, data["label"], data["path"], data["payload"])


class PhysicsTests(unittest.TestCase):
    def test_fused_silica_index_at_d_line(self):
        model = fallback("main/SiO2/Malitson")
        self.assertAlmostEqual(float(model.n(0.5876)), 1.45846, places=5)

    def test_fused_silica_gvd_matches_reference_site(self):
        model = fallback("main/SiO2/Malitson")
        result = calculate_dispersion(model, [587.6])
        self.assertAlmostEqual(float(result["beta2_fs2_mm"][0]), 57.54, delta=0.08)

    def test_bk7_catalog_values(self):
        model = fallback("specs/schott/N-BK7")
        self.assertAlmostEqual(float(model.n(0.5875618)), 1.5168, places=4)
        self.assertAlmostEqual(abbe_number(model), 64.17, delta=0.05)

    def test_caf2_fallback_model(self):
        model = fallback("main/CaF2/Malitson")
        self.assertAlmostEqual(float(model.n(0.5876)), 1.4338, places=4)
        self.assertEqual(model.model_name, "Sellmeier")
        self.assertTrue(model.is_formula)

    def test_thickness_scales_gdd_and_tod(self):
        model = fallback("main/SiO2/Malitson")
        a = calculate_dispersion(model, [800], 1)
        b = calculate_dispersion(model, [800], 10)
        self.assertAlmostEqual(float(b["GDD_fs2"][0] / a["GDD_fs2"][0]), 10, places=9)
        self.assertAlmostEqual(float(b["TOD_fs3"][0] / a["TOD_fs3"][0]), 10, places=9)

    def test_gaussian_pulse_zero_gdd(self):
        self.assertEqual(float(pulse_broadening(30, 0)), 30)

    def test_formula_vectorization(self):
        out = evaluate_formula(1, [0, 0.7, 0.1], np.array([0.5, 0.6]))
        self.assertEqual(out.shape, (2,))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_all_formula_evaluations(self):
        wl = 1.0
        test_cases = [
            (1, [0, 0.5, 0.2]),
            (2, [0, 0.5, 0.2]),
            (3, [1.5, 0.1, -2]),
            (4, [1.0, 0.5, 2, 0.2, 1]),
            (5, [1.5, 0.01, -2]),
            (6, [0.0, 0.001, 100]),
            (7, [1.5, 0.01, 0.001, 0.0001]),
            (8, [0.2, 0.1, 0.5, 0.01]),
            (9, [1.5, 0.1, 0.5, 0.01, 0.8, 0.2]),
        ]
        for formula_id, coeffs in test_cases:
            val = evaluate_formula(formula_id, coeffs, wl)
            self.assertTrue(np.isfinite(val), f"Formula {formula_id} evaluated to non-finite")

    def test_unsupported_formula_raises(self):
        with self.assertRaises(ValueError):
            evaluate_formula(99, [0, 1], 1.0)

    def test_tabulated_material_model(self):
        payload = {
            "DATA": [
                {
                    "type": "tabulated nk",
                    "data": (
                        "0.4 1.50 0.001\n"
                        "0.5 1.51 0.002\n"
                        "0.6 1.52 0.003\n"
                        "0.7 1.53 0.004\n"
                        "0.8 1.54 0.005\n"
                        "0.9 1.55 0.006\n"
                        "1.0 1.56 0.007\n"
                    ),
                }
            ]
        }
        model = MaterialModel.from_yaml("test/tabulated", "Test Tabulated", "test.yml", payload)
        self.assertEqual(model.model_name, "Tabulated data")
        self.assertFalse(model.is_formula)
        self.assertAlmostEqual(float(model.n(0.55)), 1.515, places=3)
        self.assertAlmostEqual(float(model.k(0.55)), 0.0025, places=4)

        disp = calculate_dispersion(model, [550, 650], thickness_mm=2.0)
        self.assertEqual(len(disp["n"]), 2)
        self.assertTrue(np.all(np.isfinite(disp["beta2_fs2_mm"])))

    def test_fresnel_normal_incidence(self):
        result = fresnel_coefficients(1.0, 1.5, [0])
        self.assertAlmostEqual(float(result["R_s"][0]), 0.04, places=12)
        self.assertAlmostEqual(float(result["R_p"][0]), 0.04, places=12)
        self.assertAlmostEqual(float(result["T_s"][0]), 0.96, places=12)

    def test_fresnel_energy_conservation(self):
        result = fresnel_coefficients(1.0, 1.5, np.linspace(0, 89, 20))
        np.testing.assert_allclose(result["R_s"] + result["T_s"], 1, atol=1e-12)
        np.testing.assert_allclose(result["R_p"] + result["T_p"], 1, atol=1e-12)

    def test_p_reflection_vanishes_at_brewster_angle(self):
        brewster = np.rad2deg(np.arctan(1.5))
        result = fresnel_coefficients(1.0, 1.5, [brewster])
        self.assertLess(float(result["R_p"][0]), 1e-25)

    def test_total_internal_reflection(self):
        result = fresnel_coefficients(1.5, 1.0, [50])
        self.assertAlmostEqual(float(result["R_s"][0]), 1.0, places=12)
        self.assertAlmostEqual(float(result["R_p"][0]), 1.0, places=12)
        self.assertAlmostEqual(float(result["T_unpolarized"][0]), 0.0, places=12)

    def test_zero_crossings(self):
        x = np.array([100.0, 200.0, 300.0])
        y = np.array([-1.0, 1.0, 2.0])
        crossings = zero_crossings(x, y)
        self.assertEqual(len(crossings), 1)
        self.assertAlmostEqual(crossings[0], 150.0)

        # No crossings
        self.assertEqual(len(zero_crossings(x, [1.0, 2.0, 3.0])), 0)

    def test_catalog_entry_provenance(self):
        entry = CatalogEntry("shelf/book/page", "shelf", "book", "page", "Label", "data/test.yml")
        prov = RiiDatabase.provenance(entry)
        self.assertTrue(prov.endswith("data/test.yml"))


if __name__ == "__main__":
    unittest.main()
