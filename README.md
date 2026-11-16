# Optical Materials GUI

[![CI](https://github.com/brian-sinquin/optical-materials-gui/actions/workflows/ci.yml/badge.svg)](https://github.com/brian-sinquin/optical-materials-gui/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Streamlit App](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B.svg)](https://streamlit.io)

A research-oriented workbench and interactive graphical interface for optical materials dispersion analysis, built on top of the official [RefractiveIndex.INFO database](https://refractiveindex.info/).

Database synchronisation, caching, formula evaluation, and interpolation are backed by the [`refractiveindex`](https://pypi.org/project/refractiveindex/) package. The workbench adds source metadata exploration, automated numerical derivatives, group-velocity transport, pulse broadening estimations, and angle-resolved complex Fresnel boundary analysis.

---

## Key Features

- **Full Formula & Tabulated Support**: Evaluates all nine RefractiveIndex.INFO dispersion formula conventions (Sellmeier, Cauchy, Polynomial, Gas, Herzberger, Retro, Exotic, etc.) alongside tabulated $(n, k)$ datasets.
- **Dispersion & Group Transport**: Calculates phase index $n$, extinction coefficient $k$, $dn/d\lambda$, group index $n_g$, group velocity $v_g$, GVD ($\beta_2$), TOD ($\beta_3$), telecom dispersion parameter $D$, and zero-dispersion wavelengths (ZDW).
- **Thickness-Dependent Phase & Pulse Broadening**: Computes GDD ($\beta_2 L$), TOD ($\beta_3 L$), optical delay, excess group delay, and transform-limited Gaussian pulse broadening.
- **Loss & Interfaces**: Calculates linear absorption coefficients $\alpha$, normal-incidence Fresnel reflectance, and incoherent multi-pass slab transmittance.
- **Angle-Dependent Fresnel Coefficients**: Computes complex electric-field amplitudes ($r_s, r_p, t_s, t_p$), power coefficients ($R_s, R_p, T_s, T_p$), unpolarized averages, Brewster / pseudo-Brewster angles, critical angles for total internal reflection, reflection phases, and ellipsometric parameters $\Psi$ and $\Delta$.
- **Traceability & Export**: Displays exact upstream YAML citations, sample conditions, comments, reported properties, and provides one-click CSV export of calculated sweeps.
- **Offline Starter Fallbacks**: Bundled offline fallback models for fused silica ($\text{SiO}_2$), $\text{N-BK7}$, and $\text{CaF}_2$ ensure the app functions even without an active internet connection.

---

## Quickstart

### Prerequisites

- Python 3.10 or newer

### Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/brian-sinquin/optical-materials-gui.git
cd optical-materials-gui
```

Using standard `pip`:

```bash
python -m venv .venv
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Alternatively, using [`uv`](https://github.com/astral-sh/uv):

```bash
uv sync
```

### Launching the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

On first launch, the `refractiveindex` package downloads the official database into `.cache/refractiveindex.info-database`. The **Refresh source data** button inside the sidebar checks for and fetches the latest upstream revision.

---

## Programmatic Usage

The computational core can be used as a standalone Python library:

```python
import numpy as np
from optical_materials import MaterialModel, calculate_dispersion, fresnel_coefficients
from optical_materials.database import FALLBACKS

# Load a material model (e.g. Fused Silica)
data = FALLBACKS["main/SiO2/Malitson"]
model = MaterialModel.from_yaml("main/SiO2/Malitson", data["label"], data["path"], data["payload"])

# Calculate dispersion across wavelengths (nm) for a 5 mm window
sweep_nm = np.linspace(400, 1600, 301)
results = calculate_dispersion(model, sweep_nm, thickness_mm=5.0)
print(f"Index at 800 nm: {results['n'][100]:.5f}")
print(f"GVD at 800 nm: {results['beta2_fs2_mm'][100]:.2f} fs²/mm")
print(f"GDD for 5 mm: {results['GDD_fs2'][100]:.2f} fs²")

# Angle-dependent Fresnel coefficients (air -> material at 45°)
fresnel = fresnel_coefficients(1.0, complex(1.458, 0.0), [45.0])
print(f"Rs: {fresnel['R_s'][0]*100:.2f}%, Rp: {fresnel['R_p'][0]*100:.2f}%")
```

---

## Physics Conventions

- Propagation constant: $\beta(\omega) = \frac{n(\omega)\omega}{c}$
- Group-velocity dispersion (GVD): $\beta_2 = \frac{d^2\beta}{d\omega^2}$
- Third-order dispersion (TOD): $\beta_3 = \frac{d^3\beta}{d\omega^3}$
- Group-delay dispersion (GDD): $\text{GDD} = \beta_2 L$
- Third-order delay dispersion (TOD): $\text{TOD} = \beta_3 L$
- Telecom dispersion parameter: $D = -\frac{2\pi c}{\lambda^2} \beta_2$

Vacuum wavelengths are used throughout. Formula derivatives are evaluated via a scaled local tenth-order polynomial fit to preserve numerical stability; tabulated derivatives use a local fit of up to fifth order.

---

## Development & Testing

Install development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run test suite:

```bash
pytest --cov=optical_materials
```

Run linting and code formatting:

```bash
ruff check .
ruff format --check .
```

---

## Citation & License

- **Software**: Released under the [MIT License](LICENSE).
- **Database Content**: The upstream RefractiveIndex.INFO database is dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- If you use this tool in scientific work, please cite the original experimental papers associated with the specific material datasets, as well as:
  > M. N. Polyanskiy, “Refractiveindex.info database of optical constants,” *Scientific Data* **11**, 94 (2024), DOI: [10.1038/s41597-023-02898-2](https://doi.org/10.1038/s41597-023-02898-2).
