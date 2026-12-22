# Optical Materials GUI

Fast, stateless ASGI web application for optical materials dispersion analysis and Fresnel calculations, powered by the **[`optical-materials`](https://github.com/brian-sinquin/optical-materials)** Python library.

- **Live app:** [optics.brian-sinquin.fr/materials](https://optics.brian-sinquin.fr/materials/)
- **Core library:** [github.com/brian-sinquin/optical-materials](https://github.com/brian-sinquin/optical-materials)

## Stack

- **Backend:** [Starlette](https://www.starlette.io/) + [Uvicorn](https://www.uvicorn.org/) with gzip-compressed JSON API (`/api/catalog`, `/api/dispersion`, `/api/fresnel`, `/health`).
- **Physics Engine:** [`optical-materials`](https://github.com/brian-sinquin/optical-materials) (3,576 RefractiveIndex.INFO materials bundled via `refractiveindex >= 1.2.0`, vectorized dispersion derivatives).
- **Frontend:** Zero-build HTML/JS SPA ([`static/index.html`](static/index.html)) with [Plotly.js](https://plotly.com/javascript/).

> Previously built with Streamlit; migrated to Starlette/Uvicorn for faster cold loads, lower memory footprint, stateless horizontal scaling, and a reusable JSON API.

## Quickstart

```bash
git clone https://github.com/brian-sinquin/optical-materials-gui.git
cd optical-materials-gui
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn web_app:app --host 127.0.0.1 --port 8501 --workers 2
```

Open `http://127.0.0.1:8501`.

## License

MIT — see [LICENSE](LICENSE).
