from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from optical_materials.database import RiiDatabase
from optical_materials.dispersion import (
    abbe_number,
    calculate_dispersion,
    fresnel_coefficients,
    pulse_broadening,
    zero_crossings,
)

st.set_page_config(page_title="Optical Materials Lab", page_icon="◈", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700&display=swap');
:root { --ink:#152a35; --muted:#61737c; --teal:#087e8b; --coral:#ff6b4a; --paper:#f4f1ea; }
.stApp { background: radial-gradient(circle at 90% 0%, #dbeeea 0, transparent 33%), var(--paper); color:var(--ink); }
html, body, [class*="css"] { font-family:'Manrope',sans-serif; }
h1,h2,h3 { letter-spacing:-.04em; color:var(--ink)!important; }
code,[data-testid="stMetricValue"] { font-family:'DM Mono',monospace!important; }
.hero { padding:1.2rem 0 .7rem; border-bottom:1px solid #b9c5c4; margin-bottom:1.2rem; }
.eyebrow { color:var(--teal); font:500 .75rem 'DM Mono'; letter-spacing:.16em; text-transform:uppercase; }
.hero h1 { font-size:clamp(2.1rem,5vw,4.6rem); line-height:.92; margin:.45rem 0 .7rem; }
.hero p { max-width:760px; color:var(--muted); font-size:1.02rem; }
.source-card { background:#fffdf8; border:1px solid #d8d4c9; border-left:4px solid var(--teal); padding:.9rem 1rem; border-radius:.25rem; }
[data-testid="stMetric"] { background:#fffdf8; border:1px solid #d8d4c9; padding:.7rem .85rem; border-radius:.25rem; }
[data-testid="stMetricLabel"] { color:var(--muted); }
.stTabs [data-baseweb="tab-list"] { gap:1.2rem; border-bottom:1px solid #c5cecb; }
.stTabs [aria-selected="true"] { color:var(--teal)!important; border-bottom-color:var(--teal)!important; }
.note { color:var(--muted); font-size:.84rem; }
</style>
<div class="hero"><div class="eyebrow">RefractiveIndex.INFO · dispersion workbench</div>
<h1>Optical Materials Lab</h1><p>From published Sellmeier models to pulse-level consequences. Inspect refractive index, group transport, high-order dispersion, material loss and thickness-dependent phase in one traceable workspace.</p></div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def database() -> RiiDatabase:
    return RiiDatabase()


@st.cache_resource(show_spinner="Loading the RefractiveIndex.INFO catalog…")
def get_catalog(refresh: bool = False):
    return database().catalog(refresh=refresh)


@st.cache_resource(show_spinner="Retrieving published optical constants…")
def get_material(key: str, refresh: bool = False):
    entry = next(item for item in get_catalog() if item.key == key)
    return database().material(entry, refresh=refresh)


def clean_markup(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text).strip()


def sci(value: float, digits: int = 4) -> str:
    if not np.isfinite(value):
        return "—"
    return f"{value:.{digits}g}"


db = database()
refresh_requested = st.session_state.pop("_refresh_rii_database", False)
catalog = get_catalog(refresh_requested)
if db.last_warning:
    st.warning(db.last_warning)

with st.sidebar:
    st.markdown("### Dataset")
    query = st.text_input(
        "Filter material, author or manufacturer", placeholder="e.g. SiO2, BK7, sapphire"
    )
    filtered = [
        e for e in catalog if query.lower() in e.label.lower() or query.lower() in e.key.lower()
    ]
    if not filtered:
        st.error("No catalog matches. Try a shorter formula or author name.")
        st.stop()
    default_index = next((i for i, e in enumerate(filtered) if e.key == "main/SiO2/Malitson"), 0)
    entry = st.selectbox(
        "Published dataset",
        filtered,
        index=default_index,
        format_func=lambda e: clean_markup(e.label),
    )
    if st.button("Refresh source data", width="stretch"):
        st.cache_resource.clear()
        st.session_state["_refresh_rii_database"] = True
        st.rerun()
    st.divider()
    st.markdown("### Experiment")
    lo_hint, hi_hint = 400.0, 1600.0
    thickness_mm = st.number_input(
        "Material thickness (mm)", min_value=0.000001, value=1.0, step=0.1, format="%.6g"
    )
    center_nm = st.number_input("Probe wavelength (nm)", min_value=1.0, value=800.0, step=10.0)
    sweep = st.slider(
        "Sweep wavelength (nm)",
        min_value=100.0,
        max_value=20000.0,
        value=(lo_hint, hi_hint),
        step=10.0,
    )
    samples = st.select_slider("Sweep resolution", options=[101, 201, 401, 801, 1201], value=401)

try:
    material = get_material(entry.key)
except Exception as exc:
    st.error(f"Could not load this dataset: {exc}")
    st.stop()

valid_lo, valid_hi = np.asarray(material.wavelength_range_um) * 1000
if not valid_lo <= center_nm <= valid_hi:
    st.warning(
        f"The probe wavelength is outside the published validity range ({valid_lo:g}–{valid_hi:g} nm)."
    )
plot_lo, plot_hi = max(sweep[0], valid_lo), min(sweep[1], valid_hi)
if plot_lo >= plot_hi:
    st.error(
        f"The selected sweep does not overlap this dataset's {valid_lo:g}–{valid_hi:g} nm range."
    )
    st.stop()

wavelengths = np.linspace(plot_lo, plot_hi, samples)
probe = calculate_dispersion(material, [center_nm], thickness_mm)
series = calculate_dispersion(material, wavelengths, thickness_mm)

st.markdown(
    f"""
<div class="source-card"><b>{html.escape(clean_markup(entry.label))}</b><br>
<span class="note">{material.model_name} · {html.escape(material.backend_name)} · valid {valid_lo:g}–{valid_hi:g} nm · {html.escape(clean_markup(material.comments) or "No sample note provided")}</span></div>
""",
    unsafe_allow_html=True,
)

st.write("")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("n", sci(probe["n"][0], 7))
m2.metric("group index nᵍ", sci(probe["group_index"][0], 7))
m3.metric("GVD β₂", f"{sci(probe['beta2_fs2_mm'][0])} fs²/mm")
m4.metric("GDD β₂L", f"{sci(probe['GDD_fs2'][0])} fs²")
m5.metric("TOD β₃L", f"{sci(probe['TOD_fs3'][0])} fs³")

tabs = st.tabs(
    [
        "Dispersion map",
        "Point calculator",
        "Pulse propagation",
        "Loss & interfaces",
        "Data & provenance",
    ]
)

colors = {"teal": "#087e8b", "coral": "#ff6b4a", "navy": "#193b4d", "sand": "#b2915b"}
layout = dict(
    template="plotly_white",
    margin=dict(l=15, r=15, t=45, b=15),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#fffdf8",
    font=dict(family="Manrope", color="#263b44"),
    hovermode="x unified",
)

with tabs[0]:
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=wavelengths,
                y=series["n"],
                name="phase index n",
                line=dict(color=colors["navy"], width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=wavelengths,
                y=series["group_index"],
                name="group index nᵍ",
                line=dict(color=colors["teal"], width=2),
            )
        )
        fig.update_layout(
            **layout, title="Phase and group indices", xaxis_title="Vacuum wavelength (nm)"
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=wavelengths,
                y=series["beta2_fs2_mm"],
                name="β₂",
                line=dict(color=colors["coral"], width=2.5),
            )
        )
        fig.add_hline(y=0, line_color="#87969a", line_dash="dot")
        fig.update_layout(
            **layout,
            title="Group-velocity dispersion",
            xaxis_title="Vacuum wavelength (nm)",
            yaxis_title="β₂ (fs²/mm)",
        )
        st.plotly_chart(fig, width="stretch")
        z = zero_crossings(wavelengths, series["beta2_fs2_mm"])
        st.caption(
            "Zero-dispersion wavelength(s): "
            + (", ".join(f"{x:.2f} nm" for x in z) if len(z) else "none in sweep")
        )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=wavelengths,
            y=series["beta3_fs3_mm"],
            name="β₃",
            line=dict(color=colors["sand"], width=2.5),
        )
    )
    fig.add_hline(y=0, line_color="#87969a", line_dash="dot")
    fig.update_layout(
        **layout,
        title="Third-order dispersion",
        xaxis_title="Vacuum wavelength (nm)",
        yaxis_title="β₃ (fs³/mm)",
    )
    st.plotly_chart(fig, width="stretch")
    if not material.is_formula:
        st.warning(
            "β₂ and β₃ for tabulated data are derivatives of a local fifth-order fit. Treat high-order structure as fit-dependent, especially near sparse or noisy samples."
        )

with tabs[1]:
    st.markdown(f"#### {center_nm:g} nm through {thickness_mm:g} mm")
    fields = [
        ("Phase index", "n", ""),
        ("Extinction coefficient", "k", ""),
        ("dn/dλ", "dn_dlambda_per_um", "µm⁻¹"),
        ("Group index", "group_index", ""),
        ("Group velocity", "group_velocity_m_s", "m/s"),
        ("GVD / β₂", "beta2_fs2_mm", "fs²/mm"),
        ("TOD / β₃", "beta3_fs3_mm", "fs³/mm"),
        ("Dispersion D", "D_ps_nm_km", "ps/(nm·km)"),
        ("GDD", "GDD_fs2", "fs²"),
        ("TOD", "TOD_fs3", "fs³"),
        ("Phase delay", "phase_delay_fs", "fs"),
        ("Group delay", "group_delay_fs", "fs"),
        ("Excess group delay", "group_delay_vs_vacuum_fs", "fs"),
        ("Optical path", "optical_path_mm", "mm"),
    ]
    rows = [
        {"Quantity": name, "Value": float(probe[key][0]), "Unit": unit}
        for name, key, unit in fields
    ]
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={"Value": st.column_config.NumberColumn(format="%.8g")},
    )
    try:
        if valid_lo <= 486.1327 and valid_hi >= 656.2725:
            st.info(f"Calculated Fraunhofer Vd Abbe number: **{abbe_number(material):.3f}**")
    except Exception:
        pass

with tabs[2]:
    c1, c2 = st.columns([1, 2])
    with c1:
        pulse_fs = st.number_input(
            "Transform-limited intensity FWHM (fs)", min_value=0.1, value=30.0, step=1.0
        )
        broadened = pulse_broadening(pulse_fs, probe["GDD_fs2"])[0]
        st.metric("Output FWHM", f"{broadened:.4g} fs", delta=f"{broadened - pulse_fs:+.4g} fs")
        st.caption(
            "Gaussian pulse, GDD-only estimate. TOD-induced asymmetry and nonlinear propagation are not included."
        )
    with c2:
        out = pulse_broadening(pulse_fs, series["GDD_fs2"])
        fig = go.Figure(
            go.Scatter(
                x=wavelengths, y=out, line=dict(color=colors["teal"], width=2.5), name="output FWHM"
            )
        )
        fig.add_hline(
            y=pulse_fs, line_dash="dot", line_color=colors["navy"], annotation_text="input"
        )
        fig.update_layout(
            **layout,
            title=f"{pulse_fs:g} fs pulse after {thickness_mm:g} mm",
            xaxis_title="Center wavelength (nm)",
            yaxis_title="Output FWHM (fs)",
        )
        st.plotly_chart(fig, width="stretch")

with tabs[3]:
    a, b, c = st.columns(3)
    a.metric("Absorption coefficient", f"{sci(probe['absorption_cm-1'][0])} cm⁻¹")
    b.metric("Single-interface R", f"{100 * probe['surface_R'][0]:.4g}%")
    c.metric("Slab T (incoherent)", f"{100 * probe['slab_T_incoherent'][0]:.4g}%")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=wavelengths,
            y=100 * series["surface_R"],
            name="interface R",
            line=dict(color=colors["coral"]),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=wavelengths,
            y=100 * series["slab_T_incoherent"],
            name="slab T",
            line=dict(color=colors["teal"]),
        )
    )
    fig.update_layout(
        **layout,
        title="Normal-incidence interface and slab estimate",
        xaxis_title="Wavelength (nm)",
        yaxis_title="Power (%)",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "The slab estimate sums incoherent internal reflections. It excludes thin-film interference, scattering, roughness and nonlinear absorption. k=0 when the selected source provides no extinction data."
    )

    st.divider()
    st.markdown("#### Angle-dependent Fresnel coefficients")
    fc1, fc2, fc3 = st.columns([1.35, 1, 1])
    with fc1:
        direction = st.radio(
            "Propagation direction", ["Ambient → material", "Material → ambient"], horizontal=True
        )
    with fc2:
        ambient_n = st.number_input(
            "Ambient refractive index", min_value=0.01, value=1.0, step=0.01, format="%.6g"
        )
    with fc3:
        incidence_deg = st.number_input(
            "Incidence angle from normal (°)", min_value=0.0, max_value=89.9, value=45.0, step=0.5
        )

    material_index = complex(float(probe["n"][0]), float(probe["k"][0]))
    if direction == "Ambient → material":
        n1, n2 = complex(ambient_n), material_index
        medium_label = f"{ambient_n:g} → {material_index.real:.6g}{material_index.imag:+.3g}i"
    else:
        n1, n2 = material_index, complex(ambient_n)
        medium_label = f"{material_index.real:.6g}{material_index.imag:+.3g}i → {ambient_n:g}"

    angles = np.linspace(0, 89.9, 721)
    angular = fresnel_coefficients(n1, n2, angles)
    selected = fresnel_coefficients(n1, n2, [incidence_deg])
    fm1, fm2, fm3, fm4 = st.columns(4)
    fm1.metric("Rₛ", f"{100 * selected['R_s'][0]:.5g}%")
    fm2.metric("Rₚ", f"{100 * selected['R_p'][0]:.5g}%")
    fm3.metric("Tₛ", f"{100 * selected['T_s'][0]:.5g}%")
    fm4.metric("Tₚ", f"{100 * selected['T_p'][0]:.5g}%")

    angle_notes = []
    if abs(n1.imag) < 1e-12 and abs(n2.imag) < 1e-12:
        brewster = np.rad2deg(np.arctan(n2.real / n1.real))
        angle_notes.append(f"Brewster θᴮ = {brewster:.3f}°")
        if n1.real > n2.real:
            critical = np.rad2deg(np.arcsin(n2.real / n1.real))
            angle_notes.append(f"critical θᶜ = {critical:.3f}°")
    elif abs(n2.imag) > 1e-12:
        pseudo_brewster = angles[int(np.nanargmin(angular["R_p"]))]
        angle_notes.append(f"pseudo-Brewster minimum near {pseudo_brewster:.3f}°")
    st.caption(f"n₁ → n₂: {medium_label} at {center_nm:g} nm · " + " · ".join(angle_notes))

    left_f, right_f = st.columns(2)
    with left_f:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=angles,
                y=100 * angular["R_s"],
                name="Rₛ",
                line=dict(color=colors["navy"], width=2.3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=angles,
                y=100 * angular["R_p"],
                name="Rₚ",
                line=dict(color=colors["coral"], width=2.3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=angles,
                y=100 * angular["R_unpolarized"],
                name="R unpol.",
                line=dict(color=colors["sand"], dash="dot"),
            )
        )
        fig.add_vline(x=incidence_deg, line_dash="dot", line_color="#87969a")
        fig.update_layout(
            **layout,
            title="Angular reflectance",
            xaxis_title="Incidence angle (°)",
            yaxis_title="Power reflectance (%)",
            yaxis_range=[0, 102],
        )
        st.plotly_chart(fig, width="stretch")
    with right_f:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=angles,
                y=100 * angular["T_s"],
                name="Tₛ",
                line=dict(color=colors["navy"], width=2.3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=angles,
                y=100 * angular["T_p"],
                name="Tₚ",
                line=dict(color=colors["teal"], width=2.3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=angles,
                y=100 * angular["T_unpolarized"],
                name="T unpol.",
                line=dict(color=colors["sand"], dash="dot"),
            )
        )
        fig.add_vline(x=incidence_deg, line_dash="dot", line_color="#87969a")
        fig.update_layout(
            **layout,
            title="Angular transmittance",
            xaxis_title="Incidence angle (°)",
            yaxis_title="Power transmittance (%)",
            yaxis_range=[0, 102],
        )
        st.plotly_chart(fig, width="stretch")

    amplitude_rows = []
    for symbol in ("r_s", "r_p", "t_s", "t_p"):
        value = complex(selected[symbol][0])
        amplitude_rows.append(
            {
                "Coefficient": symbol.replace("_", ""),
                "Real": value.real,
                "Imaginary": value.imag,
                "Magnitude": abs(value),
                "Phase (°)": np.rad2deg(np.angle(value)),
            }
        )
    details, ellipsometry = st.columns([1.5, 1])
    with details:
        st.dataframe(
            pd.DataFrame(amplitude_rows),
            hide_index=True,
            width="stretch",
            column_config={
                name: st.column_config.NumberColumn(format="%.7g")
                for name in ("Real", "Imaginary", "Magnitude", "Phase (°)")
            },
        )
    with ellipsometry:
        st.metric("Ellipsometric Ψ", f"{selected['psi_deg'][0]:.5g}°")
        st.metric("Ellipsometric Δ", f"{selected['delta_deg'][0]:.5g}°")
        theta_t = complex(selected["theta_t_deg"][0])
        transmitted_angle = (
            f"{theta_t.real:.5g}°"
            if abs(theta_t.imag) < 1e-10
            else f"{theta_t.real:.5g}{theta_t.imag:+.5g}i°"
        )
        st.metric("Snell angle θₜ", transmitted_angle)
    if abs(n1.imag) > 1e-12:
        st.info(
            "For incidence from an absorbing material, a single real incidence angle is a useful interface convention but does not fully describe an inhomogeneous wave. Interpret power coefficients with care."
        )

with tabs[4]:
    st.markdown("#### Source and experimental context")
    st.markdown(clean_markup(material.references) or "No reference text supplied.")
    st.write("Conditions", material.conditions or "Not specified")
    st.write("Reported properties", material.properties or "Not specified")
    st.link_button("Open the exact source YAML", db.provenance(entry))
    df = pd.DataFrame(series)
    st.download_button(
        "Download calculated sweep (CSV)",
        df.to_csv(index=False),
        file_name=f"{entry.book}-{entry.page}-dispersion.csv",
        mime="text/csv",
    )
    st.caption(
        "Database content is CC0. Cite both the original publication above and M. N. Polyanskiy, Scientific Data 11, 94 (2024), DOI: 10.1038/s41597-023-02898-2."
    )
