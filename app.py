"""lapsim-qss interactive setup tool.

Run:  py -3.12 -m streamlit run app.py

The app only draws: every calculation (setup changes, simulation, corner
comparison, YAML export) lives in the ``lapsim`` package, so the same functions
can later sit behind a REST API with a different front end.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from lapsim import build_track, load_car, simulate_lap
from lapsim.analysis import compare_corners, delta_time
from lapsim.datasets import TRACKS, fetch_track, is_downloaded
from lapsim.f1tracks import available_f1_tracks, default_line, load_meta
from lapsim.plots import format_lap_time
from lapsim.aero_opt import sweep as aero_sweep
from lapsim.tyre_energy import WHEELS, energy_by_corner, lift_sensitivity, tyre_energy
from lapsim.setup import apply_setup, car_to_yaml, current_setup, setup_changes, setup_params

ROOT = Path(__file__).resolve().parent
CARS_DIR = ROOT / "cars"
LINES = {"TUM racing line": "tum", "Minimum curvature (own)": "mincurv", "Centreline": "centre",
         "Rebuilt from FastF1 positions": "fastf1"}
LINE_NAMES = {v: k for k, v in LINES.items()}
BASE_COLOR, SETUP_COLOR = "#8a8f98", "#e8590c"

st.set_page_config(page_title="lapsim-qss", page_icon="🏁", layout="wide")


# ----------------------------------------------------------------- cached data

@st.cache_data(show_spinner="Re-simulating the lap with a lift in each corner...")
def lift_table(car_path: str, setup_items: tuple, track_name: str, line: str, zones: tuple,
               ers_on: bool, dv: float, prominence: float):
    car = apply_setup(get_car(car_path), dict(setup_items))
    trk = get_track(track_name, line)
    trk.set_drs_zones(list(zones))
    rows, _ = lift_sensitivity(car, trk, dv_kph=dv, ers=ers_on, prominence_kph=prominence)
    return rows

@st.cache_data(show_spinner="Simulating every downforce level...")
def downforce_table(car_path: str, setup_items: tuple, track_name: str, line: str, zones: tuple,
                    ers_on: bool, n_levels: int, balance: bool):
    car = apply_setup(get_car(car_path), dict(setup_items))
    trk = get_track(track_name, line)
    trk.set_drs_zones(list(zones))
    return aero_sweep(car, trk, n_levels=n_levels, ers=ers_on, optimise_balance=balance)


@st.cache_data(show_spinner=False)
def get_car(path: str):
    return load_car(path)


@st.cache_data(show_spinner="Building track and racing line...")
def get_track(name: str, line: str):
    return build_track(name, line=line)


def car_files() -> dict[str, Path]:
    """Public cars in cars/, private ones (git-ignored) in cars/private/."""
    found = {}
    for p in sorted(CARS_DIR.glob("*.yaml")) + sorted((CARS_DIR / "private").glob("*.yaml")):
        try:
            car = get_car(str(p))
        except Exception:  # aero map files or broken files are not cars
            continue
        label = car.name + (" (private)" if p.parent.name == "private" else "")
        found[label] = p
    return found


# --------------------------------------------------------------------- sidebar

st.sidebar.title("lapsim-qss")

cars = car_files()
# Optional deep link: ?car=f2_2024&track=Monza
qp_car = st.query_params.get("car")
car_index = next((i for i, p in enumerate(cars.values()) if p.stem == qp_car), 0)
car_label = st.sidebar.selectbox("Car", list(cars), index=car_index)
car_path = cars[car_label]
base_car = get_car(str(car_path))

f1_tracks = set(available_f1_tracks())
all_tracks = sorted(set(TRACKS) | f1_tracks)


def track_label(n: str) -> str:
    if n not in TRACKS:
        return f"{n} (FastF1 line)"
    if not is_downloaded(n) and n not in f1_tracks:
        return f"{n} (not downloaded)"
    return n


qp_track = st.query_params.get("track")
default_track = all_tracks.index(qp_track if qp_track in all_tracks else "Silverstone")
track_name = st.sidebar.selectbox("Track", all_tracks, index=default_track, format_func=track_label)

line_options = []
if track_name in TRACKS:
    line_options += ["tum", "mincurv", "centre"]
if track_name in f1_tracks:
    line_options.append("fastf1")
preferred = default_line(track_name)
line = st.sidebar.radio("Driven line", line_options, format_func=lambda v: LINE_NAMES[v],
                        index=line_options.index(preferred) if preferred in line_options else 0,
                        key=f"line:{track_name}")

if line != "fastf1" and not is_downloaded(track_name):
    st.sidebar.warning("Track data not downloaded yet (TUM racetrack-database, LGPL-3.0).")
    if st.sidebar.button(f"Download {track_name}", type="primary"):
        with st.spinner("Downloading..."):
            fetch_track(track_name)
        st.rerun()
    st.info("Download the track from the sidebar to run the simulation.")
    st.stop()

try:
    track = get_track(track_name, line)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# Options
has_ers = base_car.powertrain.ers.power_kw > 0
ers_on = st.sidebar.toggle("ERS deployment", value=has_ers, disabled=not has_ers,
                           help="Hybrid power. Energy use is reported against the per-lap limit.")

st.sidebar.markdown("**DRS zones** (distance along the lap, m)")
drs_key = f"drs:{track_name}:{line}"
drs_df = st.sidebar.data_editor(
    pd.DataFrame({"start_m": pd.Series(dtype=float), "end_m": pd.Series(dtype=float)}),
    num_rows="dynamic", key=drs_key, width="stretch",
    column_config={
        "start_m": st.column_config.NumberColumn("Start", min_value=0.0,
                                                 max_value=track.length, step=10.0),
        "end_m": st.column_config.NumberColumn("End", min_value=0.0,
                                               max_value=track.length, step=10.0),
    })
zones = [(float(r.start_m) / track.length, float(r.end_m) / track.length)
         for r in drs_df.dropna().itertuples()]

with st.sidebar.expander("Analysis"):
    prominence = st.number_input(
        "Corner detection: min speed drop [km/h]", 2.0, 30.0, 8.0, 1.0,
        help="A corner is a local speed minimum at least this much below its surroundings. "
             "Lower = more corners (fast sweeps appear); flat-out corners never appear.")

# Setup controls, built from lapsim.setup.setup_params(car)
st.sidebar.divider()
st.sidebar.subheader("Setup")
key_prefix = f"setup:{car_path.stem}:"
if st.sidebar.button("Reset to baseline"):
    for k in [k for k in st.session_state if str(k).startswith(key_prefix)]:
        del st.session_state[k]
    st.rerun()

baseline_values = current_setup(base_car)
setup: dict[str, float] = {}
groups: dict[str, list] = {}
for p in setup_params(base_car):
    groups.setdefault(p.group, []).append(p)
for group, params in groups.items():
    with st.sidebar.expander(group, expanded=(group == "Aero")):
        for p in params:
            scale = p.display_scale
            base_val = baseline_values[p.path]
            lo, hi = min(p.min, base_val), max(p.max, base_val)
            decimals = max(0, -int(np.floor(np.log10(p.step * scale) + 1e-9)))
            shown = st.slider(
                f"{p.label} [{p.unit}]", min_value=float(lo * scale), max_value=float(hi * scale),
                value=float(base_val * scale), step=float(p.step * scale),
                format=f"%.{decimals}f",
                help=f"{p.help} Baseline: {base_val * scale:g}", key=key_prefix + p.path,
                disabled=(p.path == "powertrain.ers.power_kw" and not has_ers))
            setup[p.path] = shown / scale

# ------------------------------------------------------------------ simulation

try:
    new_car = apply_setup(base_car, setup)
except ValueError as e:
    st.error(f"Invalid setup: {e}")
    st.stop()

track.set_drs_zones(zones)
base = simulate_lap(base_car, track, ers=ers_on)
new = simulate_lap(new_car, track, ers=ers_on)
changes = setup_changes(base_car, setup)
dt = delta_time(base, new)

# ---------------------------------------------------------------------- header

st.title(f"{base_car.name} · {track.name}")
is_map = base_car.aero.model == "map"
aero_note = ""
if is_map:
    aero_note = (" · aero map: " + base_car.aero.map.name
                 + (" (synthetic)" if base_car.aero.map.synthetic and "ynthetic" not in base_car.aero.map.name else ""))
line_note = {"fastf1": "line rebuilt from 2025 FastF1 positions",
             "tum": "TUM racing line"}.get(line, f"{LINE_NAMES[line].lower()}")
st.caption(f"{line_note}, {track.length:.0f} m"
           + (f" · elevation {track.info['elevation_range_m']:.0f} m" if "elevation_range_m" in track.info else "")
           + " · "
           f"{len(zones)} DRS zone(s) · QSS model, "
           f"{'calibrated against FastF1 laps (M3)' if 'calibrated' in car_path.stem else 'parameters uncalibrated'}"
           f"{aero_note}")
if line == "fastf1":
    st.info("This line was rebuilt from the real F1 positions (three laps averaged). On circuits "
            "where both exist it gives lap times within about 1 % of the TUM line, with a few "
            "corners off by more; read small differences with care.")
elif line == "tum" and track.info.get("tum_layout_matches") is False:
    st.warning("The TUM layout of this circuit differs from the 2025 one (changed corners). "
               "Use 'Rebuilt from FastF1 positions' for the current layout.")
if is_map:
    v_out = new_car.aero.ramp.first_speed_outside()
    if v_out is not None and v_out < new.v.max():
        st.warning(f"With this setup the ride height leaves the aero map above {v_out * 3.6:.0f} km/h "
                   f"(the car reaches {new.v_kph.max():.0f} km/h). Values there are clamped to the "
                   "map edge: treat that part as unreliable, and as a sign the car is too low or too "
                   "soft (floor stall / bottoming).")

c1, c2, c3, c4 = st.columns(4)
delta = new.lap_time - base.lap_time
c1.metric("Lap time (setup)", format_lap_time(new.lap_time),
          delta=f"{delta:+.3f} s" if changes else None, delta_color="inverse")
c2.metric("Baseline", format_lap_time(base.lap_time))
c3.metric("Top speed", f"{new.v_kph.max():.1f} km/h",
          delta=f"{new.v_kph.max() - base.v_kph.max():+.1f}" if changes else None)
if has_ers and ers_on:
    cut = new.extras.get("ers_cut_kph")
    c4.metric("ERS energy", f"{new.ers_energy_mj:.2f} MJ",
              delta=f"deploys up to {cut:.0f} km/h" if cut else "no clipping needed",
              delta_color="off",
              help=f"Energy deployed through the MGU-K, limited to {new.ers_budget_mj:g} MJ per lap. "
                   "It deploys from each corner exit up to a cut-off speed chosen to use exactly "
                   "the budget (clipping at the end of the straights). MGU-H energy is not "
                   "modelled.")
else:
    c4.metric("Min speed", f"{new.v_kph.min():.1f} km/h")

if changes:
    st.markdown("**Changes vs baseline:** " + " · ".join(
        f"{p.label} {o * p.display_scale:g} → {v * p.display_scale:g} {p.unit}"
        for p, o, v in changes))
else:
    st.markdown("Change the setup in the sidebar to compare against the baseline car file.")

# ------------------------------------------------------------------------ tabs

tab_trace, tab_map, tab_corners, tab_tyre, tab_df, tab_aero, tab_file = st.tabs(
    ["Speed trace", "Track map", "Corners", "Tyre energy", "Downforce", "Aero vs speed",
     "Setup file"])

with tab_trace:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.55, 0.25, 0.20])
    fig.add_trace(go.Scatter(x=base.s, y=base.v_kph, name="Baseline",
                             line=dict(color=BASE_COLOR, width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=new.s, y=new.v_kph, name="Setup",
                             line=dict(color=SETUP_COLOR, width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=base.s, y=dt, name="Δt (setup − baseline)", showlegend=False,
                             line=dict(color=SETUP_COLOR, width=1.3), fill="tozeroy"),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=new.s, y=new.gear, name="Gear", showlegend=False,
                             line=dict(color=SETUP_COLOR, width=1.2, shape="hv")), row=3, col=1)
    for a, b in zones:
        fig.add_vrect(x0=a * track.length, x1=b * track.length, fillcolor="green",
                      opacity=0.08, line_width=0, row=1, col=1)
    fig.update_yaxes(title_text="Speed [km/h]", row=1, col=1)
    fig.update_yaxes(title_text="Δt [s]", row=2, col=1)
    fig.update_yaxes(title_text="Gear", row=3, col=1)
    fig.update_xaxes(title_text="Distance [m]", row=3, col=1)
    fig.update_layout(height=640, hovermode="x unified", margin=dict(t=20, b=40),
                      legend=dict(orientation="h", y=1.04, x=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Δt > 0: the setup is behind the baseline at that point of the lap.")

with tab_map:
    show = st.radio("Colour by", ["Speed (setup)", "Speed change vs baseline"], horizontal=True)
    values = new.v_kph if show.startswith("Speed (") else new.v_kph - base.v_kph
    fmap = go.Figure()
    if track.edges:
        for ex, ey in track.edges.values():
            fmap.add_trace(go.Scatter(x=np.r_[ex, ex[0]], y=np.r_[ey, ey[0]], mode="lines",
                                      line=dict(color="#c9cdd3", width=1), hoverinfo="skip",
                                      showlegend=False))
    fmap.add_trace(go.Scatter(
        x=track.x, y=track.y, mode="markers", showlegend=False,
        marker=dict(size=4, color=values,
                    colorscale="Viridis" if show.startswith("Speed (") else "RdBu",
                    cmid=None if show.startswith("Speed (") else 0,
                    colorbar=dict(title="km/h")),
        customdata=np.c_[track.s, new.v_kph, base.v_kph, new.gear],
        hovertemplate=("s = %{customdata[0]:.0f} m<br>setup %{customdata[1]:.1f} km/h"
                       "<br>baseline %{customdata[2]:.1f} km/h<br>gear %{customdata[3]}"
                       "<extra></extra>")))
    fmap.add_trace(go.Scatter(x=[track.x[0]], y=[track.y[0]], mode="markers+text",
                              text=["Start"], textposition="top center", showlegend=False,
                              marker=dict(symbol="triangle-right", size=12, color="black")))
    fmap.update_yaxes(scaleanchor="x", scaleratio=1, visible=False)
    fmap.update_xaxes(visible=False)
    fmap.update_layout(height=620, margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(fmap, width="stretch")

with tab_corners:
    rows = compare_corners(base, new, track.kappa, prominence)
    if rows:
        df = pd.DataFrame(rows).drop(columns=["segment_m"])
        df.columns = ["Corner", "Distance [m]", "Direction", "Min speed base [km/h]",
                      "Min speed setup [km/h]", "Δv [km/h]", "Δt [s]", "Limiting axle"]
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"Δt [s]": st.column_config.NumberColumn(format="%+.3f"),
                                    "Δv [km/h]": st.column_config.NumberColumn(format="%+.1f")})
        st.caption("Each corner owns the track from the midpoint with the previous corner to "
                   "the midpoint with the next one (braking + corner + exit), so the Δt "
                   "column adds up to the lap-time delta. Only corners with a speed minimum "
                   "are listed (flat-out corners have none). Labels are the official turn "
                   "numbers when the FastF1 data were built (T10-T11 = one braking zone "
                   "covering both turns), otherwise C1, C2... from the track start. Limiting "
                   "axle = the axle that saturates first at the corner speed limit (baseline).")
    else:
        st.write("No corners detected.")

with tab_tyre:
    e_base = tyre_energy(base_car, base)
    e_new = tyre_energy(new_car, new)
    st.markdown("Sliding-energy proxy: energy the tyres dissipate by sliding, from the "
                "forces of the simulated lap and the slip a simplified Magic Formula needs "
                "to produce them. Use it to compare corners and setups, not as an absolute "
                "wear figure.")
    cols = st.columns(5)
    wb, wn = e_base.per_wheel_kj, e_new.per_wheel_kj
    for col, w in zip(cols, WHEELS):
        col.metric(f"{w} [kJ/lap]", f"{wn[w]:.0f}",
                   delta=f"{wn[w] - wb[w]:+.0f}" if changes else None, delta_color="inverse")
    cols[4].metric("Total [kJ/lap]", f"{e_new.total_kj:.0f}",
                   delta=f"{e_new.total_kj - e_base.total_kj:+.0f}" if changes else None,
                   delta_color="inverse")

    left, right = st.columns([1.1, 1])
    with left:
        which = st.radio("Map colour", ["Total", "Front axle", "Rear axle"], horizontal=True,
                         key="tyre_map_axle")
        vals = {"Total": e_new.total_per_m, "Front axle": e_new.front_per_m,
                "Rear axle": e_new.rear_per_m}[which]
        fe = go.Figure()
        if track.edges:
            for ex, ey in track.edges.values():
                fe.add_trace(go.Scatter(x=np.r_[ex, ex[0]], y=np.r_[ey, ey[0]], mode="lines",
                                        line=dict(color="#c9cdd3", width=1), hoverinfo="skip",
                                        showlegend=False))
        fe.add_trace(go.Scatter(
            x=track.x, y=track.y, mode="markers", showlegend=False,
            marker=dict(size=4, color=vals, colorscale="Inferno", cmin=0,
                        cmax=float(np.percentile(vals, 98)), colorbar=dict(title="J/m")),
            customdata=np.c_[track.s, vals, new.v_kph, 100 * e_new.utilisation[0],
                             100 * e_new.utilisation[1]],
            hovertemplate=("s = %{customdata[0]:.0f} m<br>%{customdata[1]:.0f} J/m<br>"
                           "%{customdata[2]:.0f} km/h<br>grip used F %{customdata[3]:.0f} %"
                           " / R %{customdata[4]:.0f} %<extra></extra>")))
        fe.update_yaxes(scaleanchor="x", scaleratio=1, visible=False)
        fe.update_xaxes(visible=False)
        fe.update_layout(height=480, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fe, width="stretch")
    with right:
        by_corner = energy_by_corner(new, e_new, prominence)
        if by_corner:
            names = [r["corner"] for r in by_corner]
            fb = go.Figure()
            fb.add_trace(go.Bar(x=names, y=[r["front_kj"] for r in by_corner], name="Front",
                                marker_color="#4c6ef5"))
            fb.add_trace(go.Bar(x=names, y=[r["rear_kj"] for r in by_corner], name="Rear",
                                marker_color="#e8590c"))
            fb.update_layout(barmode="stack", height=480, margin=dict(t=30, b=40),
                             yaxis_title="kJ per corner (braking + corner + exit)",
                             title="Tyre energy by corner", legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fb, width="stretch")

    st.subheader("Where should the driver lift?")
    c1, c2 = st.columns([1, 1])
    dv = c1.slider("Lift: corner taken this much slower [km/h]", 2, 15, 5, 1, key="lift_dv")
    axle_focus = c2.radio("Rank by energy saved on", ["Both axles", "Front axle", "Rear axle"],
                          horizontal=True, key="lift_axle")
    st.caption("Each corner is re-simulated on its own with the whole arc dv slower than the "
               "current setup's lap; braking and exit adapt. The ERS cut-off speed is kept from "
               "the lap above.")
    if st.button("Compute lift ranking", type="primary"):
        st.session_state["lift_requested"] = True
    if st.session_state.get("lift_requested"):
        setup_items = tuple(sorted(setup.items()))
        lifts = lift_table(str(car_path), setup_items, track_name, line,
                           tuple(zones), ers_on, float(dv), float(prominence))
        focus = {"Both axles": "total", "Front axle": "front", "Rear axle": "rear"}[axle_focus]
        lifts = sorted(lifts, key=lambda r: r.per_tenth(focus), reverse=True)
        best = lifts[0]
        de_focus = {"total": best.de_total_kj, "front": best.de_front_kj,
                    "rear": best.de_rear_kj}[focus]
        st.success(f"Best place to lift: **{best.corner}** (s = {best.s_m:.0f} m, "
                   f"{best.v_min_kph:.0f} km/h). Taking it {dv} km/h slower costs "
                   f"**{best.dt_s:.3f} s** and saves **{de_focus:.0f} kJ** "
                   f"({'both axles' if focus == 'total' else focus + ' axle'}): "
                   f"{best.per_tenth(focus):.0f} kJ per tenth.")
        df = pd.DataFrame([{
            "Rank": i + 1, "Corner": r.corner, "Distance [m]": round(r.s_m),
            "Min speed [km/h]": round(r.v_min_kph, 1), "Time lost [s]": r.dt_s,
            "Saved front [kJ]": r.de_front_kj, "Saved rear [kJ]": r.de_rear_kj,
            "Saved total [kJ]": r.de_total_kj, "kJ per tenth": r.per_tenth(focus),
            "Limiting axle": r.limiting_axle} for i, r in enumerate(lifts)])
        st.dataframe(df, hide_index=True, width="stretch", column_config={
            "Time lost [s]": st.column_config.NumberColumn(format="%.3f"),
            "Saved front [kJ]": st.column_config.NumberColumn(format="%.1f"),
            "Saved rear [kJ]": st.column_config.NumberColumn(format="%.1f"),
            "Saved total [kJ]": st.column_config.NumberColumn(format="%.1f"),
            "kJ per tenth": st.column_config.ProgressColumn(
                format="%.1f", min_value=0.0, max_value=float(df["kJ per tenth"].max()))})
        fs = go.Figure(go.Scatter(
            x=df["Time lost [s]"], y=df[{"total": "Saved total [kJ]", "front": "Saved front [kJ]",
                                         "rear": "Saved rear [kJ]"}[focus]],
            mode="markers+text", text=df["Corner"], textposition="top center",
            marker=dict(size=10, color=df["kJ per tenth"], colorscale="Viridis")))
        fs.update_layout(height=380, margin=dict(t=20, b=40), xaxis_title="Lap time lost [s]",
                         yaxis_title="Tyre energy saved [kJ]")
        st.plotly_chart(fs, width="stretch")
        st.caption("Top-left is best: much energy for little time.")

with tab_df:
    st.markdown("Optimum downforce for this circuit: the lap is re-simulated at each level, "
                "starting from the current setup. "
                + ("Both wings move together across their ranges; downforce, drag and balance "
                   "come from the aero map." if is_map else
                   "Drag follows the car's drag polar, CdA = CdA0 + k·ClA²."))
    sweep_ok = is_map or new_car.aero.has_polar
    if not sweep_ok:
        st.warning("This car file has no drag polar (`aero.polar`), so more downforce would cost "
                   "no drag and the sweep would always pick the maximum.")
    c1, c2, c3 = st.columns([1, 1, 1])
    n_levels = c1.slider("Levels to simulate", 7, 21, 13, 2, key="df_levels")
    opt_bal = c2.checkbox("Also optimise the aero balance", value=True, key="df_balance")
    if c3.button("Find optimum downforce", type="primary", disabled=not sweep_ok):
        st.session_state["df_requested"] = True
    if sweep_ok and st.session_state.get("df_requested"):
        res = downforce_table(str(car_path), tuple(sorted(setup.items())), track_name, line,
                              tuple(zones), ers_on, int(n_levels), bool(opt_bal))
        best = res.best_balance or res.best_level
        limit = (" This is the top of the range: the car wants **as much downforce as it can "
                 "make** here." if res.at_upper_limit else
                 " This is the bottom of the range: the car wants **as little downforce as "
                 "possible** here." if res.at_lower_limit else "")
        cur = res.baseline
        st.success(f"Optimum level: **{res.best_value:.2f} {res.unit}** "
                   f"({res.best_level.label}).{limit} "
                   + (f"Best balance there: **{best.label}**. " if res.best_balance else "")
                   + f"Lap **{best.lap_time:.3f} s**, **{abs(cur.lap_time - best.lap_time):.3f} s "
                   f"{'faster' if best.lap_time <= cur.lap_time else 'slower'}** than the current "
                   f"setup; top speed {best.v_max_kph:.0f} km/h "
                   f"({best.v_max_kph - cur.v_max_kph:+.0f}), tyre energy {best.tyre_kj:.0f} kJ "
                   f"({best.tyre_kj - cur.tyre_kj:+.0f}).")

        def apply_best():
            for path, value in res.best_setup.items():
                prm = next((p for p in setup_params(base_car) if p.path == path), None)
                if prm is None:
                    continue
                shown = round(value * prm.display_scale / (prm.step * prm.display_scale)) \
                    * prm.step * prm.display_scale
                lo = min(prm.min, baseline_values[path]) * prm.display_scale
                hi = max(prm.max, baseline_values[path]) * prm.display_scale
                st.session_state[key_prefix + path] = float(min(max(shown, lo), hi))
            st.session_state["df_requested"] = False

        st.button("Apply this optimum to the setup", on_click=apply_best)

        xs = [p.value for p in res.levels]
        fl = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                           subplot_titles=("Lap time [s]", "Time vs current setup [s]",
                                           "Top speed [km/h] and tyre energy [kJ]"),
                           specs=[[{}, {}, {"secondary_y": True}]])
        fl.add_trace(go.Scatter(x=xs, y=[p.lap_time for p in res.levels], mode="lines+markers",
                                name="Lap time", line=dict(color=SETUP_COLOR)), row=1, col=1)
        fl.add_vline(x=res.best_value, line=dict(color="#666666", dash="dash"), row=1, col=1)
        fl.add_trace(go.Scatter(x=[cur.value], y=[cur.lap_time], mode="markers", name="Current",
                                marker=dict(color=BASE_COLOR, size=11, symbol="diamond")),
                     row=1, col=1)
        fl.add_trace(go.Scatter(x=xs, y=[p.t_corners - cur.t_corners for p in res.levels],
                                mode="lines+markers", name="In corners",
                                line=dict(color="#4c6ef5")), row=1, col=2)
        fl.add_trace(go.Scatter(x=xs, y=[p.t_straights - cur.t_straights for p in res.levels],
                                mode="lines+markers", name="On straights",
                                line=dict(color="#e03131")), row=1, col=2)
        fl.add_hline(y=0, line=dict(color="#999999", width=1), row=1, col=2)
        fl.add_trace(go.Scatter(x=xs, y=[p.v_max_kph for p in res.levels], mode="lines+markers",
                                name="Top speed", line=dict(color="#4c6ef5")), row=1, col=3)
        fl.add_trace(go.Scatter(x=xs, y=[p.tyre_kj for p in res.levels], mode="lines+markers",
                                name="Tyre energy", line=dict(color="#2b8a3e", dash="dot")),
                     row=1, col=3, secondary_y=True)
        for col in (1, 2, 3):
            fl.update_xaxes(title_text=res.unit, row=1, col=col)
        fl.update_layout(height=430, margin=dict(t=40, b=40),
                         legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fl, width="stretch")
        st.caption("Middle: downforce buys time in the corners and costs time on the straights "
                   "(full throttle, radius above 500 m); the optimum is where they balance. "
                   "Right: what a race setup trades against lap time: top speed to attack or "
                   "defend, and tyre energy (less sliding with more downforce).")
        if res.balance:
            fb2 = go.Figure(go.Scatter(x=[100 * p.balance_front for p in res.balance],
                                       y=[p.lap_time for p in res.balance], mode="lines+markers",
                                       text=[p.label for p in res.balance],
                                       line=dict(color=SETUP_COLOR)))
            fb2.update_layout(height=320, margin=dict(t=30, b=40),
                              title="Aero balance at the optimum level",
                              xaxis_title="Front share of downforce at 200 km/h [%]",
                              yaxis_title="Lap time [s]")
            st.plotly_chart(fb2, width="stretch")
        st.dataframe(pd.DataFrame([{
            "Level": p.label, "Lap [s]": round(p.lap_time, 3),
            "Straights [s]": round(p.t_straights, 3), "Corners [s]": round(p.t_corners, 3),
            "Top speed [km/h]": round(p.v_max_kph, 1), "Tyre energy [kJ]": round(p.tyre_kj),
            "Balance [% front]": round(100 * p.balance_front, 1)} for p in res.levels]),
            hide_index=True, width="stretch")

with tab_aero:
    v_axis = np.arange(0, max(base.v.max(), new.v.max()) + 1, 1.0)
    from lapsim.vehicle import aero_coeffs

    def aero_curves(car):
        czf, czr, cx = aero_coeffs(car, v_axis)
        return czf + czr, 100 * czf / (czf + czr), (czf + czr) / cx

    fa = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.10,
                       horizontal_spacing=0.08,
                       subplot_titles=("Ride height [mm]" if is_map else "Ride height (aero map mode only)",
                                       "Downforce Cz·S [m²]", "Aero balance front [%]",
                                       "Efficiency L/D"))
    for car_, name, color in ((base_car, "Baseline", BASE_COLOR), (new_car, "Setup", SETUP_COLOR)):
        czt, bal, ld = aero_curves(car_)
        kmh = v_axis * 3.6
        if is_map:
            ramp = car_.aero.ramp
            sel = ramp.v <= v_axis[-1]
            fa.add_trace(go.Scatter(x=ramp.v[sel] * 3.6, y=ramp.frh_mm[sel], name=f"{name} FRH",
                                    line=dict(color=color, width=1.6)), row=1, col=1)
            fa.add_trace(go.Scatter(x=ramp.v[sel] * 3.6, y=ramp.rrh_mm[sel], name=f"{name} RRH",
                                    line=dict(color=color, width=1.6, dash="dash")), row=1, col=1)
        fa.add_trace(go.Scatter(x=kmh, y=czt, name=name, showlegend=not is_map,
                                line=dict(color=color, width=1.6)), row=1, col=2)
        fa.add_trace(go.Scatter(x=kmh, y=bal, showlegend=False,
                                line=dict(color=color, width=1.6)), row=2, col=1)
        fa.add_trace(go.Scatter(x=kmh, y=ld, showlegend=False,
                                line=dict(color=color, width=1.6)), row=2, col=2)
    fa.add_hline(y=100 * new_car.mass.weight_dist_front, line=dict(color="#4c6ef5", dash="dot"),
                 annotation_text="static weight on front", row=2, col=1)
    if is_map:
        m = new_car.aero.map
        fa.add_hline(y=float(m.frh_mm[0]), line=dict(color="crimson", dash="dot"),
                     annotation_text="map lower edge (FRH)", row=1, col=1)
    fa.update_xaxes(title_text="Speed [km/h]", row=2, col=1)
    fa.update_xaxes(title_text="Speed [km/h]", row=2, col=2)
    fa.update_layout(height=620, margin=dict(t=40, b=40), legend=dict(orientation="h", y=-0.12))
    st.plotly_chart(fa, width="stretch")
    if is_map:
        st.caption("At each speed the downforce compresses springs and tyres, the car lowers, "
                   "the map changes; the ride heights shown are the converged fixed point. "
                   "Balance and L/D are read from the map, not chosen. Pitch under braking and "
                   "fuel burn are not modelled.")
    else:
        st.caption("Constant aero model: downforce, drag and balance do not change with speed. "
                   "Use a car with `aero.model: map` (e.g. the F2) to see ride-height effects.")

with tab_file:
    st.write("Current setup as a car file. Save it in `cars/` (or `cars/private/` for private "
             "data) to use it as a new baseline. In aero map mode, `map_file` is relative to "
             "the folder of the car file.")
    comment = (f"Setup derived from {car_path.name} in the lapsim-qss app.\n"
               + "\n".join(f"{p.label}: {o * p.display_scale:g} -> {v * p.display_scale:g} {p.unit}"
                           for p, o, v in changes))
    text = car_to_yaml(new_car, comment)
    st.download_button("Download YAML", text, file_name=f"{car_path.stem}_setup.yaml",
                       mime="text/yaml")
    st.code(text, language="yaml")
