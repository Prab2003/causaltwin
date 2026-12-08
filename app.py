"""CausalTwin dashboard.  Run with:  streamlit run app.py"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from causaltwin.engine import CausalTwinEngine, EngineConfig
from causaltwin.evaluate import (WHATIF_TESTS, benchmark_summary, graph_check, high_risk_moments,
                                 true_attribution, whatif_benchmark)
from causaltwin.ingest import align_feeds, data_quality
from causaltwin.plant import MINUTES_PER_DAY, START_TIME, Plant, PlantConfig
from causaltwin.planner import DEFAULT_LEVERS, LABELS, UNITS, InterventionPlanner, explain
from causaltwin.rootcause import (NO_ROLE, SYMPTOM, abnormal_readings, attribute, compare_table, normal_levels,
                                  path_text, root_causes, value_text)

st.set_page_config(page_title="CausalTwin", page_icon="⚙️", layout="wide")

LEVER_ROLE = {"load": "lever", "coolant_flow": "lever", "failure": "outcome",
              "ambient_temp": "input", "pump_fault": "input"}
FILL = {"lever": "#0E7C86", "outcome": "#C2410C", "input": "#8A9BA3"}


# ---------- cached computation ----------
@st.cache_resource(show_spinner="Simulating the plant and ingesting its feeds...")
def load_plant(seed: int, degrade: bool):
    run = Plant(PlantConfig(seed=seed, degrade_day=10.0 if degrade else None)).simulate()
    return run, align_feeds(**run.raw)


def engine_for(seed, degrade, window_days, alpha, n_boot):
    _, frame = load_plant(seed, degrade)
    return CausalTwinEngine(frame, EngineConfig(window_days=window_days, alpha=alpha, n_boot=n_boot))


@st.cache_resource(show_spinner="Rebuilding the causal twin from recent data...")
def load_snapshot(seed, degrade, now, window_days, alpha, n_boot):
    return engine_for(seed, degrade, window_days, alpha, n_boot).snapshot(now)


@st.cache_resource(show_spinner="Re-running discovery across the whole history...")
def load_history(seed, degrade, window_days, alpha):
    return engine_for(seed, degrade, window_days, alpha, 0).graph_history(step_hours=12)


@st.cache_resource(show_spinner="Scoring the last 24 hours...")
def load_timeline(seed, degrade, now, window_days, alpha, n_boot):
    snap = load_snapshot(seed, degrade, now, window_days, alpha, n_boot)
    return engine_for(seed, degrade, window_days, alpha, n_boot).risk_timeline(snap)


@st.cache_resource(show_spinner="Searching for the smallest intervention...")
def load_plan(seed, degrade, now, window_days, alpha, n_boot, target, robust):
    snap = load_snapshot(seed, degrade, now, window_days, alpha, n_boot)
    planner = InterventionPlanner(snap.twin, snap.ensemble, robust=0.8 if robust else None)
    return planner.recommend(snap.state, target=target)


@st.cache_resource(show_spinner="Checking predictions against the simulator...")
def load_benchmark(seed, degrade, now, window_days, alpha, n_boot):
    run, frame = load_plant(seed, degrade)
    snap = load_snapshot(seed, degrade, now, window_days, alpha, n_boot)
    moments = sorted(set(high_risk_moments(snap, frame, k=6) + [now]))
    return whatif_benchmark(snap, run, moments)


@st.cache_resource(show_spinner="Working out why the risk is high...")
def load_rootcause(seed, degrade, now, window_days, alpha, n_boot):
    run, frame = load_plant(seed, degrade)
    snap = load_snapshot(seed, degrade, now, window_days, alpha, n_boot)
    roots = root_causes(snap.graph)
    normal = normal_levels(frame, snap.fit_start, snap.fit_end, roots)
    why = attribute(snap.twin, snap.state, roots, normal)
    ranked = abnormal_readings(frame, snap.fit_start, snap.fit_end, snap.state, snap.twin.variables)
    return why, true_attribution(run, now, why), ranked


@st.cache_data(show_spinner=False)
def true_risk(seed, degrade, now, changes: tuple):
    run, _ = load_plant(seed, degrade)
    return Plant(run.config).true_risk(run, now, do=dict(changes) or None)


def graph_dot(graph, truth=None):
    lines = ['digraph G {', 'rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.7;',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
             'color="#5B6B73", fillcolor="#FFFFFF", fontcolor="#1B2B34", margin="0.15,0.08"];',
             'edge [fontname="Helvetica", fontsize=9, color="#3D4F58", fontcolor="#3D4F58"];']
    for v in graph.variables:
        role = LEVER_ROLE.get(v)
        if role:
            lines.append(f'"{v}" [label="{LABELS[v]}", fillcolor="{FILL[role]}", fontcolor="white"];')
        else:
            lines.append(f'"{v}" [label="{LABELS[v]}"];')
    found = graph.edge_set()
    for (a, b), e in graph.edges.items():
        width = 1 + 4 * abs(e.strength)
        conf = graph.confidence.get((a, b), np.nan)
        color = "#3D4F58"
        if truth is not None:
            color = "#1F7A3A" if (a, b) in truth else "#C2410C"
        lines.append(f'"{a}" -> "{b}" [penwidth={width:.1f}, color="{color}", '
                     f'label=" {conf:.0%} ", arrowhead={"normal" if e.coef > 0 else "tee"}];')
    if truth is not None:
        for a, b in truth - found:
            lines.append(f'"{a}" -> "{b}" [style=dashed, color="#8A969C", label=" missed "];')
    lines.append("}")
    return "\n".join(lines)


def pct(x):
    return f"{x:.0%}"


# Times are shown as simulation days rather than calendar dates. Day 0 is the date the simulation
# starts on, so the staged incidents fall on Day 8 and Day 14 and pump wear begins on Day 10, 15:00.
SIM_DAY0 = START_TIME.normalize()


def sim_label(ts, seconds: bool = False) -> str:
    """'Day 14, 14:59' for a timestamp (display only)."""
    day = (ts.normalize() - SIM_DAY0).days
    return f"Day {day}, {ts:%H:%M:%S}" if seconds else f"Day {day}, {ts:%H:%M}"


def sim_days(index) -> pd.Index:
    """Timestamps -> simulation day as a number (14.5 = Day 14, 12:00), for chart axes."""
    return pd.Index(((index - SIM_DAY0) / pd.Timedelta(days=1)).round(4), name="simulation day")


def sim_table(df: pd.DataFrame, seconds: bool = False) -> pd.DataFrame:
    """Copy of a raw feed with its timestamp column shown as simulation time."""
    out = df.copy()
    out["timestamp"] = out["timestamp"].map(lambda t: sim_label(t, seconds))
    return out.rename(columns={"timestamp": "time"})


def jump_to_day(target_day: float):
    """Button callback: move the stream-position slider to the given day."""
    st.session_state["day"] = target_day


def recommendation_lines(plan, rec, confidence, real_risk=None) -> list:
    """Recommendation-tab wording, built on planner.explain().

    Display only: the planner's own text (also printed by run_demo.py) is unchanged.
    """
    lines = explain(plan, rec, confidence=confidence).split("\n")
    # The tab's heading already names the plan, so start with the predicted effect instead.
    out = [f"Predicted trip risk over the next hour falls from {rec.base_risk:.0%} to {plan.risk:.0%}."]
    truth_line = (f"Applied to the simulator, the real risk becomes {real_risk:.0%}."
                  if real_risk is not None and not np.isnan(real_risk) else None)
    for line in lines[1:]:
        if line.startswith("90% of the bootstrap twins"):
            out.append(f"Uncertainty range (90% of bootstrap twins): {plan.risk_interval[0]:.0%} to "
                       f"{plan.risk_interval[1]:.0%}.")
            if truth_line:
                out.append(truth_line)
                truth_line = None
        else:
            out.append(line)
    if truth_line:  # no uncertainty range available: put the ground truth right after the first line
        out.insert(1, truth_line)
    # Levers with no causal path: say "no measurable effect" when the best change is under 0.5 points.
    for v, gain in rec.negligible.items():
        old = (f"{LABELS[v].capitalize()}: negligible effect (at most {gain * 100:.1f} points), "
               "because it has no causal path to a trip.")
        if gain * 100 < 0.5 and old in out:
            out[out.index(old)] = (f"{LABELS[v].capitalize()}: no measurable effect, "
                                   "because it has no causal path to a trip.")
    return out


def tab_intro(text: str):
    """One plain-language sentence at the top of a tab saying what it is for."""
    st.markdown(f"**What this tab is for:** {text}")


EFFECT_COLORS = {"raises the risk": "#C2410C", "lowers the risk": "#0E7C86", "at normal": "#8A9BA3"}


def contribution_chart(why):
    """Horizontal bars: points of next-hour trip risk each root cause adds (orange) or takes away (teal)."""
    rows = []
    for c in why.current:
        p = why.points.get(c, 0.0)
        rows.append({"root cause": f"{LABELS[c].capitalize()} ({value_text(c, why.current[c])})",
                     "points": round(p, 1),
                     "effect": "at normal" if c not in why.points else
                               "raises the risk" if p >= 0 else "lowers the risk"})
    data = pd.DataFrame(rows)
    present = [e for e in EFFECT_COLORS if e in set(data["effect"])]
    return alt.Chart(data).mark_bar().encode(
        x=alt.X("points:Q", title="points of next-hour trip risk"),
        y=alt.Y("root cause:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.Color("effect:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=present, range=[EFFECT_COLORS[e] for e in present])),
        tooltip=["root cause", "points", "effect"],
    ).properties(height=80 + 45 * len(rows))


def rootcause_lines(why) -> list:
    """One line per root cause: its value, its share (saying clearly when it lowers the risk) and its path."""
    lines = []
    for c in sorted(why.current, key=lambda c: -why.points.get(c, float("-inf"))):
        if c not in why.points:
            effect = "is at its normal level, so it adds nothing"
        elif why.points[c] >= 0:
            effect = f"adds **{why.points[c]:.1f} points**"
        else:
            effect = f"is currently **lowering** the risk by {-why.points[c]:.1f} points"
        routes = "; ".join(path_text(p) for p in why.paths[c])
        lines.append(f"**{LABELS[c].capitalize()}** ({value_text(c, why.current[c])}, normally "
                     f"{value_text(c, why.normal[c])}) {effect}. Path: {routes}.")
    return lines


# ---------- sidebar ----------
with st.sidebar:
    st.subheader("Scenario")
    seed = int(st.number_input("Simulation seed", min_value=1, max_value=999, value=7))
    degrade = st.checkbox("Coolant pump starts wearing out on day 10", value=True)
    st.session_state.setdefault("day", 8.0)
    day = st.slider("Stream position (day)", 4.25, 14.0, step=0.25, key="day",
                    help="Move through time. The twin is rebuilt every 6 hours from the previous 4 days. "
                         "Days 8 and 14 end in a staged overheating incident.")
    st.button("Jump to incident 1 (day 8)", on_click=jump_to_day, args=(8.0,))
    st.button("Jump to incident 2 (day 14)", on_click=jump_to_day, args=(14.0,))
    st.subheader("Decision")
    target = st.slider("Acceptable trip risk in the next hour", 10, 70, 40, 5, format="%d%%") / 100
    robust = st.toggle("Robust plan", value=False,
                       help="Find the smallest change that meets the target in 80% of the bootstrap twins, "
                            "not just on average. Slower (about 20 seconds).")
    with st.expander("Advanced"):
        window_days = st.select_slider("Learning window (days)", options=[3.0, 4.0, 5.0], value=4.0)
        alpha = st.select_slider("Evidence needed to keep a link (p-value)", options=[0.01, 0.001, 0.0001],
                                 value=0.001)
        n_boot = st.select_slider("Bootstrap runs", options=[10, 20, 30], value=20)

now = int(day * MINUTES_PER_DAY) - 1
run, frame = load_plant(seed, degrade)
snap = load_snapshot(seed, degrade, now, window_days, alpha, n_boot)
state = snap.state

# ---------- header ----------
st.title("CausalTwin")
st.write("Finds why the motor is about to trip, and the smallest change that would prevent it.")

with st.expander("How to read this page", expanded=True):
    st.markdown(
        "1. **Alert.** The status box below shows whether the trip risk for the next hour exceeds the "
        "acceptable limit set in the sidebar. The sidebar buttons jump to the two staged incidents.\n"
        "2. **Recommendation.** The **Recommendation** tab gives the smallest change that brings the risk "
        "below the limit, and the causal path it acts on.\n"
        "3. **Root cause.** The **Root cause** tab explains why the risk is high right now: how many points "
        "of the risk each root cause adds, checked against the simulator's ground truth.\n"
        "4. **What-if lab.** Test any change and compare three predictions: CausalTwin, a conventional "
        "correlation-based model, and the simulator's ground truth.\n"
        "5. **Causal graph.** The **Causal graph** tab shows the cause-and-effect structure behind the "
        "recommendation, with the confidence of each link.\n"
        "6. **Proof.** The **Proof** tab measures how far each model's predictions are from the ground truth."
    )

risk = snap.twin.forecast(state).risk
lo, hi, _ = snap.ensemble.interval(state)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Risk (CausalTwin)", pct(risk),
          help=f"Uncertainty range (90% of bootstrap twins): {pct(lo)} to {pct(hi)}")
c2.metric("Risk (correlation model)", pct(snap.baseline.risk(state)))
c3.metric("Risk (ground truth)", pct(true_risk(seed, degrade, now, ())))
c4.metric("Motor temperature", f"{state['motor_temp']:.1f} °C")
st.caption(f"Now: {sim_label(snap.timestamp)}. Twin last rebuilt at {sim_label(frame.index[snap.fit_end - 1])} "
           f"from {window_days:g} days of history.")
if risk > target:
    st.error(f"Trip risk is above the acceptable {pct(target)}. See the recommendation tab.")
else:
    st.success(f"Trip risk is within the acceptable {pct(target)}.")

tabs = st.tabs(["Monitor", "Causal graph", "What-if lab", "Recommendation", "Root cause", "Proof", "Data"])

# ---------- monitor ----------
with tabs[0]:
    tab_intro("Current status: the trip risk over the last 24 hours, as scored by both models, and the "
              "latest sensor readings.")
    st.subheader("Risk over the last 24 hours")
    timeline = load_timeline(seed, degrade, now, window_days, alpha, n_boot)
    st.line_chart(timeline.set_axis(sim_days(timeline.index), axis=0))
    st.caption("Both models score the same readings every 20 minutes. They often agree on *whether* risk "
               "is high; they disagree on *what to do about it*. Horizontal axis: simulation day "
               "(8.5 = Day 8, 12:00).")
    st.subheader("Current readings")
    readings = pd.DataFrame([{"variable": LABELS[v], "value": round(state[v], 2), "unit": UNITS.get(v, "")}
                             for v in snap.twin.variables])
    st.dataframe(readings, hide_index=True)

# ---------- causal graph ----------
with tabs[1]:
    tab_intro("The cause-and-effect structure learned from the data. Readings that are correlated but not "
              "causally linked have no arrow between them.")
    compare = st.checkbox("Compare with the simulator's true graph", value=False)
    scores, truth = graph_check(snap, run)
    st.graphviz_chart(graph_dot(snap.graph, truth if compare else None))
    st.caption("Arrow = direct cause one minute earlier. Thickness = strength. Label = share of bootstrap "
               "runs that found the link. A flat arrowhead means the cause pushes the effect down. "
               "Teal = levers an operator can move, grey = things nobody controls, orange = the outcome.")
    if compare:
        st.write(f"Against the truth: {scores['correct links']} correct, {scores['missed links']} missed, "
                 f"{scores['false links']} false (precision {scores['precision']:.0%}, recall {scores['recall']:.0%}).")
    table = snap.graph.table()
    table["cause"] = table["cause"].map(LABELS)
    table["effect"] = table["effect"].map(LABELS)
    table["confidence"] = table["confidence"].map(pct)
    st.dataframe(table.drop(columns="p_value"), hide_index=True)

    st.subheader("How the graph changes over time")
    history = load_history(seed, degrade, window_days, alpha)
    options = list(history.columns)
    default = [e for e in ("load → coolant_flow", "motor_temp → failure", "coolant_flow → motor_temp") if e in options]
    chosen = st.multiselect("Links to show", options, default=default)
    if chosen:
        st.line_chart(history[chosen].set_axis(sim_days(history.index), axis=0))
    st.caption("Discovery re-run every 12 hours on a sliding window. With pump wear switched on, a new link "
               "from line load to coolant flow appears after day 10: under heavy load the worn pump can no "
               "longer keep the coolant flowing. Horizontal axis: simulation day.")

# ---------- what-if lab ----------
with tabs[2]:
    tab_intro("Test a change before applying it to the machine, and compare the predictions of CausalTwin, "
              "a conventional correlation-based model and the simulator's ground truth.")
    st.write("Hold a change for the next hour and see what the twin expects to happen downstream.")
    cols = st.columns(len(DEFAULT_LEVERS))
    changes = {}
    for col, lever in zip(cols, DEFAULT_LEVERS):
        low = -lever.max_pct if lever.direction < 0 else -20
        high = lever.max_pct if lever.direction > 0 else 20
        value = col.slider(f"{LABELS[lever.variable].capitalize()} (%)", int(low), int(high), 0, 1)
        if value:
            changes[lever.variable] = value
    do = {v: 1 + p / 100 for v, p in changes.items()}
    base_fc = snap.twin.forecast(state)
    after_fc = snap.twin.forecast(state, do=do)
    after_lo, after_hi, _ = snap.ensemble.interval(state, do or None)
    ml0, ml1 = snap.baseline.risk(state), snap.baseline.risk(state, do)
    real0 = true_risk(seed, degrade, now, ())
    real1 = true_risk(seed, degrade, now, tuple(sorted(do.items())))
    m1, m2, m3 = st.columns(3)
    m1.metric("CausalTwin", pct(after_fc.risk), f"{(after_fc.risk - base_fc.risk) * 100:+.1f} pts", delta_color="inverse",
              help=f"90% range {pct(after_lo)} to {pct(after_hi)}")
    m2.metric("Correlation model", pct(ml1), f"{(ml1 - ml0) * 100:+.1f} pts", delta_color="inverse")
    m3.metric("Simulator ground truth", pct(real1), f"{(real1 - real0) * 100:+.1f} pts", delta_color="inverse")

    traj = pd.DataFrame({"no change": base_fc.trajectory["motor_temp"],
                         "with your change": after_fc.trajectory["motor_temp"]})
    st.write("Predicted motor temperature over the next hour (°C)")
    st.line_chart(traj)
    delta = (after_fc.trajectory - base_fc.trajectory).iloc[-1]
    effects = pd.DataFrame([{"variable": LABELS[v], "change after 60 min": f"{delta[v]:+.2f} {UNITS[v]}"}
                            for v in UNITS if abs(delta[v]) > 0.005])
    if not effects.empty:
        st.write("Downstream effects predicted by the twin")
        st.dataframe(effects, hide_index=True)
    st.caption("The correlation model edits one input and re-predicts with every other reading frozen. "
               "The twin lets the change ripple through the causal graph, the way the plant would.")

# ---------- recommendation ----------
with tabs[3]:
    tab_intro("The smallest change that brings the trip risk below the acceptable limit, and the causal "
              "path it acts on.")
    rec = load_plan(seed, degrade, now, window_days, alpha, n_boot, target, robust)
    if not rec.plans and rec.base_risk <= target:
        st.success(f"No intervention needed: predicted risk {pct(rec.base_risk)} is within {pct(target)}.")
    elif not rec.plans:
        st.warning("No combination of the available levers reaches the target within their limits. "
                   "Lower the target or escalate to a shutdown.")
    else:
        best = rec.plans[0]
        st.subheader(best.describe(DEFAULT_LEVERS))
        best_real = true_risk(seed, degrade, now, tuple(sorted(best.multipliers().items())))
        st.markdown("\n\n".join(recommendation_lines(best, rec, snap.graph.confidence, best_real)))
        rows = []
        for p in rec.plans:
            rows.append({"plan": p.describe(DEFAULT_LEVERS), "predicted risk": pct(p.risk),
                         "90% range": f"{pct(p.risk_interval[0])} to {pct(p.risk_interval[1])}",
                         "twins meeting target": pct(p.chance_target_met), "relative cost": round(p.cost, 1),
                         "simulator ground truth": pct(true_risk(seed, degrade, now, tuple(sorted(p.multipliers().items()))))})
        st.write("Cheapest plans found")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.write("What each lever can do on its own (at its maximum setting)")
    lever_rows = [{"lever": lv.action, "max change": f"{lv.max_pct:g}%",
                   "risk at max": pct(rec.lever_effects[lv.variable]),
                   "verdict": "negligible" if lv.variable in rec.negligible else "effective"} for lv in DEFAULT_LEVERS]
    st.dataframe(pd.DataFrame(lever_rows), hide_index=True)
    st.caption("Costs are relative weights per percent of change (lost output for load, pump energy for "
               "coolant), so the planner prefers the cheapest way to reach the target.")

# ---------- root cause ----------
with tabs[4]:
    tab_intro("Why is the trip risk high right now? How many points of the next-hour trip risk each root "
              "cause adds, compared with its normal level.")
    why, why_true, ranked = load_rootcause(seed, degrade, now, window_days, alpha, n_boot)
    if not why.current:
        st.info("The twin found no causal path to a trip in this learning window, so there is nothing to attribute.")
    else:
        left, right = st.columns([5, 4])
        with left:
            st.subheader("CausalTwin's explanation")
            st.write(f"Together the root causes add **{why.total:+.1f} points** to the next-hour trip risk. If "
                     f"every root cause were at its normal level, the risk would be **{pct(why.risk_normal)}**.")
            st.altair_chart(contribution_chart(why))
            st.markdown("\n\n".join(rootcause_lines(why)))
            symptoms = ", ".join(LABELS[v] for v in why.with_role(SYMPTOM))
            no_role = ", ".join(LABELS[v] for v in why.with_role(NO_ROLE))
            st.markdown(f"**Symptoms** (effects of the problem, not causes): {symptoms or 'none'}.  \n"
                        f"**No causal role** (no path to a trip): {no_role or 'none'}.")
            st.caption(f"Normal = median of the {window_days:g}-day learning window (the pump is normally off). "
                       "Each share is a Shapley value: the average drop in risk from bringing that cause back to "
                       "normal, over every order of doing so, so the shares add up to the total. Computed with "
                       "600 simulated futures per scenario (the headline risk uses 300), so it can differ from "
                       "the headline by about a point.")
        with right:
            st.subheader("Simulator ground truth")
            st.dataframe(compare_table(why, why_true)[["root cause", "CausalTwin", "simulator truth"]],
                         hide_index=True)
            st.caption(f"The same question asked of the simulator itself. With every root cause at normal, the "
                       f"risk would be {pct(why_true.risk_normal)} in the simulator "
                       f"({pct(why.risk_normal)} according to CausalTwin).")
            st.subheader("Typical approach: most abnormal readings")
            typical = pd.DataFrame([{"reading": LABELS[r.variable], "now": value_text(r.variable, r.value),
                                     "z": round(r.z, 1), "real role": why_true.roles.get(r.variable, NO_ROLE)}
                                    for r in ranked.head(5).itertuples()])
            st.dataframe(typical, hide_index=True)
            st.caption("The usual alarm view ranks readings by how far they are from normal (z-score against the "
                       "learning window; a pump fault counts only when it is on). It uses no cause-and-effect "
                       "knowledge. z = how many standard deviations from the average; real role = the reading's "
                       "part in the simulator's true graph.")

# ---------- proof ----------
with tabs[5]:
    tab_intro("Because the factory is simulated, the true effect of every change is known, so both models' "
              "predictions can be scored against it.")
    st.write("Because the plant is simulated, we know the real effect of every intervention. Below, both "
             "models are scored at the moments in the last day where the twin would have raised an alert, "
             "plus right now. Neither model was ever shown these interventions during training.")
    bench = load_benchmark(seed, degrade, now, window_days, alpha, n_boot)
    summary = benchmark_summary(bench)
    show = summary.copy()
    for c in show.columns[1:]:
        show[c] = (show[c] * 100).map(lambda x: f"{x:+.1f} pts" if "error" not in c else f"{x:.1f} pts")
    st.dataframe(show, hide_index=True)
    errors = summary.set_index("intervention")[["CausalTwin error", "correlation model error"]] * 100
    st.bar_chart(errors)
    st.caption("Average error in the predicted change of trip risk (percentage points); lower is better.")
    scores, _ = graph_check(snap, run)
    st.write(f"Graph recovery for this window: precision {scores['precision']:.0%}, recall {scores['recall']:.0%}, "
             f"{scores['false links']} false and {scores['missed links']} missed links.")

# ---------- data ----------
with tabs[6]:
    tab_intro("The raw sensor, weather and event feeds, and how they are aligned onto one per-minute "
              "timeline.")
    st.write("Three feeds arrive at different rates and are merged onto one per-minute timeline. "
             "Values are only ever carried forward, so no row uses information from the future.")
    st.dataframe(data_quality(**run.raw), hide_index=True)
    a, b = st.columns(2)
    a.write("Plant historian (1 minute, with gaps)")
    a.dataframe(sim_table(run.raw["historian"].iloc[now - 15:now + 1]), hide_index=True)
    b.write("Weather feed (5 minutes)")
    b.dataframe(sim_table(run.raw["weather"][run.raw["weather"]["timestamp"] <= frame.index[now]].tail(8)),
                hide_index=True)
    st.write("Event log (irregular)")
    st.dataframe(sim_table(run.raw["events"][run.raw["events"]["timestamp"] <= frame.index[now]].tail(12),
                           seconds=True), hide_index=True)
    st.write("Aligned table the twin learns from")
    aligned = frame.iloc[now - 10:now + 1].round(2)
    st.dataframe(aligned.set_axis(pd.Index([sim_label(t) for t in aligned.index], name="time"), axis=0))
