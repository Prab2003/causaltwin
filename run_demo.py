"""Command-line walkthrough of CausalTwin on the simulated plant.

    python run_demo.py            # full run, writes charts and tables to results/
    python run_demo.py --quick    # fewer bootstrap runs, faster
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from causaltwin.engine import CausalTwinEngine, EngineConfig
from causaltwin.evaluate import (benchmark_summary, graph_check, high_risk_moments, rootcause_benchmark,
                                 rootcause_summary, true_attribution, whatif_benchmark)
from causaltwin.ingest import align_feeds, data_quality
from causaltwin.plant import MINUTES_PER_DAY, Plant, PlantConfig
from causaltwin.planner import DEFAULT_LEVERS, LABELS, InterventionPlanner, explain
from causaltwin.rootcause import (NO_ROLE, SYMPTOM, abnormal_readings, attribute, compare_table, normal_levels,
                                  path_text, root_causes)

OUT = Path("results")
LAYOUT = {"ambient_temp": (0, 2), "pump_fault": (0, 0), "load": (0, 1), "coolant_flow": (1, 0.3),
          "motor_temp": (2, 1), "cabinet_temp": (1, 2.4), "vibration": (3, 2), "failure": (3.2, 0.6),
          "line_voltage": (2, 2.4)}
DARK_NODES = {"load", "coolant_flow", "failure"}


def heading(text):
    print(f"\n{text}\n{'-' * len(text)}")


def draw_graph(graph, truth, path, title):
    g = nx.DiGraph()
    g.add_nodes_from(graph.variables)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    colors = {"load": "#0E7C86", "coolant_flow": "#0E7C86", "failure": "#C2410C"}
    nx.draw_networkx_nodes(g, LAYOUT, node_size=2600, ax=ax,
                           node_color=[colors.get(v, "#CBD5DA") for v in g.nodes])
    for nodes, color in ((DARK_NODES, "white"), (set(g.nodes) - DARK_NODES, "#1B2B34")):
        nx.draw_networkx_labels(g, LAYOUT, labels={v: LABELS[v].replace(" ", "\n") for v in nodes},
                                font_size=8, font_color=color, ax=ax)
    found = graph.edge_set()
    style = [(found & truth, "#1F7A3A", "solid"), (found - truth, "#C2410C", "solid"),
             (truth - found, "#8A969C", "dashed")]
    for edges, color, line in style:
        if edges:
            nx.draw_networkx_edges(g, LAYOUT, edgelist=list(edges), edge_color=color, style=line,
                                   width=2, arrowsize=18, node_size=2600, ax=ax)
    ax.set_title(title, fontsize=11)
    ax.margins(0.12)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def rootcause_rows(bench, roots):
    """Per-moment root-cause table for printing: each cause as 'CausalTwin / simulator truth' points."""
    def name(v):
        return LABELS.get(v, "none") if v else "none"

    rows = []
    for _, r in bench.iterrows():
        row = {"moment": f"{r['moment']:%d %b %H:%M}"}
        for c in roots:
            twin, true = r[f"{c} twin (pts)"], r[f"{c} true (pts)"]
            row[LABELS[c]] = "at normal" if pd.isna(twin) else f"{twin:+.1f} / {true:+.1f}"
        row["mean abs error"] = f"{r['mean abs error (pts)']:.1f}"
        row["top cause (twin / truth)"] = f"{name(r['top cause (twin)'])} / {name(r['top cause (true)'])}"
        row["match"] = "yes" if r["top cause matches"] else "no"
        row["most abnormal reading"] = f"{LABELS[r['most abnormal reading']]} ({r['its role']})"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)

    heading("1. Simulating the plant and ingesting its feeds")
    run = Plant(PlantConfig(seed=args.seed)).simulate()
    print(data_quality(**run.raw).to_string(index=False))
    frame = align_feeds(**run.raw)
    print(f"Aligned {len(frame):,} minutes x {frame.shape[1]} variables; {int(frame['failure'].sum())} trips logged.")

    engine = CausalTwinEngine(frame, EngineConfig(n_boot=10 if args.quick else 20))
    benches, rc_benches = [], []
    for day, label in ((8, "before the pump wears out"), (14, "after the pump wears out")):
        now = int(day * MINUTES_PER_DAY) - 1
        heading(f"2. Incident on day {day} ({label})")
        snap = engine.snapshot(now)
        scores, truth = graph_check(snap, run)
        print(f"Twin rebuilt from the last {engine.config.window_days:g} days of data, "
              f"ending {frame.index[snap.fit_end - 1]:%d %b %H:%M}.")
        print(snap.graph.table().drop(columns="p_value").to_string(index=False))
        print(f"Against the true graph: {scores['correct links']} correct, {scores['missed links']} missed, "
              f"{scores['false links']} false.")
        draw_graph(snap.graph, truth, OUT / f"graph_day{day}.png",
                   f"Discovered causal graph, day {day} (green = correct, red = false, dashed = missed)")

        lo, hi, _ = snap.ensemble.interval(snap.state)
        twin_risk = snap.twin.forecast(snap.state).risk
        real = Plant(run.config).true_risk(run, now)
        print(f"\nTrip risk in the next hour: CausalTwin {twin_risk:.0%} (90% range {lo:.0%}-{hi:.0%}), "
              f"correlation model {snap.baseline.risk(snap.state):.0%}, simulator truth {real:.0%}.")

        roots = root_causes(snap.graph)
        why = attribute(snap.twin, snap.state, roots, normal_levels(frame, snap.fit_start, snap.fit_end, roots))
        why_true = true_attribution(run, now, why)
        print(f"\nWhy is the risk high? Points of next-hour trip risk each root cause adds, compared with its "
              f"normal level (median of the last {engine.config.window_days:g} days; pump normally off):")
        print(compare_table(why, why_true).to_string(index=False))
        print(f"Risk now -> with every root cause at normal: CausalTwin {why.risk_now:.0%} -> {why.risk_normal:.0%}, "
              f"simulator truth {why_true.risk_now:.0%} -> {why_true.risk_normal:.0%} "
              "(600 and 1,500 simulated futures per scenario).")
        for c in roots:
            print(f"  {LABELS[c]}: " + "; ".join(path_text(p) for p in why.paths[c]))
        print("Symptoms (effects, not causes): " + ", ".join(LABELS[v] for v in why.with_role(SYMPTOM)) +
              ". No causal role: " + ", ".join(LABELS[v] for v in why.with_role(NO_ROLE)) + ".")
        ranked = abnormal_readings(frame, snap.fit_start, snap.fit_end, snap.state, snap.twin.variables).head(3)
        print("Most abnormal readings (the usual alarm view): " + "; ".join(
            f"{LABELS[r.variable]} (z = {r.z:.1f}, {why_true.roles[r.variable]})" for r in ranked.itertuples()) + ".")

        rec = InterventionPlanner(snap.twin, snap.ensemble).recommend(snap.state, target=0.4)
        if rec.plans:
            best = rec.plans[0]
            print("\nRecommendation:\n" + explain(best, rec, confidence=snap.graph.confidence))
            print(f"Applied in the simulator, the real risk becomes "
                  f"{Plant(run.config).true_risk(run, now, do=best.multipliers()):.0%}.")

        moments = high_risk_moments(snap, frame, k=6) + [now]
        bench = whatif_benchmark(snap, run, sorted(set(moments)))
        bench["day"] = day
        benches.append(bench)
        print("\nWhat-if accuracy at", len(set(moments)), "high-risk moments (change in trip risk):")
        print(benchmark_summary(bench).round(3).to_string(index=False))

        rc = rootcause_benchmark(snap, run, frame, sorted(set(moments)))
        rc.insert(0, "day", day)
        rc_benches.append(rc)
        print(f"\nRoot-cause attribution at {len(rc)} high-risk moments "
              "(points of trip risk, CausalTwin / simulator truth):")
        print(rootcause_rows(rc, roots).to_string(index=False))

    heading("3. The graph keeps updating")
    history = engine.graph_history(step_hours=12)
    history.to_csv(OUT / "edge_history.csv")
    edge = "load → coolant_flow"
    if edge in history:
        first = history.index[history[edge] > 0]
        if len(first):
            print(f"New link '{edge}' first detected in the window ending {first[0]:%d %b %H:%M} "
                  f"(pump wear began {run.truth.index[int(10 * MINUTES_PER_DAY)]:%d %b %H:%M}).")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for col in [c for c in (edge, "motor_temp → failure", "coolant_flow → motor_temp") if c in history]:
        ax.plot(history.index, history[col], marker="o", label=col)
    ax.axvline(run.truth.index[int(10 * MINUTES_PER_DAY)], color="#C2410C", linestyle="--", label="pump starts wearing out")
    ax.set_ylabel("link strength")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "edge_history.png", dpi=160)
    plt.close(fig)

    all_bench = pd.concat(benches, ignore_index=True)
    all_bench.to_csv(OUT / "whatif_benchmark.csv", index=False)
    summary = benchmark_summary(all_bench)
    summary.to_csv(OUT / "whatif_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = range(len(summary))
    ax.bar([i - 0.2 for i in x], summary["CausalTwin error"], width=0.4, label="CausalTwin", color="#0E7C86")
    ax.bar([i + 0.2 for i in x], summary["correlation model error"], width=0.4, label="Correlation model", color="#C2410C")
    ax.set_xticks(list(x), summary["intervention"], fontsize=8)
    ax.set_ylabel("avg error in predicted risk change")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "whatif_errors.png", dpi=160)
    plt.close(fig)

    heading("4. Overall what-if accuracy (both incidents)")
    print(summary.round(3).to_string(index=False))

    heading("5. Root-cause attribution (both incidents)")
    all_rc = pd.concat(rc_benches, ignore_index=True)
    all_rc.to_csv(OUT / "rootcause_benchmark.csv", index=False)
    s = rootcause_summary(all_rc)
    n = s["moments"]
    print(f"Moments checked: {n}. Mean absolute error of the twin's shares: {s['mean abs error (pts)']:.1f} "
          "points of trip risk.")
    print(f"Top root cause matches the simulator at {s['top cause matches']} of {n} moments.")
    by_role = ", ".join(f"{role} {k}" for role, k in s["most abnormal reading, by role"].items())
    readings = ", ".join(f"{LABELS[v]} {k}" for v, k in s["most abnormal reading"].items())
    print(f"Typical approach (flag the most abnormal reading). What the flagged reading really was: {by_role} "
          f"(of {n} moments). Readings flagged: {readings}. It was the true top root cause at "
          f"{s['most abnormal is top cause']} of {n} moments.")
    print(f"\nCharts and tables saved in {OUT.as_posix()}/")


if __name__ == "__main__":
    main()
