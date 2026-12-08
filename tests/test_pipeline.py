"""End-to-end checks against the simulator's ground truth.

Run with `python -m pytest -q` or simply `python tests/test_pipeline.py`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causaltwin.engine import CausalTwinEngine, EngineConfig  # noqa: E402
from causaltwin.evaluate import graph_check, true_attribution  # noqa: E402
from causaltwin.ingest import align_feeds  # noqa: E402
from causaltwin.plant import VARIABLES, Plant, PlantConfig  # noqa: E402
from causaltwin.planner import InterventionPlanner  # noqa: E402
from causaltwin.rootcause import attribute, normal_levels, root_causes  # noqa: E402

RUN = Plant(PlantConfig(seed=7)).simulate()
FRAME = align_feeds(**RUN.raw)
NOW = 14 * 1440 - 1
SNAP = CausalTwinEngine(FRAME, EngineConfig(n_boot=10)).snapshot(NOW)


def test_ingestion_matches_truth():
    gap = (FRAME[VARIABLES] - RUN.truth[VARIABLES]).abs().mean()
    assert gap["motor_temp"] < 0.05 and gap["pump_fault"] == 0 and gap["failure"] == 0
    assert gap["ambient_temp"] < 0.2          # slower weather feed, carried forward


def test_discovery_recovers_true_graph():
    scores, _ = graph_check(SNAP, RUN)
    assert scores["recall"] == 1.0 and scores["precision"] == 1.0


def test_decoys_have_no_effect_and_levers_do():
    base = SNAP.twin.forecast(SNAP.state).risk
    assert abs(SNAP.twin.forecast(SNAP.state, do={"cabinet_temp": 0.8}).risk - base) < 1e-9
    assert abs(SNAP.twin.forecast(SNAP.state, do={"vibration": 0.7}).risk - base) < 1e-9
    assert SNAP.twin.forecast(SNAP.state, do={"load": 0.9}).risk < base - 0.1
    assert SNAP.twin.forecast(SNAP.state, do={"coolant_flow": 1.15}).risk < base - 0.1


def test_recommendation_works_in_reality():
    rec = InterventionPlanner(SNAP.twin, SNAP.ensemble).recommend(SNAP.state, target=0.4)
    assert rec.plans, "expected at least one plan"
    real = Plant(RUN.config).true_risk(RUN, NOW, do=rec.plans[0].multipliers())
    assert real < 0.45
    assert set(rec.negligible) == {"cabinet_temp", "vibration"}


def test_root_cause_matches_truth():
    roots = root_causes(SNAP.graph)
    assert roots == ["ambient_temp", "load", "pump_fault"]
    normal = normal_levels(FRAME, SNAP.fit_start, SNAP.fit_end, roots)
    twin = attribute(SNAP.twin, SNAP.state, roots, normal)
    true = true_attribution(RUN, NOW, twin)
    assert twin.top() is not None and twin.top() == true.top()
    for attr in (twin, true):
        assert abs(sum(attr.points.values()) - attr.total) < 1e-9
        assert abs(attr.total - 100 * (attr.risk_now - attr.risk_normal)) < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
