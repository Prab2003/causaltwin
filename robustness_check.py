"""Discovery accuracy across several random plants (not just the demo seed).

    python robustness_check.py
"""
from causaltwin.discovery import discover, lagged_pairs
from causaltwin.engine import DISCOVERY_OPTIONS
from causaltwin.ingest import align_feeds
from causaltwin.plant import MINUTES_PER_DAY, VARIABLES, Plant, PlantConfig, true_edges

SEEDS = (7, 1, 2, 3, 4, 5)
WINDOW_ENDS = (6, 8, 13, 14)   # days; each window is the 4 days before a 6-hour refit point


def main():
    found_total = hits_total = truth_total = 0
    for seed in SEEDS:
        run = Plant(PlantConfig(seed=seed)).simulate()
        frame = align_feeds(**run.raw)
        notes = []
        for day in WINDOW_ENDS:
            end = int(day * MINUTES_PER_DAY) - 360
            part = frame.iloc[end - 4 * MINUTES_PER_DAY:end]
            graph = discover(*lagged_pairs(part, VARIABLES), VARIABLES, **DISCOVERY_OPTIONS)
            truth, found = true_edges(run.degraded_at(end - 1)), graph.edge_set()
            hits_total += len(found & truth)
            found_total += len(found)
            truth_total += len(truth)
            if found != truth:
                notes.append(f"day {day}: missed {sorted(truth - found)}, false {sorted(found - truth)}")
        print(f"seed {seed}: " + ("; ".join(notes) if notes else "all windows exact"))
    print(f"\nPrecision {hits_total / found_total:.1%}, recall {hits_total / truth_total:.1%} "
          f"over {len(SEEDS) * len(WINDOW_ENDS)} windows ({truth_total} true links).")


if __name__ == "__main__":
    main()
