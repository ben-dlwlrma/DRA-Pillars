"""Recreate manuscript tables from full-precision seed-level AP data."""
import argparse
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("Easy", "Moderate", "Hard")


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def collect(rows, group, metric, name):
    return {int(row["seed"]): float(row[name]) for row in rows if row[group] == metric}


def stats(values):
    return "{:.3f}, {:.3f}".format(statistics.mean(values), statistics.stdev(values))


def aggregate_main(rows):
    print("Table 6 (mean, sample SD):")
    for exp in ["E0" + str(i) for i in range(6)]:
        values = [collect(rows, "experiment", exp, "AP_R40_" + m) for m in METRICS]
        assert all(set(v) == {0, 1, 2} for v in values)
        print(exp, " | ".join(stats(list(v.values())) for v in values))
    print("Table 7 (paired differences):")
    for a, b in [("E01","E00"),("E02","E01"),("E03","E02"),("E04","E03"),("E04","E00")]:
        print(a, "-", b, " | ".join(stats([
            collect(rows, "experiment", a, "AP_R40_" + m)[s] -
            collect(rows, "experiment", b, "AP_R40_" + m)[s] for s in range(3)]) for m in METRICS))
    print("Table 8 (seed AP):")
    for row in rows:
        print(row["experiment"], row["seed"], *(round(float(row["AP_R40_" + m]),3) for m in METRICS))
    print("Table 9 (interaction; each seed, mean):")
    for m in METRICS:
        cells = [collect(rows, "experiment", e, "AP_R40_" + m) for e in ("E04","E03","E05","E02")]
        deltas = [cells[0][s]-cells[1][s]-cells[2][s]+cells[3][s] for s in range(3)]
        print(m, *(round(x,3) for x in deltas), round(statistics.mean(deltas),3))


def sensitivity(rows, columns):
    settings = sorted({tuple(float(r[k]) for k in columns) for r in rows})
    for setting in settings:
        matching = [r for r in rows if tuple(float(r[k]) for k in columns) == setting]
        print(setting, " | ".join(stats([
              collect(matching, "experiment", "E04", "ap_r40_" + m.lower())[s] -
              collect(matching, "experiment", "E00", "ap_r40_" + m.lower())[s]
              for s in range(3)]) for m in METRICS))


def run_rows(directory, pilot=False):
    group = "candidate" if pilot else "experiment"
    rows = []
    expected = ["C" + str(i) for i in range(4)] if pilot else ["E0" + str(i) for i in range(6)]
    seeds = range(2) if pilot else range(3)
    for exp in expected:
        folder, = directory.glob(exp + "*")
        for seed in seeds:
            path = folder / ("seed" + str(seed)) / "metrics.json"
            m = json.loads(path.read_text())
            if m["seed"] != seed:
                raise ValueError("Seed mismatch: " + str(path))
            expected_iteration = 95720 if pilot else 299200
            if m["evaluation_settings"]["final_iteration"] != expected_iteration:
                raise ValueError("Final iteration mismatch: " + str(path))
            rows.append({group: exp, "seed": seed, **m["metrics"]})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--runs", type=Path)
    p.add_argument("--pilot-runs", type=Path)
    p.add_argument("--threshold-csv", type=Path)
    p.add_argument("--nms-csv", type=Path)
    args = p.parse_args()
    main_rows = run_rows(args.runs) if args.runs else read(args.results / "confirmatory_seeds.csv")
    aggregate_main(main_rows)
    print("Table 10 (threshold):")
    sensitivity(read(args.threshold_csv or args.results / "all_threshold_results.csv"), ["threshold_value"])
    print("Table 11 (NMS):")
    sensitivity(read(args.nms_csv or args.results / "all_nms_results.csv"), ["nms_iou_threshold","nms_pre_max_size","nms_post_max_size"])
    print("Tables 12 and 13 (pilot mean, SD and moderate seed results):")
    rows = run_rows(args.pilot_runs, pilot=True) if args.pilot_runs else read(args.results / "pilot_seeds.csv")
    for c in ("C0","C1","C2","C3"):
        values = [collect(rows, "candidate", c, "AP_R40_" + m) for m in METRICS]
        assert all(set(v) == {0,1} for v in values)
        print(c, " | ".join(stats(list(v.values())) for v in values), " | moderate:", *(values[1][s] for s in (0,1)))


if __name__ == "__main__":
    main()
