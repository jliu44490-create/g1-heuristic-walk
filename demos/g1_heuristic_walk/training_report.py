"""Summarize the two recorded CEM runs and plot the local objective."""
import csv
import json
import os
from collections import Counter
from tempfile import TemporaryDirectory

from evaluate import check
from model import HERE
from simulation import write_json

RUNS = ("cem_80419", "cem_60481")


def reasons(m):
    if m["fell"]:
        yield m["fall_reason"]
    if m["forward_m"] < 1.:
        yield "forward below 1 m"
    if m["alternating_steps"] < 6:
        yield "fewer than six alternating steps"
    if (m["slip_speed_mps"] > .075 or m["max_stance_slip_m"] > .075
            or m["support_slip_m"] > .45*m["forward_m"]):
        yield "support slip above comparison limits"


def report():
    run_info = {}
    for name in RUNS:
        path = HERE/"artifacts"/name
        with (path/"curve.csv").open() as rows:
            curve = list(csv.DictReader(rows))
        with (path/"candidates.jsonl").open() as rows:
            candidates = [json.loads(row) for row in rows]
        meta = json.loads((path/"run.json").read_text())
        assert len(candidates) == meta["rounds"] * meta["population"]
        assert len(curve) == meta["rounds"]
        rounds = []
        for i, values in enumerate(curve):
            trials = [m for row in candidates if row["round"] == i for m in row["metrics"]]
            failures = Counter(reason for m in trials for reason in reasons(m))
            rounds.append(dict(
                round=i, trials=len(trials), criteria_passes=sum(check(m) for m in trials),
                criteria_failures=dict(failures), best_score=float(values["best_score"]),
                mean_score=float(values["mean_score"]), incumbent_score=float(values["incumbent_score"]),
                controller_sha256=meta["source"]["controller.py"]))
        run_info[name] = rounds
    write_json("artifacts/training_summary.json", run_info)

    with TemporaryDirectory(dir=HERE) as config:
        os.environ["MPLCONFIGDIR"] = config
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9.2, 4.3), layout="constrained")
        first = 0
        for run, color in zip(RUNS, ("#246789", "#187955")):
            rounds = run_info[run]
            steps = range(first+1, first+len(rounds)+1)
            ax.plot(steps, [r["incumbent_score"] for r in rounds], color=color,
                    marker="o", label=f"{run} best so far")
            ax.plot(steps, [r["mean_score"] for r in rounds], color=color,
                    linestyle="--", label=f"{run} population mean")
            first += len(rounds)
        ax.axvline(len(run_info[RUNS[0]])+.5, color=".6", linewidth=1)
        ax.set(xlabel="CEM round (two controller revisions)", ylabel="Local custom objective",
               title="Unitree G1 heuristic gait on three training initial states")
        ax.grid(alpha=.22)
        ax.legend(loc="lower right")
        fig.savefig(HERE/"artifacts"/"learning_curve.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    report()
