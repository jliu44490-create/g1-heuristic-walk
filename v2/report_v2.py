"""Verify and export the completed run, without calling the simulator."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

from integrity import PROTOCOL, atomic, digest, encoded, file_hash, read, verify

METRICS = ("success", "fell", "invalid", "survived_s", "steps", "forward_m", "lateral_m",
           "max_abs_y_m", "alternations", "slip_mps", "max_segment_slip_m", "vx_rmse_mps", "recovery_s",
           "failure_time_s", "primary_failure", "verified_contacts", "friction_obs_min", "friction_obs_max",
           "pushed_steps", "score")


def measured(rows):
    metrics = [r["metrics"] for r in rows]
    aggregates = {}
    for key in ("survived_s", "forward_m", "max_abs_y_m", "alternations", "slip_mps",
                "max_segment_slip_m", "vx_rmse_mps", "recovery_s"):
        vals = [m[key] for m in metrics if m[key] is not None]
        aggregates[key] = dict(n=len(vals), mean=mean(vals) if vals else None,
                               max=max(vals) if vals else None, min=min(vals) if vals else None)
    return aggregates


def flatten(arm, row):
    case, m = row["scenario"], row["metrics"]
    return dict(arm=arm, scene=case["id"], command_mps=case["command_mps"],
                friction=case["friction"], push_y_n=case["push_y_n"],
                **{key: m.get(key) for key in METRICS}, failures=";".join(m["failures"]),
                result_decision_time_s=m["survived_s"] if m["failures"] else None,
                trace=row["trace"], trace_sha256=row["trace_sha256"])


def csv_file(path, rows):
    with path.open("x", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def trace_entries(result_path, rows, index, root, audit):
    for row in rows:
        if row["trace"] is None:
            continue
        path = result_path.parent/row["trace"]
        expected = row["trace_sha256"]
        if audit and file_hash(path) != expected:
            raise ValueError(f"trace digest mismatch: {path}")
        index[str(path.relative_to(root))] = dict(bytes=path.stat().st_size, sha256=expected)


def verify_episode(row, protocol):
    case, metrics = row["scenario"], row["metrics"]
    steps = metrics["steps"]
    start = case["push_start_step"]
    planned = max(0, min(steps-start, case["push_duration_steps"])) if case["push_y_n"] else 0
    if metrics["pushed_steps"] != planned:
        raise ValueError(f"push duration differs from schedule: {case['id']}")
    if metrics["verified_contacts"]:
        actual = (metrics["friction_obs_min"], metrics["friction_obs_max"])
        if any(abs(x-case["friction"]) > 1e-12 for x in actual):
            raise ValueError(f"physical friction differs from schedule: {case['id']}")
    if abs(metrics["survived_s"] - steps*protocol["physics"]["timestep_s"]) > 1e-8:
        raise ValueError(f"inconsistent elapsed time: {case['id']}")


def run(a):
    root = a.archive.resolve()
    train, holdout = root/"live", root/"holdout"
    freeze_path = train/"frozen.json"
    frozen = read(freeze_path)
    lock = verify(frozen["lock"])
    holdout_path = holdout/"result.json"
    result = read(holdout_path)
    started = read(holdout/"started.json")
    if (result["freeze_sha256"] != file_hash(freeze_path)
            or started["freeze_sha256"] != result["freeze_sha256"]
            or started["expected"] != 132 or result["lock"] != frozen["lock"]):
        raise ValueError("holdout does not match frozen candidates")
    if file_hash(root/"evaluator-private.json") != lock["holdout_private_sha256"]:
        raise ValueError("private registration digest mismatch")
    a.output.mkdir(parents=True, exist_ok=False)
    protocol = read(PROTOCOL)
    trajectories = {}
    summary = dict(evaluator_lock=frozen["lock"], freeze_sha256=file_hash(freeze_path),
                   holdout_sha256=file_hash(holdout_path), holdout_wall_s=result["evaluation_wall_s"],
                   generation_cost=frozen["generation_cost"], shared_baseline=frozen["shared_baseline"],
                   arms={}, paired={})
    flat, training = [], []
    snapshots = {}
    fpath = train/"fixed"/"evaluation"/"result.json"
    trace_entries(fpath, read(fpath)["rows"], trajectories, root, a.audit)
    for arm, selected in frozen["arms"].items():
        blind = result["arms"][arm]
        episodes = blind["rows"]
        if len(episodes) != 33 or len({x["scenario"]["id"] for x in episodes}) != 33:
            raise ValueError(f"holdout has missing/duplicate rows: {arm}")
        for row in episodes:
            verify_episode(row, protocol)
        trace_entries(holdout_path, episodes, trajectories, root, a.audit)
        flat.extend(flatten(arm, row) for row in episodes)
        rows = []
        snaps = {}
        for version in sorted((train/arm/"revisions").iterdir()):
            r = read(version/"record.json")
            rows.append(r)
            training.append(dict(arm=arm, revision=version.name, parent=r["parent"], origin=r["origin"],
                                 accepted=r["accepted"], reason=r["reason"], candidate=r["hashes"]["identity"],
                                 source_sha256=r["hashes"]["source_sha256"],
                                 params_sha256=r["hashes"]["params_sha256"], wall_s=r["wall_s"],
                                 **(r["aggregate"] or dict(successes=None, falls=None, invalid=None,
                                                          episodes=0, steps=0, episode_wall_s=0, score=None))))
            snapshot = read(version/"candidate.json")
            if (digest(encoded(snapshot)) != r["hashes"]["identity"]
                    or file_hash(version/"context.json") != r["proposal"]["input_sha256"]):
                raise ValueError(f"modified candidate or agent context: {version}")
            snap = dict(candidate=snapshot, record=r)
            if r["evaluation"]:
                path = train/r["evaluation"]
                evaluated = read(path)
                if evaluated["candidate"] != r["hashes"]["identity"]:
                    raise ValueError(f"evaluation identity mismatch: {version}")
                trace_entries(path, evaluated["rows"], trajectories, root, a.audit)
            snaps[version.name] = snap
        if digest(encoded(rows)) != selected["journal_sha256"]:
            raise ValueError(f"modified training journal: {arm}")
        snapshots[arm] = snaps
        summary["arms"][arm] = dict(training={k: val for k, val in selected.items() if k != "candidate"},
                                     holdout=blind["aggregate"], gates=blind["gates"], metrics=measured(episodes),
                                     failures=dict(Counter(reason for r in episodes for reason in r["metrics"]["failures"])))
        plan = train/arm/"cem_plan.json"
        if plan.exists():
            summary["arms"][arm]["pre_cem"] = read(plan)["initial"]
    for pair, data in result["paired"].items():
        summary["paired"][pair] = {k: v for k, v in data.items() if k != "cases"}
    nominal_path = root/"nominal"/"result.json"
    nominal = read(nominal_path)
    trace_entries(nominal_path, [nominal["fixed_v2"]], trajectories, root, a.audit)
    summary["nominal"] = dict(matches=nominal["matches"], absolute_errors=nominal["absolute_errors"],
                              published_forward_m=nominal["published"]["forward_m"],
                              fixed_v2_slip_mps=nominal["fixed_v2"]["metrics"]["slip_mps"])
    for receipt in root.glob("repeat-*/receipt.json"):
        repeat_path = receipt.parent/"evaluation"/"result.json"
        trace_entries(repeat_path, read(repeat_path)["rows"], trajectories, root, a.audit)
        summary.setdefault("rollback_replays", {})[receipt.parent.name] = read(receipt)
    summary["trace_count"] = len(trajectories)
    summary["trace_bytes"] = sum(e["bytes"] for e in trajectories.values())
    csv_file(a.output/"holdout.csv", flat)
    csv_file(a.output/"training.csv", training)
    atomic(a.output/"summary.json", summary)
    atomic(a.output/"trajectory_manifest.json", trajectories)
    atomic(a.output/"training_snapshots.json", snapshots)
    atomic(a.output/"paired.json", result["paired"])
    atomic(a.output/"frozen.json", frozen)
    atomic(a.output/"holdout_seeds.released.json", read(root/"evaluator-private.json"))
    print(a.output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--audit", action="store_true")
    run(ap.parse_args())
