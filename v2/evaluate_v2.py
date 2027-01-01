"""Frozen evaluator entry point. Candidate programs are data and cannot call this CLI."""
import argparse
import itertools
import math
import platform
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from integrity import PROTOCOL, SELECTED, V1, atomic, digest, encoded, file_hash, read, verify

sys.path.insert(1, str(V1))
import mujoco
import numpy as np
import scipy

from controller import Controller
from dsl import compile_rules
from model import NOMINAL, Robot
from policy import validate_params
from simulation import run as run_v1
from trial import metrics_score, simulate

ARMS = ("fixed", "cem", "hl", "hl_cem")


def environment():
    return dict(mujoco=mujoco.__version__, numpy=np.__version__, scipy=scipy.__version__,
                python=platform.python_version())


def initial(seed, protocol):
    jitter = np.asarray(protocol["initial"]["uniform_abs_bounds"])
    rng = np.random.Generator(np.random.PCG64(seed))
    roll, pitch, vx, vy = rng.uniform(-jitter, jitter)
    return dict(rpy_deg=[math.degrees(roll), math.degrees(pitch), 0.],
                velocity=[float(vx), float(vy), 0., 0., 0., 0.])


def ensure_distinct(states, tolerance):
    numbers = [np.r_[np.radians(s["rpy_deg"]), s["velocity"]] for s in states]
    if any(np.allclose(a, b, rtol=0, atol=tolerance) for a, b in itertools.combinations(numbers, 2)):
        raise ValueError("numerically duplicated initial states")


def case(case_id, state, command, mu, push, start, duration):
    return dict(id=case_id, initial=state, command_mps=command, friction=mu,
                push_y_n=push, push_start_step=start, push_duration_steps=duration)


def trials(protocol):
    cfg = protocol["training"]
    states = [initial(seed, protocol) for seed in cfg["seeds"]]
    ensure_distinct(states, protocol["initial"]["dedup_abs_tol"])
    return [case(f"T{i+1}-y{push:+03}", state, cfg["command_mps"], cfg["friction"],
                 push, cfg["start_step"], cfg["duration_steps"])
            for i, state in enumerate(states) for push in cfg["push_y_n"]]


def blind_trials(protocol, secret):
    cfg = protocol["holdout_contract"]
    if (list(secret) != ["seeds"] or len(secret["seeds"]) != cfg["initial_count"]
            or any(type(seed) is not int for seed in secret["seeds"])):
        raise ValueError("private seed manifest schema mismatch")
    states = [initial(seed, protocol) for seed in secret["seeds"]]
    train = [initial(seed, protocol) for seed in protocol["training"]["seeds"]]
    ensure_distinct(train+states, protocol["initial"]["dedup_abs_tol"])
    main, extra = [], []
    for mu, push, (i, state) in itertools.product(cfg["friction"], cfg["push_y_n"], enumerate(states, 1)):
        main.append(case(f"M{mu:.2f}-y{push:+03}-s{i}", state, cfg["command_mps"],
                         mu, push, cfg["start_step"], cfg["duration_steps"]))
    for speed, (i, state) in itertools.product(cfg["extra_command_mps"], enumerate(states, 1)):
        extra.append(case(f"X{speed:.2f}-s{i}", state, speed, cfg["extra_friction"],
                          cfg["extra_push_y_n"], cfg["start_step"], cfg["duration_steps"]))
    if len(main) != 27 or len(extra) != 6:
        raise ValueError("expected 27 main episodes and 6 speed extrapolations")
    return main + extra


def validate_candidate(obj):
    if type(obj) is not dict or obj.keys() != {"source", "params"}:
        raise ValueError("candidate must contain exactly source and params")
    compile_rules(obj["source"])
    validate_params(obj["params"])
    return obj


def identity(obj):
    return digest(encoded(obj))


def aggregate(rows):
    scores = [row["metrics"]["score"] for row in rows]
    return dict(successes=sum(row["metrics"]["success"] for row in rows),
                falls=sum(row["metrics"]["fell"] for row in rows),
                invalid=sum(row["metrics"]["invalid"] for row in rows),
                episodes=len(rows), steps=sum(row["metrics"]["steps"] for row in rows),
                episode_wall_s=sum(row["metrics"]["episode_wall_s"] for row in rows),
                score=.55*min(scores)+.45*sum(scores)/len(scores))


def evaluate_one(job):
    label, scenario, candidate, protocol, out = job
    path = out / f"{label}__{scenario['id']}.npz"
    started = monotonic()
    try:
        metrics = simulate(scenario, candidate["source"], candidate["params"], protocol, path)
    except Exception as exc:
        reason = f"episode_exception: {type(exc).__name__}: {exc}"
        metrics = dict(success=False, invalid=True, fell=False, primary_failure=reason,
                       failure_time_s=None, failures=[reason], survived_s=0., steps=0,
                       forward_m=0., lateral_m=0., max_abs_y_m=0., alternations=0,
                       slip_mps=None, max_segment_slip_m=None, vx_rmse_mps=None,
                       recovery_s=None, verified_contacts=0, pushed_steps=0,
                       episode_wall_s=monotonic()-started)
        metrics["score_parts"] = metrics_score(metrics, scenario, protocol)
        metrics["score"] = sum(metrics["score_parts"].values())
        return label, dict(scenario=scenario, metrics=metrics, trace=None, trace_sha256=None)
    return label, dict(scenario=scenario, metrics=metrics, trace=path.name, trace_sha256=file_hash(path))


def evaluate(jobs, workers):
    result = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for label, row in pool.map(evaluate_one, jobs, chunksize=1):
            result[label].append(row)
    return result


def train_job(a, protocol):
    started = monotonic()
    candidate = validate_candidate(read(a.candidate))
    a.output.mkdir(exist_ok=False)
    jobs = [("train", scenario, candidate, protocol, a.output) for scenario in trials(protocol)]
    rows = evaluate(jobs, a.workers)["train"]
    atomic(a.output / "result.json", dict(candidate=identity(candidate), mode="train",
           lock=a.lock_sha, rows=rows, aggregate=aggregate(rows), evaluation_wall_s=monotonic()-started))


def nominal_job(a, protocol):
    """Compare published results through V1 and exact fixed under V2 instrumentation."""
    a.output.mkdir(exist_ok=False)
    selected = read(SELECTED)
    params = selected["params"]
    robot = Robot()
    native, _ = run_v1(robot, Controller(robot, params), NOMINAL)
    scenario = case("nominal", NOMINAL, .30, 1., 0, 2000, 50)
    candidate = dict(source="", params=params)
    _, v2 = evaluate_one(("fixed", scenario, candidate, protocol, a.output))
    published = next(row for row in selected["metrics"] if row["initial"]["name"] == "nominal")
    v2_forward = v2["metrics"]["forward_m"]
    errors = dict(v1_forward=abs(native["forward_m"]-published["forward_m"]),
                  v2_forward=abs(native["forward_m"]-v2_forward),
                  v1_lateral=abs(native["lateral_m"]-published["lateral_m"]),
                  v2_lateral=abs(native["lateral_m"]-v2["metrics"]["lateral_m"]))
    agrees = (all(error <= 1e-8 for error in errors.values()) and not native["fell"]
              and not v2["metrics"]["fell"] and v2["metrics"]["steps"] == 5000)
    atomic(a.output / "result.json", dict(published=published, native=native, fixed_v2=v2,
                                         absolute_errors=errors, matches=agrees, lock=a.lock_sha))
    if not agrees:
        raise RuntimeError(f"nominal V1 reproduction mismatch: {errors}")


def compare(rows_a, rows_b):
    report = {}
    for a, b in zip(rows_a, rows_b, strict=True):
        if a["scenario"]["id"] != b["scenario"]["id"]:
            raise ValueError("unpaired trial ordering")
        left, right = a["metrics"], b["metrics"]
        ka, kb = [(m["success"], not m["fell"] and not m["invalid"]) for m in (left, right)]
        delta = left["score"]-right["score"]
        result = (0 if ka == kb and abs(delta) <= 1e-9 else
                  (1 if (*ka, left["score"]) > (*kb, right["score"]) else -1))
        report[a["scenario"]["id"]] = dict(outcome=result, score_delta=delta,
                                          left_failures=left["failures"], right_failures=right["failures"])
    return dict(wins=sum(x["outcome"] == 1 for x in report.values()),
                losses=sum(x["outcome"] == -1 for x in report.values()),
                ties=sum(x["outcome"] == 0 for x in report.values()), cases=report)


def holdout_job(a, protocol, lock):
    started = monotonic()
    if file_hash(a.private) != lock["holdout_private_sha256"]:
        raise ValueError("holdout manifest digest mismatch")
    frozen = read(a.frozen)
    if frozen["lock"] != a.lock_sha or frozen["arms"].keys() != set(ARMS):
        raise ValueError("frozen cohort or evaluator identity mismatch")
    selected = read(SELECTED)["params"]
    for arm in ARMS:
        ref = frozen["arms"][arm]
        validate_candidate(ref["candidate"])
        if identity(ref["candidate"]) != ref["identity"]:
            raise ValueError(f"frozen candidate digest mismatch: {arm}")
        if arm in ("fixed", "cem") and ref["candidate"]["source"]:
            raise ValueError(f"V1 source changed: {arm}")
        if arm in ("fixed", "hl") and ref["candidate"]["params"] != selected:
            raise ValueError(f"V1 parameters changed: {arm}")
    cases = blind_trials(protocol, read(a.private))
    a.output.mkdir(exist_ok=False)
    atomic(a.output/"started.json", dict(lock=a.lock_sha, freeze_sha256=file_hash(a.frozen),
                                          holdout_private_sha256=file_hash(a.private), expected=132))
    jobs = [(arm, scenario, frozen["arms"][arm]["candidate"], protocol, a.output)
            for arm in ARMS for scenario in cases]
    arms = evaluate(jobs, a.workers)
    reports = {arm: dict(rows=rows, aggregate=aggregate(rows), gates=gates(rows, protocol))
               for arm, rows in arms.items()}
    paired = {f"{left}_vs_{right}": compare(arms[left], arms[right])
              for left, right in itertools.combinations(ARMS, 2)}
    atomic(a.output/"result.json", dict(arms=reports, paired=paired,
           evaluation_wall_s=monotonic()-started, freeze_sha256=file_hash(a.frozen), lock=a.lock_sha))


def gates(rows, protocol):
    cfg = protocol["holdout_contract"]
    cells, speed = defaultdict(int), defaultdict(int)
    for row in rows:
        c, m = row["scenario"], row["metrics"]
        group, key = ((cells, f"{c['friction']:.2f}/{c['push_y_n']:+d}") if c["id"][0] == "M"
                      else (speed, f"{c['command_mps']:.2f}"))
        group[key] += m["success"]
    main = sum(cells.values())
    main_pass = main >= cfg["main_required"] and min(cells.values()) >= cfg["cell_required"]
    speed_pass = min(speed.values()) >= cfg["extra_required_per_speed"]
    return dict(main=main, cells=cells, extra=speed, main_pass=main_pass,
                speed_pass=speed_pass, full_pass=main_pass and speed_pass)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock-sha", required=True)
    ap.add_argument("--workers", type=int, default=9, choices=range(1, 21))
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("train", "holdout", "nominal"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--output", type=Path, required=True)
        if mode == "train":
            cmd.add_argument("--candidate", type=Path, required=True)
        if mode == "holdout":
            cmd.add_argument("--frozen", type=Path, required=True)
            cmd.add_argument("--private", type=Path, required=True)
    a = ap.parse_args()
    lock = verify(a.lock_sha)
    protocol = read(PROTOCOL)
    if environment() != protocol["runtime"]:
        raise RuntimeError(f"runtime mismatch: {environment()}")
    if a.mode == "train":
        train_job(a, protocol)
    elif a.mode == "holdout":
        holdout_job(a, protocol, lock)
    else:
        nominal_job(a, protocol)


if __name__ == "__main__":
    main()
