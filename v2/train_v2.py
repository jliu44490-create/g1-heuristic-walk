"""Training-only Coding Agent handoff, selection journal, and CEM driver."""
import argparse
import fcntl
import json
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from difflib import unified_diff
from pathlib import Path
from time import monotonic

import numpy as np

from integrity import HERE, PROTOCOL, SELECTED, V1, atomic, digest, encoded, file_hash, read, verify

sys.path.insert(1, str(V1))
from controller import PARAMETERS
from dsl import compile_rules
from policy import validate_params

ARMS = ("fixed", "cem", "hl", "hl_cem")
TRAINING_ARMS = ARMS[1:]


def utc():
    return datetime.now(timezone.utc).isoformat()


def identity(candidate):
    return digest(encoded(candidate))


def keys(candidate):
    return dict(identity=identity(candidate), source_sha256=digest(candidate["source"].encode()),
                params_sha256=digest(encoded(candidate["params"])))


def evaluator(root, target, out, workers):
    meta = read(root/"run.json")
    subprocess.run([sys.executable, "-I", "-B", str(HERE/"evaluate_v2.py"),
                    "--lock-sha", meta["lock"], "--workers", str(workers), "train",
                    "--candidate", str(target.resolve()), "--output", str(out.resolve())],
                   check=True, timeout=240)
    result = read(out/"result.json")
    if result["candidate"] != identity(read(target)) or result["lock"] != meta["lock"]:
        raise ValueError("evaluator response does not match candidate and lock")
    return result


@contextmanager
def arm_lock(root, arm):
    with (root/arm/".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def init(a):
    verify(a.lock_sha)
    a.run.mkdir(parents=True, exist_ok=False)
    meta = dict(lock=a.lock_sha, started_utc=utc(), selected_sha256=file_hash(SELECTED),
                mode=a.mode, generation_cost="agent service cost and tokens unknown")
    atomic(a.run/"run.json", meta)
    for arm in ARMS:
        (a.run/arm/"revisions").mkdir(parents=True)
    fixed = dict(source="", params=read(SELECTED)["params"])
    atomic(a.run/"fixed"/"candidate.json", fixed)
    fixed_eval = evaluator(a.run, a.run/"fixed"/"candidate.json", a.run/"fixed"/"evaluation", a.workers)
    baseline = dict(**keys(fixed), revision="baseline", candidate=fixed, aggregate=fixed_eval["aggregate"],
                    evaluation="fixed/evaluation/result.json")
    for arm in ARMS:
        atomic(a.run/arm/"best.json", baseline)
        atomic(a.run/arm/"initial.json", baseline)
    print(json.dumps(baseline["aggregate"], ensure_ascii=False), flush=True)


def read_revisions(root, arm):
    return sorted((root/arm/"revisions").iterdir())


def best_state(root, arm, repair=True):
    current = read(root/arm/"initial.json")
    for revision in read_revisions(root, arm):
        path = revision/"record.json"
        if path.exists():
            record = read(path)
            if record["best_before"] != current["identity"]:
                raise ValueError(f"broken parent history: {revision}")
            if record["accepted"]:
                candidate = read(revision/"candidate.json")
                if keys(candidate) != record["hashes"]:
                    raise ValueError(f"candidate snapshot changed: {revision}")
                current = dict(**record["hashes"], revision=revision.name, candidate=candidate,
                               aggregate=record["aggregate"], evaluation=record["evaluation"])
    path = root/arm/"best.json"
    if not path.exists() or read(path) != current:
        if not repair:
            raise ValueError(f"best differs from committed history: {arm}")
        atomic(path, current)
    return current


def pending_path(root, arm):
    for path in read_revisions(root, arm):
        if not (path/"record.json").is_file():
            return path
    return None


def require_open(root):
    if (root/"frozen.json").exists():
        raise ValueError("this cohort froze; initialize a new run for training")
    return read(root/"run.json")


def compact(row):
    m = row["metrics"]
    excluded = {"landings", "episode_wall_s"}
    return dict(scenario=row["scenario"], metrics={k: v for k, v in m.items() if k not in excluded},
                trace=row["trace"], trace_sha256=row["trace_sha256"])


def context_value(root, arm):
    require_open(root)
    if arm == "hl_cem" and (root/arm/"cem_plan.json").exists():
        raise ValueError("the HL+CEM logic phase is closed")
    incumbent = best_state(root, arm)
    revisions = read_revisions(root, arm)
    result = read(root/incumbent["evaluation"])
    experience = []
    for path in revisions:
        log = path/"record.json"
        if log.exists():
            r = read(log)
            experience.append({k: r[k] for k in ("revision", "parent", "origin", "accepted", "reason",
                                                  "failures", "aggregate", "proposal", "evaluation")})
    return dict(interface_sha256=file_hash(HERE/"agent_interface.md"), lock=read(root/"run.json")["lock"],
                arm=arm, next_revision=f"{len(revisions)+1:03}", incumbent=incumbent,
                incumbent_rows=[compact(row) for row in result["rows"]],
                trace_directory=str((root/incumbent["evaluation"]).parent.resolve()),
                experience=experience, training_cases=len(result["rows"]),
                candidate_cap=read(PROTOCOL)["training"]["candidate_cap_per_learning_arm"])


def context_command(a):
    with arm_lock(a.run, a.arm):
        value = context_value(a.run, a.arm)
        if a.output.exists():
            raise FileExistsError(a.output)
        atomic(a.output, value)
        print(a.output)


def compare_trace(new_path, parent_path, new_rows, old_rows):
    output = {}
    parent = {r["scenario"]["id"]: r for r in old_rows}
    for row in new_rows:
        name = row["scenario"]["id"]
        other = parent[name]
        left, right = row["trace"], other["trace"]
        if not left or not right:
            output[name] = None
            continue
        with np.load(new_path/left, allow_pickle=False) as x, np.load(parent_path/right, allow_pickle=False) as y:
            n = min(len(x["ctrl"]), len(y["ctrl"]))
            if not n:
                output[name] = None
                continue
            xp, yp = x["ctrl"][:n], y["ctrl"][:n]
            a, b = x["target"][:n], y["target"][:n]
            changed = np.flatnonzero(np.max(np.abs(xp-yp), axis=1) > 1e-9)
            output[name] = dict(steps=n, first_changed_step=int(changed[0]) if len(changed) else None,
                                torque_rms_nm=float(np.sqrt(np.mean((xp-yp)**2))),
                                target_rms_rad=float(np.sqrt(np.mean((a-b)**2))),
                                root_xy_peak_m=float(np.max(np.linalg.norm(x["qpos"][:n, :2]-
                                                                           y["qpos"][:n, :2], axis=1))))
    return output


def ranking(summary):
    return summary["successes"], -summary["falls"], summary["score"]


def decision(metrics, parent):
    if metrics["invalid"]:
        return False, "invalid_episode"
    if metrics["falls"] > parent["falls"]:
        return False, "increased_falls"
    if ranking(metrics) <= ranking(parent):
        return False, "strict_training_improvement_absent"
    return True, "strict_training_improvement"


def evaluate_revision(root, arm, path, workers):
    if (path/"record.json").exists():
        raise ValueError("revision already committed")
    proposal = read(path/"proposal.json")
    cand = read(path/"candidate.json")
    incumbent = best_state(root, arm)
    if proposal["parent_identity"] != incumbent["identity"]:
        raise ValueError("proposal is stale")
    start = monotonic()
    output = path/"evaluation"
    accepted = False
    aggregate = None
    evaluation = None
    evaluator_started = False
    failures, deltas = [], {}
    try:
        compile_rules(cand["source"])
        validate_params(cand["params"])
        if arm == "hl" and cand["params"] != read(SELECTED)["params"]:
            raise ValueError("HL-only parameters must stay fixed")
        if arm == "cem" and cand["source"]:
            raise ValueError("CEM-only source must stay V1")
        if proposal["origin"].startswith("cem") and cand["source"] != read(root/arm/"cem_plan.json")["source"]:
            raise ValueError("CEM cannot edit source")
        evaluator_started = True
        if (output/"result.json").exists():
            rows = read(output/"result.json")
            if rows["candidate"] != identity(cand) or rows["lock"] != read(root/"run.json")["lock"]:
                raise ValueError("orphan evaluator result identity mismatch")
        elif output.exists():
            raise ValueError("interrupted evaluation directory retained for audit")
        else:
            rows = evaluator(root, path/"candidate.json", output, workers)
        evaluation = str((output/"result.json").relative_to(root))
        aggregate = rows["aggregate"]
        failures = [dict(id=f"{arm}/{path.name}/{r['scenario']['id']}", reasons=r["metrics"]["failures"],
                         time_s=r["metrics"]["failure_time_s"])
                    for r in rows["rows"] if not r["metrics"]["success"]]
        parent_eval = root/incumbent["evaluation"]
        deltas = compare_trace(output, parent_eval.parent, rows["rows"], read(parent_eval)["rows"])
        accepted, reason = decision(aggregate, incumbent["aggregate"])
    except (ValueError, subprocess.SubprocessError) as exc:
        reason = f"{'evaluation_error' if evaluator_started else 'invalid_program'}: {exc}"
        failures.append(dict(id=f"{arm}/{path.name}/submission", reasons=[reason], time_s=None))
    record = dict(revision=path.name, parent=incumbent["revision"], parent_hashes=keys(incumbent["candidate"]),
                  hashes=keys(cand), best_before=incumbent["identity"],
                  best_after=identity(cand) if accepted else incumbent["identity"],
                  origin=proposal["origin"], proposal=proposal, accepted=accepted, reason=reason,
                  evaluation=evaluation, failures=failures, aggregate=aggregate, action_delta=deltas,
                  wall_s=monotonic()-start, completed_utc=utc())
    before_file = file_hash(root/arm/"best.json")
    atomic(path/"record.json", record)
    best_state(root, arm)
    after_file = file_hash(root/arm/"best.json")
    atomic(path/"selection_receipt.json", dict(best_before_file_sha256=before_file,
                  best_after_file_sha256=after_file, best_unchanged=before_file == after_file))
    print(json.dumps(dict(arm=arm, revision=path.name, accepted=accepted, reason=reason,
                          metrics=aggregate, candidate=record["hashes"]["identity"]), ensure_ascii=False),
          flush=True)
    return record


def create_revision(root, arm, cand, proposal, context, workers):
    incumbent = best_state(root, arm)
    current = read_revisions(root, arm)
    maximum = read(PROTOCOL)["training"]["candidate_cap_per_learning_arm"]
    if len(current) >= maximum:
        raise ValueError(f"candidate cap reached: {maximum}")
    if pending_path(root, arm):
        raise ValueError("unfinished generation exists; use resume")
    path = root/arm/"revisions"/f"{len(current)+1:03}"
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=root/arm) as hidden:
        stage = Path(hidden)/"revision"
        stage.mkdir()
        atomic(stage/"candidate.json", cand)
        atomic(stage/"parent.json", incumbent["candidate"])
        atomic(stage/"context.json", context)
        (stage/"source.dsl").write_text(cand["source"])
        (stage/"parent.dsl").write_text(incumbent["candidate"]["source"])
        lines = unified_diff(incumbent["candidate"]["source"].splitlines(keepends=True),
                             cand["source"].splitlines(keepends=True),
                             fromfile="parent.dsl", tofile="source.dsl")
        params_diff = unified_diff(encoded(incumbent["candidate"]["params"]).decode().splitlines(keepends=True),
                                   encoded(cand["params"]).decode().splitlines(keepends=True),
                                   fromfile="parent.params.json", tofile="params.json")
        (stage/"change.diff").write_text("".join(lines)+"".join(params_diff))
        atomic(stage/"proposal.json", dict(**proposal, parent_identity=incumbent["identity"],
                                          input_sha256=file_hash(stage/"context.json"), submitted_utc=utc()))
        stage.rename(path)
    return evaluate_revision(root, arm, path, workers)


def submit(a):
    with arm_lock(a.run, a.arm):
        run = require_open(a.run)
        context = read(a.context)
        current = context_value(a.run, a.arm)
        if context != current:
            raise ValueError("submission context is stale or modified")
        source = a.source.read_text()
        if len(source.encode()) > 65536:
            raise ValueError("submission transport size exceeds 64 KiB")
        if a.origin == "live-agent" and run["mode"] != "live":
            raise ValueError("offline runs cannot claim live-agent generation")
        if a.origin == "mirrored-live":
            if a.arm != "hl_cem" or not a.mirror:
                raise ValueError("mirror needs an HL revision")
            original = a.run/"hl"/"revisions"/a.mirror
            if (read(original/"record.json")["origin"] != "live-agent"
                    or (original/"source.dsl").read_text() != source):
                raise ValueError("mirror differs from live agent output")
        cand = dict(source=source, params=read(SELECTED)["params"])
        proposal = dict(origin=a.origin, rationale=a.rationale, prediction=a.prediction,
                        experience_use=a.experience_use, mirror=a.mirror)
        create_revision(a.run, a.arm, cand, proposal, context, a.workers)


def resume(a):
    with arm_lock(a.run, a.arm):
        require_open(a.run)
        path = pending_path(a.run, a.arm)
        if not path:
            raise ValueError("no pending generation")
        evaluate_revision(a.run, a.arm, path, a.workers)


def cem(a):
    with arm_lock(a.run, a.arm):
        require_open(a.run)
        arm = a.arm
        plan_path = a.run/arm/"cem_plan.json"
        cfg = read(PROTOCOL)["cem"]
        if not plan_path.exists():
            incumbent = best_state(a.run, arm)
            logic_seed = incumbent
            if a.logic_seed:
                if arm != "hl_cem" or a.logic_seed not in {p.name for p in read_revisions(a.run, arm)}:
                    raise ValueError("a CEM logic seed must be a recorded HL+CEM revision")
                path = a.run/arm/"revisions"/a.logic_seed
                row = read(path/"record.json")
                aggregate = row["aggregate"]
                candidate = read(path/"candidate.json")
                if (not candidate["source"] or not aggregate or aggregate["falls"] or aggregate["invalid"]
                        or aggregate["successes"] != aggregate["episodes"]):
                    raise ValueError("exploratory logic must pass every training scenario")
                logic_seed = dict(**row["hashes"], revision=a.logic_seed, candidate=candidate,
                                  aggregate=aggregate, evaluation=row["evaluation"])
            before_count = len(read_revisions(a.run, arm))
            cap = read(PROTOCOL)["training"]["candidate_cap_per_learning_arm"]
            cfg = dict(cfg, rounds=min(cfg["rounds"], (cap-before_count)//cfg["population"]))
            if not cfg["rounds"]:
                raise ValueError("no complete CEM population fits the registered arm cap")
            plan = dict(source=logic_seed["candidate"]["source"], started_utc=utc(), initial=logic_seed,
                        preserved_incumbent=incumbent, exploratory_revision=a.logic_seed,
                        initial_candidates=before_count, config=cfg)
            atomic(plan_path, plan)
        plan = read(plan_path)
        if pending_path(a.run, arm):
            raise ValueError("unfinished generation exists; use resume")
        cfg = plan["config"]
        names = tuple(PARAMETERS)
        _, low, high, spread = np.array(list(PARAMETERS.values())).T
        spread *= cfg["initial_std_scale"]
        mean = np.array([plan["initial"]["candidate"]["params"][name] for name in names])
        std = spread.copy()
        seed = cfg["cem_only_seed"] if arm == "cem" else cfg["hl_cem_seed"]
        rng = np.random.Generator(np.random.PCG64(seed))
        for turn in range(cfg["rounds"]):
            samples = np.clip(rng.normal(mean, std, (cfg["population"], len(names))), low, high)
            scored = []
            for i, trial in enumerate(samples):
                revision = f"{plan['initial_candidates'] + turn*len(samples) + i + 1:03}"
                path = a.run/arm/"revisions"/revision/"record.json"
                if path.exists():
                    row = read(path)
                else:
                    cand = dict(source=plan["source"], params=dict(zip(names, map(float, trial))))
                    proposal = dict(origin="cem-sample", rationale="Diagonal CEM draw from training elites.",
                                    prediction="Rank with nine training trials.", experience_use="prior CEM elites",
                                    round=turn, sample=i,
                                    exploratory_revision=plan.get("exploratory_revision"))
                    content = dict(seed=seed, mean=list(map(float, mean)), std=list(map(float, std)),
                                   logic_identity=plan["initial"]["identity"], round=turn, sample=i)
                    row = create_revision(a.run, arm, cand, proposal, content, a.workers)
                observed = row["aggregate"]
                fitness = ranking(observed) if observed and not observed["invalid"] else (-1, -10, -1e9)
                scored.append((fitness, i))
            order = sorted(scored, reverse=True)
            elite = samples[[i for _, i in order[:cfg["elite"]]]]
            m, s = cfg["mean_old_weight"], cfg["std_old_weight"]
            mean = m*mean + (1-m)*elite.mean(axis=0)
            std = np.maximum(cfg["floor_std_ratio"]*spread, s*std + (1-s)*elite.std(axis=0))


def repeat(a):
    with arm_lock(a.run, a.arm):
        require_open(a.run)
        path = a.run/a.arm/"revisions"/a.revision
        row = read(path/"record.json")
        if row["accepted"] or not row["evaluation"]:
            raise ValueError("requires a rejected, actually evaluated generation")
        before = file_hash(a.run/a.arm/"best.json")
        a.output.mkdir(exist_ok=False)
        result = evaluator(a.run, path/"candidate.json", a.output/"evaluation", a.workers)
        old = read(a.run/row["evaluation"])
        left, right = ([r["trace_sha256"] for r in x["rows"]] for x in (result, old))
        same_metrics = [compact(r) for r in result["rows"]] == [compact(r) for r in old["rows"]]
        after = file_hash(a.run/a.arm/"best.json")
        atomic(a.output/"receipt.json", dict(revision=str(path.relative_to(a.run)),
                 same_trajectory_hashes=left == right, same_deterministic_metrics=same_metrics,
                 best_sha256_before=before, best_sha256_after=after, best_unchanged=before == after,
                 repeat_episodes=len(result["rows"]), repeat_steps=result["aggregate"]["steps"],
                 repeat_cost_s=result["evaluation_wall_s"]))
        if before != after or not same_metrics:
            raise RuntimeError("rejected policy replay differs or changed best")


def freeze(a):
    with arm_lock(a.run, "cem"), arm_lock(a.run, "hl"), arm_lock(a.run, "hl_cem"):
        meta = require_open(a.run)
        verify(meta["lock"])
        arms = {}
        for arm in ARMS:
            if pending_path(a.run, arm):
                raise ValueError(f"unfinished generation in {arm}")
            state = best_state(a.run, arm)
            rows = [read(p/"record.json") for p in read_revisions(a.run, arm)]
            trials = [r["aggregate"] for r in rows if r["aggregate"] is not None]
            arms[arm] = dict(**state, attempts=len(rows), simulated_attempts=len(trials),
                             episodes=sum(r["episodes"] for r in trials), steps=sum(r["steps"] for r in trials),
                             learning_wall_s=sum(r["wall_s"] for r in rows),
                             episode_wall_s=sum(r["episode_wall_s"] for r in trials),
                             journal_sha256=digest(encoded(rows)), remaining_cap=24-len(rows))
        payload = dict(lock=meta["lock"], frozen_utc=utc(), arms=arms,
                       shared_baseline=read(a.run/"fixed"/"evaluation"/"result.json")["aggregate"],
                       generation_cost=meta["generation_cost"], mode=meta["mode"])
        atomic(a.run/"frozen.json", payload)
        print(file_hash(a.run/"frozen.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=9, choices=range(1, 21))
    sub = ap.add_subparsers(dest="action", required=True)
    commands = {name: sub.add_parser(name) for name in
                ("init", "context", "submit", "resume", "cem", "repeat-rejected", "freeze")}
    commands["init"].add_argument("--lock-sha", required=True)
    commands["init"].add_argument("--mode", choices=("live", "offline"), required=True)
    commands["cem"].add_argument("--logic-seed", help="fully successful recorded HL+CEM logic seed")
    for name in ("context", "submit", "resume", "cem", "repeat-rejected"):
        choices = {"context": ("hl", "hl_cem"), "submit": ("hl", "hl_cem"),
                   "cem": ("cem", "hl_cem")}.get(name, TRAINING_ARMS)
        commands[name].add_argument("--arm", required=True, choices=choices)
    for name in ("context", "repeat-rejected"):
        commands[name].add_argument("--output", required=True, type=Path)
    cmd = commands["submit"]
    cmd.add_argument("--source", required=True, type=Path)
    cmd.add_argument("--context", required=True, type=Path)
    cmd.add_argument("--origin", required=True, choices=("live-agent", "mirrored-live", "offline-replay", "negative-test"))
    cmd.add_argument("--rationale", required=True)
    cmd.add_argument("--prediction", required=True)
    cmd.add_argument("--experience-use", required=True)
    cmd.add_argument("--mirror")
    commands["repeat-rejected"].add_argument("--revision", required=True)
    a = ap.parse_args()
    a.run = a.run.resolve()
    dispatch = dict(init=init, submit=submit, resume=resume, cem=cem, freeze=freeze,
                    context=context_command, **{"repeat-rejected": repeat})
    dispatch[a.action](a)


if __name__ == "__main__":
    main()
