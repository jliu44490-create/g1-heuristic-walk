"""Make the silent G1 V2 films from the frozen Item 8 archive."""
import argparse
import csv
import math
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from integrity import HERE, encoded, file_hash, read, verify
from replay_v2 import SavedStateRenderer, np


WIDTH, HEIGHT, FPS = 1920, 1080, 25
CAMERA = dict(azimuth=130, elevation=-18, distance=2.42)
HOLDOUT_FILE = "g1-v2-holdout.mp4"
LEARNING_FILE = "g1-v2-learning.mp4"
MANIFEST_FILE = "demo-sources.json"
ARMS = {"fixed": "Fixed", "cem": "CEM-only", "hl": "Program-level HL", "hl_cem": "HL+CEM"}
SCENES = (
    ("M0.85-y+00-s1", "Reference", "All four pass at nominal friction without a push."),
    ("M0.65-y-30-s2", "Low friction", "CEM-only passes while the three V1 policies reach the tilt limit."),
    ("M0.85-y+30-s2", "Opposite push", "The three V1 policies pass while CEM-only reaches the tilt limit."),
)
REVISIONS = {"001": "T1-y+20", "002": "T1-y+20", "003": "T1-y+20",
             "008": "T1-y+20", "015": "T3-y+20", "016": "T3-y+20"}
PHASES = ("Simulation", "Feedback", "Agent rationale", "Code modification", "Evaluation", "Selection")
FAILURE = {"torso_tilt": "torso tilt", "incomplete_duration": "early stop", "distance": "distance",
           "slip": "slip", "side_drift": "side drift"}

BG = "#0e1927"
CARD = "#162638"
LINE = "#30465b"
WHITE = "#f5f8fc"
MUTED = "#b8c9db"
TEAL = "#78e3d3"
GOLD = "#ffce80"
CODE = "#0a1420"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-9)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass
class Trace:
    path: str
    sha256: str
    scenario: dict
    metrics: dict
    qpos: np.ndarray
    qvel: np.ndarray
    times: np.ndarray
    wrench: np.ndarray
    force: np.ndarray
    slip: np.ndarray
    dt: float

    @property
    def steps(self):
        return self.metrics["steps"]

    def frame_index(self, tick):
        return min(round(tick / FPS / self.dt), self.steps)

    def source(self):
        fields = ("steps", "forward_m", "lateral_m", "fell", "success", "invalid", "survived_s",
                  "score", "alternations", "max_abs_y_m", "vx_rmse_mps", "slip_mps", "failures",
                  "failure_time_s", "actual_push_range_steps")
        return {"path": self.path, "sha256": self.sha256, "archive_time_s": [0, self.steps * self.dt],
                "scenario": self.scenario, "episode_metrics": {key: self.metrics[key] for key in fields},
                "terminal_world_vx_mps": float(self.qvel[-1, 0])}


def training_dir(revision):
    return Path("live/fixed") if revision == "fixed" else Path("live/hl/revisions") / revision


class Evidence:
    def __init__(self, archive):
        self.archive = archive
        self.files = {}
        self.frozen = read(HERE / "evidence/frozen.json")
        self.summary = read(HERE / "evidence/summary.json")
        self.manifest = read(HERE / "evidence/trajectory_manifest.json")
        self.snapshots = read(HERE / "evidence/training_snapshots.json")["hl"]
        self.training_csv = {r["revision"]: r for r in read_csv(HERE / "evidence/training.csv")
                             if r["arm"] == "hl"}
        self.holdout_csv = {(r["arm"], r["scene"]): r for r in read_csv(HERE / "evidence/holdout.csv")}
        verify(self.frozen["lock"])
        require(self.remember("live/frozen.json") == self.summary["freeze_sha256"]
                == file_hash(HERE / "evidence/frozen.json"), "Frozen policies differ from Item 8 evidence")
        require(self.remember("holdout/result.json") == self.summary["holdout_sha256"],
                "Holdout result differs from Item 8 evidence")
        self.holdout = read(archive / "holdout/result.json")
        require(self.holdout["freeze_sha256"] == self.summary["freeze_sha256"], "Wrong holdout freeze")
        for arm in ARMS:
            rows = self.holdout["arms"][arm]
            frozen_summary = self.summary["arms"][arm]
            require(rows["aggregate"] == frozen_summary["holdout"] and rows["gates"] == frozen_summary["gates"]
                    and len(rows["rows"]) == 33 and not rows["gates"]["full_pass"], f"Wrong full sample for {arm}")
        require(all(self.frozen["arms"][arm]["identity"] == self.frozen["arms"]["fixed"]["identity"]
                    for arm in ("hl", "hl_cem")), "An HL arm did not retain Fixed")

    def remember(self, relative):
        name = str(relative)
        if name not in self.files:
            path = self.archive / name
            if not path.is_file():
                raise FileNotFoundError(f"Required Item 8 archive file missing: {name}")
            self.files[name] = file_hash(path)
        return self.files[name]

    def json(self, relative):
        self.remember(relative)
        return read(self.archive / relative)

    def trace(self, directory, row):
        relative = str(directory / row["trace"])
        sha = self.remember(relative)
        expected = self.manifest[relative]
        path = self.archive / relative
        require(sha == row["trace_sha256"] == expected["sha256"] and path.stat().st_size == expected["bytes"],
                f"Trace hash or size differs: {relative}")
        with np.load(path, allow_pickle=False) as source:
            qpos, qvel, times, wrench, force, slip = (source[key] for key in
                ("qpos", "qvel", "time", "pelvis_wrench", "foot_force", "foot_slip"))
            dt, command, friction = (float(source[key]) for key in ("dt", "command", "friction"))
        scenario, metrics = row["scenario"], row["metrics"]
        steps = metrics["steps"]
        require(dt == .002 and command == scenario["command_mps"] and friction == scenario["friction"]
                and times.shape == (steps+1,) and len(qpos) == len(qvel) == steps+1
                and len(force) == len(slip) == len(wrench) == steps
                and np.allclose(times, np.arange(steps+1)*dt, atol=1e-9, rtol=0)
                and np.isfinite(qpos).all() and np.isfinite(qvel).all() and not metrics["invalid"],
                f"Trace time, scenario or state mismatch: {relative}")
        push = np.zeros_like(wrench)
        start = scenario["push_start_step"]
        push[start:start+scenario["push_duration_steps"], 1] = scenario["push_y_n"]
        require(np.array_equal(push, wrench), f"Unexpected pelvis wrench: {relative}")
        x, y = qpos[-1, :2] - qpos[0, :2]
        require(close(x, metrics["forward_m"]) and close(y, metrics["lateral_m"])
                and close(times[-1], metrics["survived_s"])
                and sum(landing["alternating"] for landing in metrics["landings"]) == metrics["alternations"]
                and (not metrics["fell"] or close(times[-1], metrics["failure_time_s"]))
                and close(sum(metrics["score_parts"].values()), metrics["score"]),
                f"Episode metrics differ: {relative}")
        return Trace(relative, sha, scenario, metrics, qpos, qvel, times, wrench, force, slip, dt)

    def compare(self, scene):
        traces = {}
        for arm in ARMS:
            row = next(r for r in self.holdout["arms"][arm]["rows"] if r["scenario"]["id"] == scene)
            csv_row = self.holdout_csv[arm, scene]
            for key in ("forward_m", "lateral_m", "score", "survived_s", "alternations", "steps", "slip_mps"):
                require(close(float(csv_row[key]), row["metrics"][key]), f"Holdout CSV mismatch: {arm}/{scene}/{key}")
            for key in ("fell", "success", "invalid"):
                require(csv_row[key] == str(row["metrics"][key]), f"Holdout CSV mismatch: {arm}/{scene}/{key}")
            require(csv_row["trace_sha256"] == row["trace_sha256"], f"Holdout CSV hash mismatch: {arm}/{scene}")
            traces[arm] = self.trace(Path("holdout"), row)
        fixed = traces["fixed"]
        for arm, trace in traces.items():
            require(trace.scenario == fixed.scenario and np.array_equal(trace.qpos[0], fixed.qpos[0])
                    and np.array_equal(trace.qvel[0], fixed.qvel[0]), f"Unmatched start: {arm}/{scene}")
            if arm in ("hl", "hl_cem"):
                require(np.array_equal(trace.qpos, fixed.qpos) and np.array_equal(trace.qvel, fixed.qvel)
                        and all(trace.metrics[key] == fixed.metrics[key] for key in fixed.metrics
                                if key != "episode_wall_s"), f"Retained policies differ: {arm}/{scene}")
        return traces

    def evaluation(self, revision):
        directory = training_dir(revision)
        result = self.json(directory / "evaluation/result.json")
        if revision == "fixed":
            require(result["aggregate"] == self.frozen["shared_baseline"], "Baseline training aggregate differs")
        else:
            snapshot = self.snapshots[revision]["record"]
            require(result["aggregate"] == snapshot["aggregate"] and result["candidate"] == snapshot["hashes"]["identity"]
                    and result["lock"] == self.frozen["lock"] and result["mode"] == "train",
                    f"Frozen training record mismatch: {revision}")
        return result

    def training_trace(self, revision, case):
        result = self.evaluation(revision)
        row = next(r for r in result["rows"] if r["scenario"]["id"] == case)
        return self.trace(training_dir(revision) / "evaluation", row)

    def revision(self, revision):
        directory = training_dir(revision)
        context, proposal, record, receipt = (self.json(directory / name) for name in
            ("context.json", "proposal.json", "record.json", "selection_receipt.json"))
        csv_row = self.training_csv[revision]
        snapshot = self.snapshots[revision]["record"]
        aggregate = record["aggregate"]
        require(record == snapshot and record["proposal"] == proposal
                and proposal["input_sha256"] == self.files[str(directory / "context.json")]
                and context["arm"] == "hl" and context["next_revision"] == revision
                and context["incumbent"]["identity"] == self.frozen["arms"]["fixed"]["identity"]
                and proposal["origin"] == "live-agent" and proposal["mirror"] is None
                and proposal["parent_identity"] == context["incumbent"]["identity"]
                and record["parent"] == "baseline" and not record["accepted"] and receipt["best_unchanged"]
                and receipt["best_before_file_sha256"] == receipt["best_after_file_sha256"]
                and csv_row["reason"] == record["reason"] and csv_row["accepted"] == "False"
                and all(close(float(csv_row[key]), aggregate[key]) for key in ("score", "falls", "successes", "steps")),
                f"Context or selection record mismatch: {revision}")
        require(self.remember(directory / "source.dsl") == record["hashes"]["source_sha256"]
                and self.remember(directory / "parent.dsl") == record["parent_hashes"]["source_sha256"],
                f"Controller source mismatch: {revision}")
        diff_path = directory / "change.diff"
        self.remember(diff_path)
        diff = (self.archive / diff_path).read_text().splitlines()
        source = (self.archive / directory / "source.dsl").read_text().splitlines()
        require(diff[:3] == ["--- parent.dsl", "+++ source.dsl", f"@@ -0,0 +1,{len(source)} @@"]
                and diff[3:] == ["+" + line for line in source], f"Diff does not match source: {revision}")
        return record, diff


@dataclass
class Chapter:
    title: str
    feedback: str
    rule: str
    outcome: str
    next_step: str
    diff_range: tuple[int, int]
    feedback_sources: list
    followup_sources: list[str]


def learning_chapters(evidence, traces):
    def source(revision, case):
        return evidence.training_trace(revision, case)

    def citation(trace, *times):
        return {"trajectory": trace.source(), "diagnostic_times_s": times,
                "evaluation": str(Path(trace.path).with_name("result.json"))}

    def following(revision):
        path = str(training_dir(revision) / "proposal.json")
        evidence.remember(path)
        return path

    def sample(trace, seconds):
        return round(seconds / trace.dt)

    base_lane = source("fixed", "T1-y-20")
    better_lane = source("001", "T1-y-20")
    y0 = base_lane.qpos[sample(base_lane, 4.5), 1]
    y1 = base_lane.qpos[sample(base_lane, 8.4), 1]
    old_lane, new_lane = (t.metrics["max_abs_y_m"] for t in (base_lane, better_lane))
    v0, v1 = (traces["001"].qvel[sample(traces["001"], t), 0] for t in (8, 8.5))
    previous = traces["002"]
    index = sample(previous, 7.88)
    pitch_rate, peak_slip = previous.qvel[index, 4], max(previous.slip[index])
    base_plus = source("fixed", "T1-y+20")
    old_start = source("007", "T1-y+20")
    prev_reach = source("013", "T3-y+20")
    legacy_reach = source("010", "T3-y+20")
    for trace, times in ((prev_reach, (9.2, 9.45)), (traces["015"], (9.1, 9.4)), (traces["008"], (9.58,))):
        require(all(not trace.force[sample(trace, t)].any() for t in times), f"Unexpected load in {trace.path}")
    old_rmse, remap_rmse, heel_rmse = (t.metrics["vx_rmse_mps"] for t in
                                      (legacy_reach, traces["015"], traces["016"]))
    slip = traces["016"].metrics["slip_mps"]
    rejected_ast = evidence.json(training_dir("014") / "record.json")
    require(rejected_ast == evidence.snapshots["014"]["record"] and rejected_ast["aggregate"] is None,
            "HL 014 must be a pre-simulation rejection")
    return {
        "001": Chapter("Steer the unloaded swing foot",
                       f"Fixed / T1-y-20 drifted from +{y0:.3f} m at 4.50 s to +{y1:.3f} m at 8.40 s.",
                       "Estimate a lateral capture offset from filtered world Y velocity and position. Apply it in swing only with support on the opposite foot.",
                       f"T1-y-20 peak drift fell from {old_lane:.3f} to {new_lane:.3f} m, but T1-y+20 tipped.",
                       "002 used the late forward surge in T1-y+20 to design a speed governor.",
                       (12, 16), [citation(base_lane, 4.5, 8.4), citation(better_lane)], [following("002")]),
        "002": Chapter("Limit sustained forward overspeed",
                       f"001 / T1-y+20 reached {v0:.2f} m/s at 8.00 s and {v1:.2f} m/s at 8.50 s, then tipped at 9.802 s.",
                       "Keep 001’s lateral correction. Detect overspeed with filtered +X velocity, then reduce drive and steering with a slower release.",
                       "T1-y+20 tipped 0.046 s earlier than in 001.",
                       "003 used the slip and pitch rise before the governor engaged to change the landing rule.",
                       (7, 13), [citation(traces["001"], 8, 8.5, 9.802)], [following("003")]),
        "003": Chapter("Change foot placement on descent",
                       f"001 and 002 / T1-y+20 reached {peak_slip:.3f} m/s peak foot slip and {pitch_rate:.3f} rad/s pitch rate at 7.88 s.",
                       "Gate lateral steering on persistent lane error and support. Reach forward with the unloaded descending foot when the body pitches forward.",
                       "Eight of nine cases tripped the fall rule.",
                       "004 used 003’s surges, including T3-y+00, to drop the sagittal changes and test outside-foot steering.",
                       (21, 25), [citation(traces["001"], 7.88), citation(previous, 7.88), citation(base_plus, 7.88),
                                  citation(source("003", "T3-y+00"), 7.7, 8.5)], [following("004")]),
        "008": Chapter("Meter the transition out of stance",
                       f"007 / T1-y+20 went {old_start.metrics['forward_m']:.3f} m with {old_start.metrics['vx_rmse_mps']:.3f} m/s speed RMSE after a quiet start.",
                       "Latch a walking reference after stable two-foot support. Cap the speed increase through crouch, then apply a lower steady reference.",
                       "All nine passed. T1-y+20 still had a late surge and no foot load at 9.58 s.",
                       "009 used the low support in 008 to test gait-phase timing during the exchange.",
                       (10, 17), [citation(old_start), citation(traces["008"], 8.86, 9.58)], [following("009")]),
        "015": Chapter("Fit a late reach inside the code limit",
                       "013 / T3-y+20 had both feet unloaded at 9.20 and 9.45 s. Proposal 014 exceeded the syntax-tree limit by six nodes.",
                       "Use a clipped speed error in place of a second speed check. Fold the constant window factor into the hip gain.",
                       f"T3-y+20 speed RMSE fell from {old_rmse:.4f} m/s in 010 to {remap_rmse:.4f} m/s.",
                       "016 used 015’s remaining unloaded samples at 9.10 and 9.40 s to change foot orientation.",
                       (33, 37), [citation(prev_reach, 9.2, 9.45), citation(legacy_reach),
                                  citation(traces["015"], 9.1, 9.4),
                                  {"code_and_submission": [following("014"), str(training_dir("014") / "record.json")]}],
                       [following("016")]),
        "016": Chapter("Try a heel-first landing",
                       "015 / T3-y+20 still had zero load on both feet at 9.10 and 9.40 s despite better speed tracking.",
                       "Pair the reach with toe lift during unloaded descent. The proposal aimed for heel-first contact and release once the foot loaded.",
                       f"Speed RMSE reached {heel_rmse:.4f} m/s. Slip rose to {slip:.4f} m/s, above the 0.080 m/s limit.",
                       "016 was the last program submission. The freeze kept the V1 incumbent.",
                       (33, 38), [citation(traces["015"], 9.1, 9.4)], ["live/frozen.json"]),
    }


@lru_cache
def font(size, family):
    names = {"body": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf", "mono": "DejaVuSansMono.ttf"}
    return ImageFont.truetype(names[family], size)


class Slide:
    def __init__(self):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, value, size, color=WHITE, family="body", anchor="lt"):
        self.draw.text((x, y), value, font=font(size, family), fill=color, anchor=anchor)

    def paragraph(self, x, y, value, size, width, max_lines, color=MUTED, family="body"):
        lines = []
        line = ""
        for word in value.split():
            test = f"{line} {word}".strip()
            if line and self.draw.textlength(test, font=font(size, family)) > width:
                lines.append(line)
                line = word
            else:
                line = test
        lines.append(line)
        require(len(lines) <= max_lines, f"Caption exceeds {max_lines} lines: {value}")
        for i, line in enumerate(lines):
            require(self.draw.textlength(line, font=font(size, family)) <= width, f"Overwide text: {line}")
            self.text(x, y + i * (size+9), line, size, color, family)

    def box(self, x, y, w, h, fill=CARD, outline=LINE, radius=17):
        self.draw.rounded_rectangle((x, y, x+w, y+h), radius, fill=fill, outline=outline, width=2)

    def kicker(self, x, y, value):
        self.text(x, y, value, 22, TEAL, "bold")

    def footer(self, value):
        self.draw.line((56, 1035, 1864, 1035), fill=LINE, width=2)
        self.text(56, 1050, value, 20, MUTED)

    def picture(self, picture, x, y, w, h):
        self.image.paste(picture.resize((w, h), Image.Resampling.LANCZOS), (x, y))


class Motion:
    def __init__(self, renderer, trace):
        self.renderer = renderer
        self.trace = trace
        self.index = -1
        self.picture = None

    def frame(self, tick):
        trace = self.trace
        index = trace.frame_index(tick)
        if index != self.index:
            self.picture = Image.fromarray(self.renderer.frame(trace.qpos[index], trace.qvel[index], trace.times[index]))
            self.index = index
        return self.picture


def timeline(slide, x, y, width, seconds, trace, terminal_marks=()):
    slide.draw.rounded_rectangle((x, y, x+width, y+8), 4, fill=LINE)
    head = x + round(width * seconds / 10)
    if head > x:
        slide.draw.rounded_rectangle((x, y, head, y+8), 4, fill=TEAL)
    active = trace.metrics["actual_push_range_steps"]
    if active:
        lo, hi = (x + round(width * step * trace.dt / 10) for step in active)
        slide.draw.rectangle((lo, y-4, hi, y+12), fill=GOLD)
    for terminal in terminal_marks:
        mark = x + round(width * terminal / 10)
        slide.draw.line((mark, y-4, mark, y+12), fill=WHITE, width=2)
    slide.draw.ellipse((head-6, y-2, head+6, y+10), fill=TEAL)


def push_caption(trace):
    settings = trace.scenario
    if not settings["push_y_n"]:
        return "No push (0 N)"
    start = settings["push_start_step"]
    stop = start + settings["push_duration_steps"]
    return f"{settings['push_y_n']:+d} N at pelvis, world Y, {start*trace.dt:.2f}–{stop*trace.dt:.2f} s"


def holdout_opening(picture):
    slide = Slide()
    slide.kicker(56, 79, "UNITREE G1   /   MUJOCO SIMULATION   /   V2")
    slide.text(56, 161, "Four approaches", 80, family="bold")
    slide.text(56, 257, "on frozen holdout", 80, family="bold")
    slide.paragraph(59, 404, "Watch four archived episodes for each scene, with a shared initial state, camera and simulation clock.", 34, 762, 3)
    slide.paragraph(59, 576, "Three selected scenes show a shared pass and two opposite outcomes under a push. The closing table uses all 132 episodes.", 30, 730, 4)
    slide.box(876, 166, 988, 636)
    slide.picture(picture, 896, 188, 948, 533)
    slide.kicker(898, 748, "ARCHIVED FIXED POLICY   /   M0.85-y+00-s1   /   5.000 s")
    slide.box(56, 849, 1808, 130)
    slide.text(82, 879, "Episode score appears at the end", 32, family="bold")
    slide.text(82, 932, "Speed is instantaneous world +X velocity. Replay holds the last saved state after an early stop.", 27, MUTED)
    slide.footer("Real archived physics states   /   2 ms integration   /   25 frames/s playback   /   No resets")
    return slide.image


def holdout_frame(traces, motions, scene, title, tick):
    slide = Slide()
    fixed = traces["fixed"]
    seconds = min(tick / FPS, 10)
    slide.kicker(56, 33, f"FROZEN HOLDOUT   /   {scene}")
    slide.text(56, 67, title, 55, family="bold")
    slide.text(56, 130, f"Target {fixed.scenario['command_mps']:.2f} m/s  /  "
               f"Friction {fixed.scenario['friction']:.2f}  /  {push_caption(fixed)}", 26, MUTED)
    slide.text(1864, 73, f"{seconds:06.3f} s", 51, TEAL, "mono", "rt")
    slide.text(1864, 132, "SHARED SIMULATION TIME", 20, MUTED, "bold", "rt")
    fixed_frame = motions["fixed"].frame(tick)
    cem_frame = motions["cem"].frame(tick)
    displayed = {"fixed": fixed_frame, "cem": cem_frame, "hl": fixed_frame, "hl_cem": fixed_frame}
    for arm, (x, y) in zip(ARMS, ((56, 174), (972, 174), (56, 584), (972, 584)), strict=True):
        trace = traces[arm]
        index = trace.frame_index(tick)
        metrics = trace.metrics
        final = index == trace.steps
        color = GOLD if final and not metrics["success"] else TEAL
        caption = ("FALL  /  FRAME HELD" if metrics["fell"] else "END  /  PASS" if metrics["success"]
                   else "END  /  FAIL") if final else ("V1 GAIT + TUNED PARAMETERS" if arm == "cem" else "V1 POLICY")
        slide.box(x, y, 892, 393)
        slide.text(x+16, y+14, ARMS[arm], 32, family="bold")
        slide.text(x+874, y+22, caption, 18, color if final else MUTED, "bold", "rt")
        slide.picture(displayed[arm], x+12, y+55, 560, 315)
        slide.text(x+594, y+58, f"{'FINAL' if final else 'LIVE'}   {trace.times[index]:06.3f} s", 22, color, "mono")
        landings = sum(s["alternating"] and round(s["t_s"] / trace.dt) < index for s in metrics["landings"])
        values = (
            ("Forward [m]", f"{trace.qpos[index, 0] - trace.qpos[0, 0]:+.3f}"),
            ("Lateral [m]", f"{trace.qpos[index, 1] - trace.qpos[0, 1]:+.3f}"),
            ("Speed +X [m/s]", f"{trace.qvel[index, 0]:+.3f}"),
            ("Steps [2 ms]", f"{index:,}"),
            ("Landings [alt.]", str(landings)),
            ("Fall [0/1]", str(int(final and metrics["fell"]))),
            ("Final score [pt]", f"{metrics['score']:+.2f}" if final else "pending"),
        )
        for row, (label, value) in enumerate(values):
            yy = y+99+row*39
            slide.text(x+594, yy, label, 21, MUTED)
            slide.text(x+875, yy-1, value, 23, color if row == 6 else WHITE, "mono", "rt")
    endings = sorted({trace.metrics["survived_s"] for trace in traces.values() if trace.metrics["fell"]})
    timeline(slide, 72, 1000, 1776, seconds, fixed, endings)
    slide.text(56, 1035, "0 s", 20, MUTED, "mono")
    slide.text(1864, 1035, "10 s", 20, MUTED, "mono", "rt")
    slide.text(960, 1034, "Amber: scheduled push  /  White tick: fall  /  No resets" if fixed.scenario["push_y_n"]
               else "Shared pelvis-follow camera  /  No push  /  No resets", 22, MUTED, anchor="mt")
    return slide.image


def holdout_closing(summary):
    slide = Slide()
    slide.kicker(56, 62, "FROZEN HOLDOUT   /   ALL 132 EPISODES")
    slide.text(56, 110, "HL did not outperform V1", 69, family="bold")
    slide.text(56, 211, "Program-level HL and HL+CEM retained V1, matching Fixed on all 33 paired cases.", 31, MUTED)
    slide.box(56, 293, 1808, 412)
    columns = ((590, "All passes"), (804, "Main passes"), (1018, "0.20 m/s"), (1232, "0.40 m/s"),
               (1446, "Falls"), (1690, "Score [pt]"))
    slide.text(88, 326, "Approach", 24, MUTED, "bold")
    for x, label in columns:
        slide.text(x, 326, label, 24, MUTED, "bold", "mt")
    for i, (arm, label) in enumerate(ARMS.items()):
        y = 390 + 73*i
        slide.draw.line((82, y-17, 1838, y-17), fill=LINE, width=2)
        slide.text(88, y, label, 31, WHITE, "bold")
        result = summary["arms"][arm]
        overall, gates = result["holdout"], result["gates"]
        values = (f"{overall['successes']}/33", f"{gates['main']}/27", f"{gates['extra']['0.20']}/3",
                  f"{gates['extra']['0.40']}/3", str(overall["falls"]), f"{overall['score']:.3f}")
        for (x, _), value in zip(columns, values, strict=True):
            slide.text(x, y, value, 31, WHITE, "mono", "mt")
    slide.box(56, 733, 1124, 266)
    slide.kicker(85, 759, "ALL FOUR MISSED BOTH HOLDOUT GATES")
    slide.paragraph(85, 808, "Main set required at least 22/27 passes and 2/3 per friction–push cell. Speed extrapolation required at least 2/3 at each speed.", 29, 1040, 3, WHITE)
    slide.paragraph(85, 924, "CEM-only fell less often but passed fewer episodes.", 27, 1035, 2)
    slide.box(1206, 733, 658, 266)
    slide.kicker(1236, 759, "LIMITS")
    slide.paragraph(1236, 808, "One simulated robot and a flat floor. The three scenes illustrate behaviors within this fixed protocol.", 29, 590, 4, WHITE)
    slide.footer("33 episodes per approach   /   27 main + 6 speed extrapolation   /   Score is the frozen protocol aggregate")
    return slide.image


def learning_opening(picture):
    slide = Slide()
    slide.kicker(56, 76, "UNITREE G1   /   MUJOCO SIMULATION   /   V2")
    slide.text(56, 150, "Inside program-level", 70, family="bold")
    slide.text(56, 237, "heuristic learning", 70, family="bold")
    slide.paragraph(58, 362, "Six live proposals trace how the agent used real rollout feedback to rewrite gait rules and test them against V1.", 34, 790, 3)
    slide.paragraph(58, 521, "The code excerpts compare each proposal to the retained V1 parent. Training tests used nine cases and fixed V1 parameters.", 28, 740, 4)
    slide.box(896, 143, 968, 601)
    slide.picture(picture, 916, 164, 928, 522)
    slide.kicker(916, 705, "ARCHIVED HL 001   /   T1-y+20   /   5.000 s")
    phase_row(slide, 801)
    slide.text(56, 924, "001   ·   002   ·   003   ·   008   ·   015   ·   016", 34, WHITE, "mono")
    slide.footer("Selected revision history   /   Original archived episodes   /   Pure program-level HL")
    return slide.image


def phase_row(slide, y, selected=None):
    for index, name in enumerate(PHASES):
        x = 56 + 308*index
        active = selected is None or index in selected
        slide.box(x, y, 268, 53, CARD if active else BG, TEAL if active else LINE, 10)
        slide.text(x+134, y+14, name, 23, TEAL if active else MUTED, "bold", "mt")
        if index < len(PHASES)-1:
            slide.text(x+288, y+15, "→", 24, MUTED, anchor="mt")


def learning_frame(revision, chapter, trace, picture, record, diff_lines, tick, baseline):
    slide = Slide()
    seconds = min(max(tick / FPS - 5, 0), 10)
    sim_tick = round(seconds * FPS)
    index = trace.frame_index(sim_tick)
    final = index == trace.steps
    review = tick >= 15*FPS
    selected = (4, 5) if review else (1, 2, 3) if tick < 5*FPS else (0, 4)
    slide.kicker(56, 32, f"PROGRAM-LEVEL HL   /   REVISION {revision}   /   LIVE TRAINING ARCHIVE")
    slide.text(56, 70, chapter.title, 55, family="bold")
    phase_row(slide, 145, selected)
    slide.box(56, 218, 746, 606)
    slide.text(73, 235, f"SIMULATION  /  {trace.scenario['id']}", 23, TEAL, "bold")
    slide.text(785, 233, f"{trace.times[index]:06.3f} s", 25, WHITE, "mono", "rt")
    slide.picture(picture, 70, 273, 718, 404)
    timeline(slide, 77, 696, 704, min(seconds, trace.steps*trace.dt), trace)
    slide.text(73, 717, f"Target {trace.scenario['command_mps']:.2f} m/s  /  Friction {trace.scenario['friction']:.2f}", 22, MUTED)
    slide.text(73, 749, push_caption(trace), 22, MUTED)
    status = "Held initial state" if tick < 5*FPS else "Archived states at 1×"
    if final:
        status = "Fall · torso tilt · final frame held" if trace.metrics["fell"] else "Episode ended · final frame held"
    slide.text(73, 785, status, 22, GOLD if final and trace.metrics["fell"] else TEAL, "bold")

    right = 826
    slide.box(right, 218, 1038, 114)
    slide.kicker(right+23, 232, "FEEDBACK")
    slide.paragraph(right+23, 265, chapter.feedback, 25, 991, 2, WHITE)
    slide.box(right, 344, 1038, 126)
    slide.kicker(right+23, 359, "AGENT RATIONALE   /   SUMMARY OF THE SUBMISSION LOG")
    slide.paragraph(right+23, 394, chapter.rule, 26, 991, 2, WHITE)
    slide.box(right, 482, 1038, 342, CODE)
    slide.kicker(right+23, 496, "CODE MODIFICATION   /   UNIFIED DIFF EXCERPT")
    first, last = chapter.diff_range
    slide.text(1840, 500, f"change.diff {first}–{last}", 18, MUTED, "mono", "rt")
    code_size = 20 if max(map(len, diff_lines)) > 70 else 24
    for row, line in enumerate(diff_lines):
        require(slide.draw.textlength(line, font=font(code_size, "mono")) <= 990, f"Overwide diff: {line}")
        slide.text(right+23, 532+row*25, line, code_size, MUTED if row < 3 else TEAL, "mono")

    slide.box(56, 837, 889, 185)
    slide.box(969, 837, 895, 185)
    if review:
        aggregate = record["aggregate"]
        result = trace.metrics
        slide.kicker(74, 852, f"EVALUATION   /   CASE {trace.scenario['id']}   /   {'PASS' if result['success'] else 'FAIL'}")
        slide.text(74, 887, f"{result['score']:+.2f} pt case  /  {aggregate['score']:+.3f} pt training",
                   26, WHITE, "mono")
        slide.text(74, 925, f"{aggregate['successes']}/9 pass  /  Falls {aggregate['falls']}  /  V1 training {baseline:.3f} pt",
                   24, MUTED, "mono")
        slide.paragraph(74, 964, chapter.outcome, 22, 850, 2, WHITE)
        slide.kicker(988, 852, "SELECTION   /   REJECTED   /   V1 RETAINED")
        reason = {"increased_falls": "More falls than V1.",
                  "strict_training_improvement_absent": "No strict improvement on the nine cases."}[record["reason"]]
        slide.text(988, 887, reason, 26, GOLD, "bold")
        slide.paragraph(988, 932, chapter.next_step, 25, 849, 2, WHITE)
    else:
        slide.kicker(74, 852, "EVALUATION")
        slide.text(74, 902, "One case replay from nine archived training episodes", 25, MUTED)
        slide.kicker(988, 852, "SELECTION")
        slide.text(988, 902, "Decision and next submission follow the replay", 25, MUTED)
    slide.footer("Candidate episode   /   2 ms saved states   /   No resets   /   Archive paths and hashes in the source manifest")
    return slide.image


def learning_closing(frozen, summary, records):
    slide = Slide()
    slide.kicker(56, 62, "PROGRAM-LEVEL HL   /   FINAL SELECTION")
    slide.text(56, 107, "The V1 incumbent stayed in place", 64, family="bold")
    result = frozen["arms"]["hl"]
    score = frozen["shared_baseline"]["score"]
    slide.text(56, 207, f"{result['attempts']} live submissions  /  {result['simulated_attempts']} evaluated candidates  /  "
               f"V1 training score {score:.3f} pt", 28, MUTED)
    slide.box(56, 282, 1808, 365)
    slide.kicker(82, 306, "SELECTED CHAPTERS   /   TRAINING RESULTS")
    for i, (revision, record) in enumerate(records.items()):
        x = 82+i*294
        aggregate = record["aggregate"]
        slide.box(x, 363, 274, 246, BG, LINE, 12)
        slide.text(x+17, 385, revision, 43, WHITE, "mono")
        slide.text(x+17, 449, f"{aggregate['score']:+.3f} pt", 27, TEAL, "mono")
        slide.text(x+17, 500, f"{aggregate['successes']}/9 pass", 25, WHITE, "mono")
        slide.text(x+17, 548, f"Falls: {aggregate['falls']}", 25, WHITE, "mono")
    slide.box(56, 681, 824, 306)
    slide.kicker(85, 710, "FROZEN HOLDOUT")
    slide.text(85, 764, "HL did not outperform V1", 41, family="bold")
    passes = summary["arms"]["hl"]["holdout"]["successes"]
    slide.paragraph(85, 828, f"Program-level HL and Fixed each passed {passes}/33. All four arms missed the main and speed extrapolation gates.", 29, 760, 3)
    slide.box(905, 681, 959, 306)
    slide.kicker(935, 710, "LIMITS")
    slide.paragraph(935, 765, "These selected revisions show how feedback informed edits. The experiment used simulation on flat ground and a constrained gait-rule interface.", 29, 896, 4, WHITE)
    slide.paragraph(935, 922, "Agent service costs and token counts are unknown.", 25, 896, 2)
    slide.footer("Selection used training only. The four policies were frozen before holdout evaluation.")
    return slide.image


@contextmanager
def encode(path):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0",
               "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-maxrate", "5M",
               "-bufsize", "10M", "-threads", "6", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        def write(image, count=1):
            pixels = image.tobytes()
            for _ in range(count):
                process.stdin.write(pixels)

        yield write
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"FFmpeg could not encode {path.name}")


def span(start, duration):
    return {"video_start_s": start, "video_end_s_exclusive": start + duration}


def make_holdout(output, evidence, comparisons):
    segments = []
    with encode(output) as write:
        start = 8
        for scene, title, rationale in SCENES:
            print(f"Holdout {scene}", flush=True)
            traces = comparisons[scene]
            with SavedStateRenderer(traces["fixed"].scenario["friction"], 640, 360, **CAMERA) as renderer:
                motions = {arm: Motion(renderer, traces[arm]) for arm in ("fixed", "cem")}
                if not segments:
                    picture = motions["fixed"].frame(5*FPS)
                    write(holdout_opening(picture), start*FPS)
                    segments.append({**span(0, start), "kind": "opening", "still_at_archive_s": 5,
                                     "trajectory": traces["fixed"].source()})
                for tick in range(10*FPS):
                    write(holdout_frame(traces, motions, scene, title, tick))
                write(holdout_frame(traces, motions, scene, title, 10*FPS), 3*FPS)
            segments.append({**span(start, 13), "kind": "matched_holdout_replay", "case": scene,
                             "selection_rationale": rationale, "metrics_source": "holdout/result.json",
                             "published_cross_check": "v2/evidence/holdout.csv",
                             "arms": {arm: {**trace.source(), "terminal_display_from_s": start +
                                            math.ceil(trace.steps / 20) / FPS}
                                      for arm, trace in traces.items()}})
            start += 13
        write(holdout_closing(evidence.summary), 14*FPS)
        segments.append({**span(start, 14), "kind": "full_holdout_results", "episodes": 132,
                         "repo_sources": ["v2/evidence/summary.json", "v2/protocol.json"],
                         "archive_sources": ["holdout/result.json", "live/frozen.json"]})
    return segments


def make_learning(output, evidence, traces, chapters, records, diffs):
    segments = []
    start = 11
    baseline = evidence.frozen["shared_baseline"]["score"]
    with encode(output) as write, SavedStateRenderer(.85, 640, 360, **CAMERA) as renderer:
        first = Motion(renderer, traces["001"])
        write(learning_opening(first.frame(5*FPS)), start*FPS)
        segments.append({**span(0, start), "kind": "opening", "still_at_archive_s": 5,
                         "trajectory": traces["001"].source()})
        for revision, chapter in chapters.items():
            print(f"Learning {revision}", flush=True)
            trace, record = traces[revision], records[revision]
            motion = Motion(renderer, trace)
            first_line, last_line = chapter.diff_range
            lines = diffs[revision][:3] + diffs[revision][first_line-1:last_line]
            write(learning_frame(revision, chapter, trace, motion.frame(0), record, lines, 0, baseline), 5*FPS)
            for tick in range(10*FPS):
                picture = motion.frame(tick)
                write(learning_frame(revision, chapter, trace, picture, record, lines, 5*FPS+tick, baseline))
            picture = motion.frame(10*FPS)
            write(learning_frame(revision, chapter, trace, picture, record, lines, 15*FPS, baseline), 10*FPS)
            directory = training_dir(revision)
            segments.append({**span(start, 25), "kind": "training_revision", "arm": "hl", "revision": revision,
                             "trajectory": trace.source(), "motion_start_s": start+5,
                             "terminal_display_from_s": start+5+math.ceil(trace.steps / 20) / FPS,
                             "selection_start_s": start+15, "feedback": chapter.feedback,
                             "agent_rationale_summary": chapter.rule, "followup": chapter.next_step,
                             "feedback_sources": chapter.feedback_sources, "followup_sources": chapter.followup_sources,
                             "selection_reason": record["reason"], "accepted": record["accepted"],
                             "training_aggregate": record["aggregate"], "v1_training_score_points": baseline,
                             "archive_sources": {name: str(directory / name) for name in
                                 ("context.json", "proposal.json", "record.json", "selection_receipt.json",
                                  "evaluation/result.json", "source.dsl", "parent.dsl", "change.diff")},
                             "diff_excerpt": {"line_ranges_inclusive": [[1, 3], [first_line, last_line]],
                                              "displayed_lines": lines}})
            start += 25
        write(learning_closing(evidence.frozen, evidence.summary, records), 12*FPS)
        segments.append({**span(start, 12), "kind": "selection_results",
                         "repo_sources": ["v2/evidence/frozen.json", "v2/evidence/training.csv", "v2/evidence/summary.json"],
                         "archive_sources": ["live/frozen.json", "holdout/result.json"]})
    return segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="frozen Item 8 archive directory")
    parser.add_argument("--output", type=Path, help="directory for both MP4s and the source manifest")
    parser.add_argument("--verify-only", action="store_true", help="verify source records and selected trajectories")
    args = parser.parse_args()
    if args.output is None and not args.verify_only:
        parser.error("--output is required when generating films")

    evidence = Evidence(args.archive)
    comparisons = {scene: evidence.compare(scene) for scene, _, _ in SCENES}
    for (scene, _, _), expected in zip(SCENES, ((True, False, True, False), (False, True, True, False),
                                               (True, False, False, True)), strict=True):
        fixed, cem = (comparisons[scene][arm].metrics for arm in ("fixed", "cem"))
        actual = fixed["success"], fixed["fell"], cem["success"], cem["fell"]
        require(actual == expected, f"Held-out scene does not match its description: {scene}")
    traces = {revision: evidence.training_trace(revision, case) for revision, case in REVISIONS.items()}
    chapters = learning_chapters(evidence, traces)
    records, diffs = {}, {}
    for revision in REVISIONS:
        records[revision], diffs[revision] = evidence.revision(revision)
    print(f"Verified frozen records and {sum(name.endswith('.npz') for name in evidence.files)} archived trajectories",
          flush=True)
    if args.verify_only:
        return

    output = args.output.resolve()
    require(not output.is_relative_to(args.archive.resolve()), "Use an output directory outside the read-only archive")
    output.mkdir(parents=True, exist_ok=True)
    repo_names = ("make_demo_videos.py", "replay_v2.py", "protocol.json", "evaluator.lock.json",
                  "evidence/frozen.json", "evidence/summary.json", "evidence/holdout.csv", "evidence/training.csv",
                  "evidence/training_snapshots.json", "evidence/trajectory_manifest.json")
    with TemporaryDirectory(prefix=".g1-films-", dir=output) as temporary:
        work = Path(temporary)
        films = {HOLDOUT_FILE: make_holdout(work / HOLDOUT_FILE, evidence, comparisons),
                 LEARNING_FILE: make_learning(work / LEARNING_FILE, evidence, traces, chapters, records, diffs)}
        manifest = {
            "schema_version": 1, "archive_id": "g1-hl-v2-item8-20270101", "archive_files_sha256": evidence.files,
            "repo_files_sha256": {"v2/"+name: file_hash(HERE / name) for name in repo_names},
            "video": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "codec": "h264", "pixel_format": "yuv420p",
                      "audio": False, "faststart": True},
            "rendering": {"module": "v2/replay_v2.py", "method": "SavedStateRenderer.frame",
                          "physics": "Set archived qpos, qvel and time and call mj_forward for render geometry only.",
                          "camera": {**CAMERA, "lookat_relative_to_pelvis_xy_m": [.15, 0], "lookat_world_z_m": .65},
                          "sampling": "Nearest native state to each 1/25 s tick, clamped to the archived terminal state.",
                          "v1_render_reuse": "Fixed pixels also displayed for HL and HL+CEM after exact state and metric equality checks."},
            "metrics": {"forward_m": "qpos[i,0] - qpos[0,0]", "lateral_m": "qpos[i,1] - qpos[0,1]",
                        "speed_mps": "qvel[i,0], signed world +X velocity", "steps": "i, completed 2 ms integration intervals",
                        "landings": "confirmed alternating archived landings through completed interval i-1",
                        "fall": "0 before terminal, then archived fell as 0 or 1", "score_points": "archived terminal episode score only",
                        "training_and_holdout_score_points": "0.55 × worst episode score + 0.45 × mean episode score"},
            "films": {name: {"sha256": file_hash(work / name), "bytes": (work / name).stat().st_size,
                              "duration_s": segments[-1]["video_end_s_exclusive"], "segments": segments}
                      for name, segments in films.items()},
        }
        (work / MANIFEST_FILE).write_bytes(encoded(manifest))
        for name in (*films, MANIFEST_FILE):
            (work / name).replace(output / name)


if __name__ == "__main__":
    main()
