"""Deterministic single-episode simulation and local locomotion metrics."""
import hashlib
import json
from math import acos, degrees, floor

import mujoco as mj
import numpy as np

from baseline import Baseline, body_motion
from model import HERE, JOINTS, NOMINAL, Robot, SCENE, SIDES

LOAD = 15.
FPS = 25


def write_json(path, payload):
    path = HERE / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def source_version(*files):
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in files}


def model_version():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (SCENE, SCENE.with_name("g1_29dof.xml"))}


class Foot:
    def __init__(self, x, height):
        self.was_loaded = False
        self.was_supported = False
        self.liftoff_t = 0.
        self.liftoff_x = x
        self.liftoff_height = height
        self.lift = 0.
        self.landing = None
        self.slip = self.support_s = 0.

    def update(self, t, dt, x, height, load, slip):
        loaded = load >= LOAD
        valid = None
        if loaded:
            self.slip += slip * dt
            self.support_s += dt
            if not self.was_loaded:
                air_s, advance = t - self.liftoff_t, x - self.liftoff_x
                if self.was_supported and air_s >= .070 and advance >= .035 and self.lift >= .025:
                    self.landing = dict(time_s=t, air_s=air_s, advance_m=advance, lift_m=self.lift)
            if self.landing is not None and t - self.landing["time_s"] >= .035:
                valid, self.landing = self.landing, None
            self.was_supported = True
        else:
            if self.was_loaded:
                self.liftoff_t, self.liftoff_x, self.liftoff_height = t, x, height
                self.lift, self.landing = 0., None
            self.lift = max(self.lift, height - self.liftoff_height)
        self.was_loaded = loaded
        return valid


class Episode:
    def __init__(self, robot, policy, state):
        self.robot, self.policy, self.state = robot, policy, state
        self.data = mj.MjData(robot.model)
        robot.reset(self.data, state)
        self.dt = robot.model.opt.timestep
        self.origin = self.data.qpos[:3].copy()
        self.feet = [Foot(self.data.xpos[body][0], self.data.xpos[body][2])
                     for body in robot.foot_body]
        self.landings = []
        self.alternating = 0
        self.last_side = None
        self.max_drift = self.max_tilt = 0.
        self.max_stance_slip = 0.
        self.stance_slip_start = [0., 0.]
        self.fall = None
        self.trace = []
        self.time = 0.

    def step(self, capture_trace=False):
        d, r = self.data, self.robot
        forces, slip, forbidden = r.contacts(d)
        t = self.time
        for i, foot in enumerate(self.feet):
            x, _, z = d.xpos[r.foot_body[i]]
            if not foot.was_loaded:
                self.stance_slip_start[i] = foot.slip
            landing = foot.update(t, self.dt, x, z, forces[i], slip[i])
            self.max_stance_slip = max(self.max_stance_slip, foot.slip-self.stance_slip_start[i])
            if landing is not None:
                alternating = self.last_side is not None and self.last_side != i
                self.alternating += int(alternating)
                self.landings.append(dict(landing, foot=SIDES[i], alternating=alternating))
                self.last_side = i

        if capture_trace and (not self.trace or t-self.trace[-1]["t"] >= .03999):
            roll, pitch, vx, vy = body_motion(d)
            self.trace.append(dict(t=t, xyz=d.qpos[:3].tolist(), roll=roll, pitch=pitch,
                                   wx=float(d.qvel[3]), wy=float(d.qvel[4]), vx=vx, vy=vy,
                                   force_n=forces, slip_mps=slip,
                                   foot_xz=d.xpos[r.foot_body][:, ::2].tolist()))
        if self.check_fall(forbidden):
            return False

        self.policy.control(d, forces)
        mj.mj_step(r.model, d)
        if abs(d.time - (t + self.dt)) > 1e-6 or not np.isfinite(d.qpos).all():
            raise RuntimeError("MuJoCo integration failed")
        self.time = float(d.time)
        return True

    def check_fall(self, forbidden):
        qpos = self.data.qpos
        qx, qy = qpos[4:6]
        up = 1. - 2.*(qx*qx + qy*qy)
        self.max_tilt = max(self.max_tilt, degrees(acos(min(1., max(-1., up)))))
        self.max_drift = max(self.max_drift, abs(qpos[1] - self.origin[1]))
        if qpos[2] < .48:
            self.fall = "pelvis below 0.48 m"
        elif up < .5:
            self.fall = "torso tilt above 60 deg"
        elif forbidden:
            self.fall = "non-foot floor contact or terrain collision"
        return self.fall is not None

    def result(self):
        x, y, z = self.data.qpos[:3] - self.origin
        slip = sum(foot.slip for foot in self.feet)
        support = sum(foot.support_s for foot in self.feet)
        return dict(initial=self.state, survived_s=self.time, fell=self.fall is not None,
                    fall_time_s=self.time if self.fall is not None else None, fall_reason=self.fall,
                    forward_m=x, lateral_m=y, max_lateral_m=self.max_drift,
                    alternating_steps=self.alternating, effective_landings=len(self.landings),
                    support_slip_m=slip, slip_speed_mps=slip/max(support, 1e-9),
                    max_stance_slip_m=self.max_stance_slip, peak_tilt_deg=self.max_tilt,
                    landings=self.landings)


def run(robot, policy, state, seconds=10., trace=False):
    episode = Episode(robot, policy, state)
    for _ in range(floor(seconds / episode.dt + 1e-9)):
        if not episode.step(trace):
            break
    else:
        # Refresh contacts at the integrated endpoint without advancing time
        # or adding a second support/slip sample for the last interval.
        mj.mj_forward(robot.model, episode.data)
        _, _, forbidden = robot.contacts(episode.data, measure_slip=False)
        episode.check_fall(forbidden)
    return episode.result(), episode.trace


if __name__ == "__main__":
    robot = Robot()
    metrics, trace = run(robot, Baseline(robot), NOMINAL, trace=True)
    write_json("artifacts/00_failed_baseline.json", dict(
        source=source_version("baseline.py", "model.py", "simulation.py"),
        model=model_version(), metrics=metrics, trace=trace))
    write_json("artifacts/joint_mapping.json", [
        dict(joint=name + "_joint", actuator=name, actuator_index=int(act), qpos_index=int(q),
             qvel_index=int(v), torque_min_nm=lo, torque_max_nm=hi)
        for name, act, q, v, lo, hi in zip(
            JOINTS, robot.actuators, robot.qpos, robot.qvel, robot.lo, robot.hi)])
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
