"""Native MuJoCo episode. Only this module owns applied forces and time."""
import math
from pathlib import Path
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import mujoco as mj
import numpy as np

from model import Robot
from policy import make_policy

CONTACT_COLUMNS = ("step", "foot", "geom", "px", "py", "pz", "nx", "ny", "nz",
                   "normal_n", "tangent_mps", "friction_t1", "friction_t2")


def robot_for(mu):
    robot = Robot()
    robot.model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_AUTORESET)
    if mu is not None:
        robot.model.geom_friction[[robot.floor, *robot.foot_geom], 0] = mu
    return robot


class Landing:
    def __init__(self):
        self.air = self.ground = 0
        self.armed = False

    def observe(self, load):
        self.air = self.air + 1 if load < 10. else 0
        self.armed |= self.air >= 20
        self.ground = self.ground + 1 if self.armed and load >= 30. else 0
        if self.ground == 15:
            self.armed = False
            self.ground = 0
            return True
        return False


def floor_contact_indices(robot, data, mu):
    foot_contacts = []
    forbidden = False
    for index in range(data.ncon):
        c = data.contact[index]
        if c.efc_address < 0:
            continue
        g1, g2 = map(int, c.geom)
        if g1 == robot.floor or g2 == robot.floor:
            geom = g2 if g1 == robot.floor else g1
            side = robot.foot_geom.get(geom)
            if side is None:
                forbidden = True
            else:
                foot_contacts.append((index, geom, side))
        elif robot.model.geom_bodyid[g1] == 0 or robot.model.geom_bodyid[g2] == 0:
            forbidden = True
    wrong = any(abs(float(value)-mu) > 1e-12 for index, _, _ in foot_contacts
                for value in data.contact[index].friction[:2])
    return foot_contacts, forbidden, wrong


def record_contacts(robot, data, step, contacts, out):
    loads = [0., 0.]
    weighted = [0., 0.]
    frames = []
    cx, cy, cz = data.subtree_com[1]
    twists = data.cvel[robot.foot_body].tolist() if contacts else []
    for index, geom, side in contacts:
        contact = data.contact[index]
        mj.mj_contactForce(robot.model, data, index, robot.force)
        load = float(robot.force[0])
        x, y, z = map(float, contact.pos)
        nx, ny, nz = map(float, contact.frame[:3])
        wx, wy, wz, vx, vy, vz = twists[side]
        dx, dy, dz = x-cx, y-cy, z-cz
        vx += wy*dz-wz*dy
        vy += wz*dx-wx*dz
        vz += wx*dy-wy*dx
        vn = vx*nx + vy*ny + vz*nz
        slip = math.sqrt((vx-vn*nx)**2 + (vy-vn*ny)**2 + (vz-vn*nz)**2)
        fr1, fr2 = map(float, contact.friction[:2])
        frames.append((fr1, fr2))
        out.append((step, side, geom, x, y, z, nx, ny, nz, load, slip, fr1, fr2))
        if load > 0.:
            loads[side] += load
            weighted[side] += load*slip
    return loads, [w/f if f > 0. else 0. for w, f in zip(weighted, loads)], frames


def metrics_score(m, scenario, protocol):
    v = protocol["scoring"]
    target = scenario["command_mps"] * protocol["physics"]["duration_s"]
    slip = m["slip_mps"] if m["slip_mps"] is not None else v["no_support_slip_mps"]
    rmse = m["vx_rmse_mps"] if m["vx_rmse_mps"] is not None else v["empty_rmse_mps"]
    return {
        "success": v["success"]*m["success"],
        "survival_fraction": v["survival_fraction"]*m["survived_s"]/protocol["physics"]["duration_s"],
        "distance_error": v["distance_ratio_abs_error"]*abs(m["forward_m"]/target-1.),
        "alternations": v["alternations_capped_at_20"]*min(20, m["alternations"]),
        "lateral": v["max_abs_y_m"]*m["max_abs_y_m"],
        "slip": v["slip_mps"]*slip,
        "speed_rmse": v["world_vx_rmse_mps"]*rmse,
        "fall": v["fall"]*m["fell"],
        "invalid": v["invalid"]*m["invalid"],
    }


def recovery_time(velocity, scenario, dt, settings):
    if scenario["push_y_n"] == 0.:
        return None
    start = scenario["push_start_step"]
    end = start + scenario["push_duration_steps"]
    before = velocity[max(0, start-settings["baseline_steps_before_push"]):start, :2]
    if len(velocity) <= end or not len(before):
        return None
    desired = float(np.mean(before[:, 0]))
    window = settings["trailing_window_steps"]
    for latest in range(end+window, len(velocity)+1):
        vx, vy = np.mean(velocity[latest-window:latest, :2], axis=0)
        if (abs(vx-desired) <= settings["vx_tolerance_mps"]
                and abs(vy) <= settings["abs_mean_vy_tolerance_mps"]):
            return (latest-end)*dt
    return None


def save_trace(path, arrays):
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for name, value in arrays.items():
            with archive.open(name+".npy", "w", force_zip64=True) as entry:
                np.lib.format.write_array(entry, np.asarray(value), allow_pickle=False)


def simulate(case, source, params, protocol, path=None):
    started = monotonic()
    mu = case["friction"]
    robot = robot_for(mu)
    model = robot.model
    data = mj.MjData(model)
    robot.reset(data, case["initial"])
    controller = make_policy(robot, source, params, case["command_mps"])
    dt = model.opt.timestep
    count = round(protocol["physics"]["duration_s"]/dt)
    pelvis, torso = model.body("pelvis").id, model.body("torso_link").id
    origin = data.qpos[:3].copy()
    zero_wrench = np.zeros_like(data.xfrc_applied)
    expected_wrench = zero_wrench.copy()
    qpos, qvel, warm = (np.zeros((count+1, size)) for size in (model.nq, model.nv, model.nv))
    controls, targets = (np.zeros((count, model.nu)) for _ in range(2))
    foot_xyz = np.zeros((count+1, 2, 3))
    forcetime, contacts = [], []
    time = np.zeros(count+1)
    loads, slips = np.zeros((count, 2)), np.zeros((count, 2))
    friction_min, friction_max, contact_count = math.inf, -math.inf, 0
    landing = Landing(), Landing()
    landings = []
    alternations = 0
    last_side = None
    distance_by_foot, segment = [0., 0.], [0., 0.]
    support_s = 0.
    max_segment = max_y = max_tilt = 0.
    fell = False
    invalid = False
    primary = None
    peak_step = progressed = 0
    prior_forces = robot.contacts(data, measure_slip=False)[0]
    wrench = np.zeros((count, 6))
    for step in range(count+1):
        qpos[step], qvel[step], warm[step], time[step] = (
            data.qpos, data.qvel, data.qacc_warmstart, data.time)
        if step % 100 == 0 and monotonic()-started > protocol["physics"]["episode_deadline_s"]:
            primary, invalid = "timeout", True
            break
        if (abs(data.time-step*dt) > 1e-8 or any(w.number for w in data.warning)
                or not np.isfinite(qpos[step]).all() or not np.isfinite(qvel[step]).all()
                or not np.isfinite(warm[step]).all()):
            primary, invalid = "integration_warning_nonfinite_or_time", True
            break
        if np.any(data.qfrc_applied) or not np.array_equal(data.xfrc_applied, expected_wrench):
            primary, invalid = "unplanned_external_force", True
            break
        mj.mj_step1(model, data)
        foot_xyz[step] = data.xpos[robot.foot_body]
        if any(w.number for w in data.warning):
            primary, invalid = "integration_warning_in_step1", True
            break
        active, forbidden, wrong_mu = floor_contact_indices(robot, data, mu)
        up = float(data.xmat[torso, 8])
        tilt = math.degrees(math.acos(clamp_cos(up)))
        max_tilt = max(max_tilt, tilt)
        lateral = abs(float(data.qpos[1] - origin[1]))
        if lateral > max_y:
            max_y, peak_step = lateral, step
        if wrong_mu:
            primary, invalid = "effective_friction_mismatch", True
            break
        for reason, tripped in (
            ("pelvis_height", data.qpos[2] < protocol["fall"]["pelvis_z_lt_m"]),
            ("torso_tilt", up < protocol["fall"]["torso_up_cos_lt"]),
            ("non_foot_world_contact", forbidden),
        ):
            if tripped:
                primary, fell = reason, True
                break
        if fell or step == count:
            break
        try:
            controller.control(data, prior_forces)
        except (ValueError, ArithmeticError) as exc:
            primary, invalid = f"policy_runtime: {type(exc).__name__}: {exc}", True
            break
        if (not np.array_equal(data.qpos, qpos[step]) or not np.array_equal(data.qvel, qvel[step])
                or data.time != time[step] or np.any(data.qfrc_applied)
                or not np.array_equal(data.xfrc_applied, expected_wrench)
                or not np.isfinite(data.ctrl).all()):
            primary, invalid = "invalid_controller_side_effect_or_control", True
            break
        start = case["push_start_step"]
        expected_wrench[pelvis, 1] = (case["push_y_n"]
                                     if start <= step < start+case["push_duration_steps"] else 0.)
        data.xfrc_applied[:] = expected_wrench
        wrench[step] = expected_wrench[pelvis]
        if wrench[step, 1]:
            forcetime.append(step)
        controls[step], targets[step] = data.ctrl, controller.target
        mj.mj_step2(model, data)
        progressed += 1
        prior_forces, foot_slip, friction = record_contacts(robot, data, step, active, contacts)
        loads[step], slips[step] = prior_forces, foot_slip
        if friction:
            friction_min = min(friction_min, min(map(min, friction)))
            friction_max = max(friction_max, max(map(max, friction)))
            contact_count += len(friction)
        for side, (load, slip) in enumerate(zip(prior_forces, foot_slip)):
            if landing[side].observe(load):
                alternating = last_side is not None and side != last_side
                alternations += alternating
                last_side = side
                landings.append({"foot": ("L", "R")[side], "t_s": step*dt, "alternating": alternating})
            if load > 0.:
                support_s += dt
                distance_by_foot[side] += slip*dt
                segment[side] += slip*dt
                max_segment = max(max_segment, segment[side])
            else:
                segment[side] = 0.

    if not contact_count and not invalid:
        invalid, primary = True, primary or "no_verified_foot_contact"
    q = qpos[progressed] if np.isfinite(qpos[progressed]).all() else qpos[max(0, progressed-1)]
    x, y = map(float, q[:2]-origin[:2])
    slip = sum(distance_by_foot)/support_s if support_s else None
    vx = qvel[:progressed, 0]
    rmse = float(np.sqrt(np.mean((vx-case["command_mps"])**2))) if len(vx) and np.isfinite(vx).all() else None
    recovered = (recovery_time(qvel[:progressed], case, dt, protocol["recovery"])
                 if not invalid else None)
    gate = protocol["success"]
    target = case["command_mps"]*count*dt
    failures = ([primary] if primary else [])
    if progressed != count:
        failures.append("incomplete_duration")
    if not gate["distance_ratio"][0]*target <= x <= gate["distance_ratio"][1]*target:
        failures.append("distance")
    if alternations < gate["alternations_ge"]:
        failures.append("alternations")
    if slip is None:
        failures.append("no_support")
    elif slip > gate["slip_le_mps"]:
        failures.append("slip")
    if max_y > gate["max_abs_y_le_m"]:
        failures.append("side_drift")
    m = dict(success=not failures, invalid=invalid, fell=fell, primary_failure=primary,
             failures=failures, failure_time_s=step*dt if primary else None,
             survived_s=progressed*dt, steps=progressed, forward_m=x, lateral_m=y,
             max_abs_y_m=max_y, max_abs_y_t_s=peak_step*dt, max_torso_tilt_deg=max_tilt,
             alternations=alternations, landings=landings, slip_mps=slip,
             max_segment_slip_m=max_segment, support_slip_m=sum(distance_by_foot),
             support_s=support_s, vx_rmse_mps=rmse, recovery_s=recovered,
             friction_obs_min=friction_min if contact_count else None,
             friction_obs_max=friction_max if contact_count else None,
             verified_contacts=contact_count, pushed_steps=len(forcetime),
             actual_push_range_steps=[forcetime[0], forcetime[-1]+1] if forcetime else None)
    m["score_parts"] = metrics_score(m, case, protocol)
    m["score"] = sum(m["score_parts"].values())
    if path is not None:
        final = progressed+1
        save_trace(path, dict(qpos=qpos[:final], qvel=qvel[:final], warmstart=warm[:final],
                              time=time[:final], ctrl=controls[:progressed], target=targets[:progressed],
                              foot_xyz=foot_xyz[:final], foot_force=loads[:progressed],
                              foot_slip=slips[:progressed], pelvis_wrench=wrench[:progressed],
                              contacts=np.asarray(contacts, dtype=float).reshape(-1, len(CONTACT_COLUMNS)),
                              contact_columns=CONTACT_COLUMNS, command=case["command_mps"],
                              friction=mu, dt=dt))
    m["episode_wall_s"] = monotonic()-started
    return m


def clamp_cos(value):
    return min(1., max(-1., value))
