"""Inspect, deterministically replay controls, or render a saved 2 ms trajectory."""
import argparse
import os
import subprocess
import sys

from integrity import V1

sys.path.insert(1, str(V1))
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np

from trial import robot_for


def inspect(trace, start, end, every):
    dt = float(trace["dt"])
    time, q, v = (trace[n] for n in ("time", "qpos", "qvel"))
    f = trace["foot_force"]
    first, final = max(0, round(start/dt)), min(len(f), round(end/dt)+1)
    stride = max(1, round(every/dt))
    if first >= final:
        raise ValueError("diagnostic time window is outside integrated trace")
    print("t       dx        y        vx       vy        roll     heading  left   right")
    for n in range(first, final, stride):
        qw, qx, qy, qz = q[n, 3:7]
        print("%5.2f %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f %6.1f %6.1f" %
              (time[n], q[n, 0]-q[0, 0], q[n, 1], v[n, 0], v[n, 1],
               2*(qw*qx+qz*qy), 2*qw*qz, *f[n]))
    print(f"window vx min/mean/max = {v[first:final, 0].min():.4f} "
          f"{v[first:final, 0].mean():.4f} {v[first:final, 0].max():.4f} m/s")


def verify(trace):
    qpos, qvel, ctrl, warm, wrench = (trace[n] for n in ("qpos", "qvel", "ctrl", "warmstart", "pelvis_wrench"))
    robot = robot_for(float(trace["friction"]))
    model = robot.model
    data = mj.MjData(model)
    pelvis = model.body("pelvis").id
    data.qpos[:], data.qvel[:], data.qacc_warmstart[:] = qpos[0], qvel[0], warm[0]
    data.time = float(trace["time"][0])
    max_position = max_velocity = 0.
    for i, (torque, force) in enumerate(zip(ctrl, wrench, strict=True), 1):
        mj.mj_step1(model, data)
        data.ctrl[:] = torque
        data.xfrc_applied[pelvis] = force
        mj.mj_step2(model, data)
        max_position = max(max_position, float(np.max(np.abs(data.qpos-qpos[i]))))
        max_velocity = max(max_velocity, float(np.max(np.abs(data.qvel-qvel[i]))))
    print(f"replayed {len(ctrl)} native steps, max qpos error {max_position:g}, "
          f"max qvel error {max_velocity:g}")
    if max(max_position, max_velocity) > 1e-9:
        raise RuntimeError("action replay differs from saved trajectory")


class SavedStateRenderer:
    """Render an archived pose and velocity without stepping the dynamics."""

    def __init__(self, friction, width, height, *, azimuth=145, elevation=-18, distance=3.2):
        self.model = robot_for(friction).model
        self.data = mj.MjData(self.model)
        self.camera = mj.MjvCamera()
        self.camera.azimuth = azimuth
        self.camera.elevation = elevation
        self.camera.distance = distance
        self.renderer = mj.Renderer(self.model, height=height, width=width)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.renderer.close()

    def frame(self, qpos, qvel, time):
        self.data.qpos[:], self.data.qvel[:], self.data.time = qpos, qvel, time
        mj.mj_forward(self.model, self.data)
        self.camera.lookat[:] = (qpos[0]+.15, qpos[1], .65)
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render()


def render(trace, output):
    q, v, time = (trace[n] for n in ("qpos", "qvel", "time"))
    width, height, fps = 640, 480, 25
    command = ["ffmpeg", "-nostdin", "-n", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", output]
    with SavedStateRenderer(float(trace["friction"]), width, height) as renderer, subprocess.Popen(
            command, stdin=subprocess.PIPE) as encoder:
        stride = round(1/(fps*float(trace["dt"])))
        for index in range(0, len(q), stride):
            encoder.stdin.write(renderer.frame(q[index], v[index], time[index]).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg encoding failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=10)
    ap.add_argument("--every", type=float, default=.5)
    a = ap.parse_args()
    with np.load(a.trace, allow_pickle=False) as trace:
        if a.verify:
            verify(trace)
        if a.video:
            render(trace, a.video)
        if not (a.verify or a.video):
            inspect(trace, a.start, a.end, a.every)


if __name__ == "__main__":
    main()
