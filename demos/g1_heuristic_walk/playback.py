"""Live GLFW replay and EGL side-by-side MP4 of closed-loop rollouts."""
import argparse
from pathlib import Path
import time

from model import HERE, NOMINAL, START_XYZ, Robot
from simulation import Episode, FPS
from baseline import Baseline
from controller import Controller
from evaluate import held_out_states, load_frozen

import mujoco as mj
import numpy as np


def camera():
    cam = mj.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 2.45, 110., -18.
    return cam


def follow(cam, e):
    x, y = e.data.qpos[:2]
    cam.lookat[:] = [x + .08, y, .58]


def markers(scene):
    # Visual-only ruler on top of the native ground, spaced every 0.25 m.
    for tick in range(-4, 41):
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("Visualization scene has no room for ruler")
        major = tick % 4 == 0
        mj.mjv_initGeom(
            scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_BOX,
            np.array([.013 if major else .008, .12 if major else .065, .002]),
            np.array([START_XYZ[0] + tick*.25, -.57, .002]),
            np.eye(3).ravel(), np.array([1., .75, .23, .95] if major else [.74, .82, .86, .85]),
        )
        scene.ngeom += 1


def advance(e, target):
    while e.time < target - 1e-8 and e.fall is None:
        e.step()


def status(e):
    x, y = e.data.qpos[:2]-e.origin[:2]
    state = f"STOPPED AT {e.time:.2f}s" if e.fall else f"{e.time:05.2f}s"
    return f"{state}   X {x:+.2f}m   Y {y:+.2f}m   STEPS {e.alternating:02d}"


def live(r, episode, seconds):
    import glfw

    if not glfw.init():
        raise RuntimeError("GLFW could not initialize a local display")
    window, context = None, None
    try:
        window = glfw.create_window(1056, 672, "Unitree G1 | MuJoCo torque replay", None, None)
        if window is None:
            raise RuntimeError("GLFW window creation failed")
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        context = mj.MjrContext(r.model, mj.mjtFontScale.mjFONTSCALE_150)
        scene = mj.MjvScene(r.model, maxgeom=2000)
        cam, opt = camera(), mj.MjvOption()
        start = time.perf_counter()
        while not glfw.window_should_close(window) and glfw.get_key(window, glfw.KEY_ESCAPE) != glfw.PRESS:
            wall = time.perf_counter() - start
            advance(episode, min(seconds, wall))
            follow(cam, episode)
            mj.mjv_updateScene(r.model, episode.data, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
            markers(scene)
            w, h = glfw.get_framebuffer_size(window)
            rect = mj.MjrRect(0, 0, w, h)
            mj.mjr_render(rect, scene, context)
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
                           rect, status(episode), "Esc: close", context)
            glfw.swap_buffers(window)
            glfw.poll_events()
            if wall >= seconds:
                break
        print(status(episode))
    finally:
        if context is not None:
            context.free()
        if window:
            glfw.destroy_window(window)
        glfw.terminate()


def render_video(robot, baseline, learned, seconds, output):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    renderer_width, renderer_height = 560, 448
    width, height = 1152, 576
    output.parent.mkdir(parents=True, exist_ok=True)
    cam = camera()
    def font(size):
        return ImageFont.truetype("DejaVuSans.ttf", size)
    title, name, detail, footer = [font(size) for size in (27, 21, 17, 14)]
    with mj.Renderer(robot.model, height=renderer_height, width=renderer_width) as renderer, (
        imageio.get_writer(output, fps=FPS, codec="libx264", quality=8, macro_block_size=16,
                           ffmpeg_log_level="error")
    ) as writer:
        for frame in range(round(seconds*FPS)):
            target = frame/(round(seconds*FPS)-1)*seconds if seconds*FPS > 1 else 0.
            canvas = Image.new("RGB", (width, height), "#10191e")
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 8), "UNITREE G1   /   NATIVE MUJOCO TORQUE CONTROL", font=title, fill="#eaf2f4")
            for e, left, label, color in (
                (baseline, 12, "Reference PD baseline", "#ffd177"),
                (learned, 580, "Contact-aware gait after local CEM", "#98e3cc"),
            ):
                advance(e, target)
                follow(cam, e)
                renderer.update_scene(e.data, camera=cam)
                markers(renderer.scene)
                canvas.paste(Image.fromarray(renderer.render()), (left, 71))
                draw.text((left, 44), label, font=name, fill=color)
                draw.text((left, 524), status(e), font=detail, fill="#eaf2f4")
            draw.text((12, 551), "Same initial state   |   Ground ticks every 0.25 m   |   "
                      "Steps count confirmed alternating landings", font=footer, fill="#b3c5cc")
            writer.append_data(np.asarray(canvas))
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "video"))
    parser.add_argument("--params", type=Path, default=HERE/"artifacts"/"selected.json")
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--trial", type=int, choices=(0, 1, 2, 3), default=0)
    parser.add_argument("--baseline", action="store_true", help="Replay the ported baseline")
    parser.add_argument("--output", type=Path, default=HERE/"artifacts"/"g1_walk_comparison.mp4")
    args = parser.parse_args()
    if args.seconds <= 0. or not args.output.resolve().is_relative_to(HERE):
        parser.error("Use positive seconds and an output inside the demo directory")
    robot = Robot()
    state = NOMINAL if args.trial == 0 else tuple(held_out_states())[args.trial - 1]
    baseline = Episode(robot, Baseline(robot), state)
    if args.baseline and args.mode == "replay":
        live(robot, baseline, args.seconds)
        return
    selected, _ = load_frozen(args.params)
    learned = Episode(robot, Controller(robot, selected["params"]), state)
    if args.mode == "replay":
        live(robot, learned, args.seconds)
    else:
        render_video(robot, baseline, learned, args.seconds, args.output.resolve())


if __name__ == "__main__":
    main()
