"""Interactive FlyLoop and finite, renderer-free verification runs."""
import argparse
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from threading import Event

from configs.sim_config import SimConfig

def argument_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("walk", "demo", "flight", "habitat"), default="habitat",
                   help="habitat: stimuli (default); walk: BANC; demo: walking without BANC; flight: assisted flight")
    p.add_argument("--headless", action="store_true", help="Run without eye or viewer rendering.")
    p.add_argument("--window-backend", choices=("auto", "native", "x11"), default="auto",
                   help="On Linux, prefer XWayland if available; native keeps the current session backend.")
    p.add_argument("--seconds", type=float, help="Stop after this much simulated time.")
    p.add_argument("--seed", type=int, help="Reproducible habitat layout or BANC input.")
    p.add_argument("--food", type=float, nargs=2, metavar=("X", "Y"),
                   help="Move habitat food to these coordinates (mm).")
    p.add_argument("--no-threat", action="store_true", help="Disable the habitat's automatic stimulus.")
    p.add_argument("--playback-rate", type=float, default=1.0,
                   help="Viewer speed from 0 to 1; try 0.1 to inspect wingbeats.")
    return p


def configure_display(args, environ=None, platform=None):
    """Choose a window backend before any GLFW or vision context is created."""
    if args.headless:
        return
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    backend = args.window_backend
    if not platform.startswith("linux"):
        if backend == "x11":
            raise ValueError("--window-backend x11 доступен только на Linux.")
        return
    if not (environ.get("DISPLAY") or environ.get("WAYLAND_DISPLAY")):
        raise ValueError("Нет графического дисплея. Для проверки добавь --headless.")
    if backend == "x11" and not environ.get("DISPLAY"):
        raise ValueError("X11/XWayland недоступен. Убери --window-backend x11 или добавь --headless.")
    wayland = environ.get("XDG_SESSION_TYPE") == "wayland" or (
        not environ.get("XDG_SESSION_TYPE") and environ.get("WAYLAND_DISPLAY"))
    if backend == "x11" or (backend == "auto" and wayland and environ.get("DISPLAY")):
        environ["XDG_SESSION_TYPE"] = "x11"



def play_in_viewer(viewer, step, *, dt, fps, max_steps, rate=1.0,
                   clock=time.monotonic, sleep=time.sleep):
    """Update the window on wall time; let slow physics run in slow motion."""
    period = 1.0 / fps
    fractional_steps = 0.0
    index = 0
    viewer.sync(state_only=True)
    while viewer.is_running() and (max_steps is None or index < max_steps):
        deadline = clock() + period
        fractional_steps += period * rate / dt
        budget = int(fractional_steps)
        fractional_steps -= budget
        if max_steps is not None:
            budget = min(budget, max_steps - index)
        for offset in range(budget):
            # One slow physics step can miss a frame, but never queue a backlog.
            if offset and clock() >= deadline:
                break
            step(index)
            index += 1
        viewer.sync(state_only=True)
        delay = deadline - clock()
        if delay > 0:
            sleep(delay)
    return index


def run(args) -> dict:
    cfg = SimConfig()
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError("--seconds must be finite and positive.")
    if args.mode == "walk" and not Path(cfg.brain_path).is_file():
        raise FileNotFoundError(
            f"Нет модели BANC: {cfg.brain_path}. "
            "Для ходьбы с коннектомом запусти ./scripts/setup.sh --walk, "
            "для просмотра без набора данных — python main.py --mode demo."
        )

    rate = getattr(args, "playback_rate", 1.0)
    if not 0 < rate <= 1:
        raise ValueError("--playback-rate must be greater than 0 and at most 1.")

    configure_display(args)
    import mujoco
    import numpy as np

    from body.fly_model import FlyBody
    from environment.world import FlyWorld
    from integration.brain_to_body import BrainToBodyDecoder
    from integration.flight_control import FlightController, body_targets, heading, wrap_angle
    from integration.ground_control import GroundStabilizer

    scene = None
    if args.mode == "habitat":
        from integration.habitat import HabitatController, HabitatScene
        seed = args.seed if args.seed is not None else int(np.random.SeedSequence().generate_state(1)[0])
        scene = HabitatScene.from_seed(seed, food=args.food, threat_delay=None if args.no_threat else 1.8)
    elif args.food is not None or args.no_threat:
        raise ValueError("--food and --no-threat require --mode habitat")

    uses_eyes = args.mode == "walk" and not args.headless
    body = FlyBody(kp=cfg.kp_actuator, vision=uses_eyes)
    settings = dict(obstacles=scene.obstacles, decorate=scene.decorate) if scene else {}
    env = FlyWorld(body, timestep=cfg.physics_dt, **settings)
    try:
        if cfg.brain_substeps < 1:
            raise ValueError("brain_substeps must be positive.")
        neural = args.mode == "walk"
        if neural:
            import torch
            from brain.neural_simulator import BANCBrainSimulator
            from integration.body_to_brain import BodyToBrainEncoder
            from sensors.proprioception import ProprioceptionSensor
            from sensors.vision import VisionSensor

            torch.manual_seed(args.seed if args.seed is not None else 7)
            brain = BANCBrainSimulator(cfg, dt=env.dt / cfg.brain_substeps)
            encoder = BodyToBrainEncoder(brain)
            proprio = ProprioceptionSensor(body)
            vision = VisionSensor(body) if uses_eyes else None
            walking_dns = [k for k in brain.dn_by_type if k.startswith(cfg.dn_prefixes)]
            active_mappings = sum(bool(set(ext + flex) & brain.motor_activation.keys())
                                  for _, _, _, ext, flex in
                                  BrainToBodyDecoder(brain, body.actuated_dof_objs, body.neutral_action).dof_mapping)
            print(f"[BANC] Найдены группы мотонейронов для {active_mappings} суставов ног; "
                  f"групп нисходящего сигнала: {len(walking_dns)}.")
        else:
            brain = SimpleNamespace(cfg=cfg, dt=env.dt, motor_activation={},
                                    left_steer_rate=0., right_steer_rate=0.)

        decoder = BrainToBodyDecoder(brain, body.actuated_dof_objs, body.neutral_action,
                                     physics_dt=env.dt)
        env.warmup(max(cfg.warmup_steps, round(0.06 / env.dt)))
        start = env.sim.mj_data.xpos[body.thorax_id].copy()
        pilot = FlightController(env) if args.mode == "flight" else None
        ground = GroundStabilizer(env) if neural else None
        habitat = HabitatController(env, decoder, scene) if scene else None
        print(f"[FlyLoop] Режим {args.mode}. Приводы: {len(body.actuated_dofs)} "
              f"(ноги: {len(decoder.dof_mapping)}, остальные: {len(body.extra_dofs)}).")
        if pilot:
            print("[FlyLoop] Полёт: крылья двигаются; подъёмная сила приближённая, без BANC.")

        alarm = Event() if habitat else None
        if scene:
            print(f"[Habitat] seed={seed}; еда={scene.food}; T — внешний стимул. Без BANC.")

        max_steps = round((args.seconds or (8.0 if scene else 5.0)) / env.dt) if args.headless or args.seconds else None
        vision_values = (0., 0.)
        state = "walking"
        measured = dict(max_height=float(start[2]), obstacle_contact_steps=0, step_count=0)
        min_up = 1.0
        inverted_steps = 0

        def one_step(index):
            nonlocal state, vision_values, min_up, inverted_steps
            if habitat:
                if alarm.is_set():
                    alarm.clear()
                    habitat.alarm()
                state = habitat.step()
            elif pilot:
                state = pilot.step()
            else:
                pos = env.sim.mj_data.xpos[body.thorax_id]
                yaw = heading(env.sim, body.thorax_id)
                # A short-range geometric cue, independent of the BANC optical input.
                turn = 0.
                for pole in env.obstacles:
                    offset = np.array([pole.x, pole.y]) - pos[:2]
                    dist = float(np.linalg.norm(offset))
                    bearing = wrap_angle(math.atan2(offset[1], offset[0]) - yaw)
                    if dist < 3.5 and abs(bearing) < 0.65:
                        turn += (-1 if bearing >= 0 else 1) * (1 - dist / 3.5)
                turn = float(np.clip(turn, -1, 1))
                if neural:
                    angles, velocities, loads = proprio.read(env.sim)
                    if vision is not None and index % cfg.vision_every == 0:
                        vision_values = vision.read(env.sim)
                    current = encoder.encode(angles, velocities, loads,
                                             vision_lr=vision_values,
                                             dn_drive_types=walking_dns if index >= cfg.dn_start_step else None)
                    for _ in range(cfg.brain_substeps):
                        brain.step(current)
                    action, _ = decoder.decode(leg_loads=loads, route_turn=turn)
                else:
                    action, _ = decoder.decode(drive_command=0.78, route_turn=turn)
                target = body_targets(body, action, env.sim.mj_data.time, turn=turn)
                if ground:
                    target = ground.apply(target)
                env.step(target)
                if ground:
                    state = ground.state
            data = env.sim.mj_data
            if neural:
                up = float(data.xmat[body.thorax_id, 8])
                min_up = min(min_up, up)
                inverted_steps += int(up < 0.0)
            measured["step_count"] += 1
            measured["max_height"] = max(measured["max_height"], float(data.xpos[body.thorax_id, 2]))
            if env.obstacle_contact():
                measured["obstacle_contact_steps"] += 1
            return state

        if args.headless:
            for index in range(max_steps):
                if one_step(index) == "landed" and args.seconds is None:
                    break
        else:
            import mujoco.viewer as viewer_api
            view_options = ({"key_callback": lambda key: alarm.set() if key == ord("T") else None}
                            if habitat else {})
            try:
                window = viewer_api.launch_passive(env.sim.mj_model, env.sim.mj_data, **view_options)
            except (RuntimeError, mujoco.FatalError) as error:
                raise ValueError(f"Не удалось открыть окно MuJoCo: {error}. "
                                 "Попробуй --window-backend native или --headless.") from error
            with window as viewer:
                with viewer.lock():
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                    viewer.cam.trackbodyid = body.thorax_id
                    viewer.cam.distance = 12.0
                    viewer.cam.elevation = -28.0
                    viewer.cam.azimuth = 145.0
                try:
                    play_in_viewer(viewer, one_step, dt=env.dt,
                                   fps=cfg.target_fps, max_steps=max_steps, rate=rate)
                except KeyboardInterrupt:
                    print("[FlyLoop] Остановлено пользователем.")
        finish = env.sim.mj_data.xpos[body.thorax_id].copy()
        measured.update(phase=state, initial_xyz=start.tolist(), final_xyz=finish.tolist())
        if habitat:
            measured.update(seed=seed, food_xy=list(scene.food), events=habitat.events,
                            min_food_distance=round(habitat.min_food_distance, 3),
                            escape_landings=habitat.landing_count)
        if neural:
            measured.update(max_tilt_deg=round(math.degrees(math.acos(max(-1., min(1., min_up)))), 2),
                            inverted_steps=inverted_steps)
        print(f"[FlyLoop] Итог: {measured}")
        return measured
    finally:
        if "pilot" in locals() and pilot is not None:
            pilot.clear()
        if "habitat" in locals() and habitat is not None:
            habitat.clear()
        if "ground" in locals() and ground is not None:
            ground.clear()
        env.close()


def main():
    parser = argument_parser()
    try:
        run(parser.parse_args())
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    except ModuleNotFoundError as error:
        if error.name not in {"mujoco", "numpy", "flygym", "torch", "scipy", "glfw", "OpenGL"}:
            raise
        parser.error(f"Не найден пакет {error.name}. Запусти ./scripts/setup.sh "
                     "и используй .venv/bin/python.")
    except KeyboardInterrupt:
        print("[FlyLoop] Остановлено пользователем.", file=sys.stderr)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
