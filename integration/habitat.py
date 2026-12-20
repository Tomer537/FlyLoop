"""Experimental, stimulus-driven habitat over the existing MuJoCo body."""
from dataclasses import dataclass
import math

import mujoco
import numpy as np

from environment.world import Pillar
from integration.flight_control import FlightController, body_targets, heading, plan_path, wrap_angle
from integration.ground_control import GroundStabilizer
from integration.habitat_policy import HabitatPolicy


@dataclass(frozen=True)
class HabitatScene:
    food: tuple[float, float]
    obstacles: tuple[Pillar, ...]
    threat_delay: float | None = 1.8

    @classmethod
    def from_seed(cls, seed, food=None, threat_delay=1.8):
        rng = np.random.default_rng(seed)
        y = float(rng.choice([-1, 1]) * rng.uniform(.7, 2.0))
        poles = (Pillar("habitat_pillar", float(rng.uniform(3.7, 4.6)), y / 2),
                 Pillar("habitat_far", 12.5, -3.3))
        food = (8.5, y) if food is None else tuple(food)
        if len(food) != 2 or not all(math.isfinite(coord) for coord in food):
            raise ValueError("У еды должно быть две конечные координаты.")
        if threat_delay is not None and (not math.isfinite(threat_delay) or threat_delay < 0):
            raise ValueError("Задержка стимула должна быть конечной и неотрицательной.")
        for pole in poles:
            if math.hypot(food[0]-pole.x, food[1]-pole.y) < pole.radius + 2.25:
                raise ValueError("Еда должна быть дальше от столба.")
        if abs(food[0]) > 25 or abs(food[1]) > 25 or math.hypot(*food) < 2:
            raise ValueError("Поставь еду в пределах 25 мм и не ближе 2 мм от старта.")
        return cls(food, poles, threat_delay)

    def decorate(self, worldbody):
        worldbody.add_geom(name="habitat_food", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                           size=[.47], pos=[*self.food, .30],
                           rgba=[.22, .90, .28, 1], contype=0, conaffinity=0)
        marker = worldbody.add_body(name="habitat_alarm", mocap=True, pos=[0, 0, -10])
        marker.add_geom(name="habitat_threat", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                        size=[.88], rgba=[1, .14, .04, .8], contype=0, conaffinity=0)

    @property
    def threat(self):
        return np.asarray((self.food[0]+1.4, self.food[1]))


def within_clearance(start, obstacles, margin=2.15):
    return any(math.hypot(start[0] - pole.x, start[1] - pole.y) < pole.radius + margin
               for pole in obstacles)


def plan_ground_route(start, goal, obstacles, *, margin=2.15):
    """Plan a route, or cautiously retreat from an obstacle-clearance margin.

    Landing drift can leave the fly's centre just within the normal planner
    margin. Allow only increasing clearance from each such obstacle on the
    first segment, then immediately return to the original clearance rule.
    """
    try:
        return plan_path(start, goal, obstacles, margin=margin)
    except ValueError:
        pass

    start = np.asarray(start, dtype=float)
    circles = [(np.array((pole.x, pole.y)), pole.radius) for pole in obstacles]
    # Do not plan escape from inside the physical pillar itself.
    if any(np.linalg.norm(start - centre) <= radius for centre, radius in circles):
        return None
    if not any(np.linalg.norm(start - centre) < radius + margin for centre, radius in circles):
        return None

    for length in (.45, .90, 1.50, 2.40):
        for angle in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            delta = length * np.array([math.cos(angle), math.sin(angle)])
            dest = start + delta
            admissible = True
            for centre, radius in circles:
                offset = start - centre
                clear_radius = radius + margin
                if np.linalg.norm(offset) < clear_radius:
                    # Nonnegative derivative at start implies monotonically
                    # increasing radial distance along this straight segment.
                    if float(offset @ delta) < 0 or np.linalg.norm(dest - centre) < clear_radius + .35:
                        admissible = False
                        break
                else:
                    t = np.clip(float(-offset @ delta) / length**2, 0., 1.)
                    if np.linalg.norm(offset + t * delta) < clear_radius:
                        admissible = False
                        break
            if admissible:
                try:
                    return np.vstack((dest, plan_path(dest, goal, obstacles, margin=margin)))
                except ValueError:
                    continue
    return None


class HabitatController:
    def __init__(self, env, decoder, scene):
        self.env, self.decoder, self.scene = env, decoder, scene
        self.body, self.data, self.model = env.body, env.sim.mj_data, env.sim.mj_model
        self.root = self.body.thorax_id
        self.mass = float(self.model.body_subtreemass[self.root])
        self.ground = GroundStabilizer(env)
        self.policy = HabitatPolicy(env.dt, food_radius=1.7)
        self.vel = np.zeros(6)
        self.food = np.asarray(scene.food)
        self.threat_marker = int(self.model.body_mocapid[self.model.body("habitat_alarm").id])
        self.pulse_at = -math.inf
        self.pulse_origin = scene.threat
        self.auto_at = None
        self.auto_sent = False
        self.started = self.data.time
        self._reset_route()
        self.pilot = None
        self.events = []
        self.state = ""
        self.state_since = 0.
        self.min_food_distance = math.inf
        self.landing_count = 0

    def _reset_route(self):
        start = self.data.xpos[self.root, :2]
        self.route = plan_ground_route(start, self.food, self.env.obstacles)
        self.retreat_first = within_clearance(start, self.env.obstacles)
        self.waypoint = 0

    def clear(self):
        self.ground.clear()

    def _record(self, state, elapsed):
        if state != self.state:
            self.state, self.state_since = state, elapsed
            self.events.append((state, round(elapsed, 3)))
            labels = {"seek": "ищет еду", "feed": "кормится", "groom": "умывается передними лапами",
                      "rest": "отдыхает", "escape_takeoff": "взлёт", "escape_cruise": "уходит от стимула",
                      "escape_landing": "снижается", "escape_settling": "ставит лапы", "landed": "приземлилась",
                      "escape_blocked": "нет безопасного пути взлёта", "route_blocked": "нет безопасного пути к еде"}
            print(f"[Habitat] {elapsed:.2f} с: {labels.get(state, state)}", flush=True)
        return state

    def _escape_pilot(self, pos, threat):
        away = pos - threat
        angle = math.atan2(away[1], away[0]) if np.linalg.norm(away) > .01 else math.pi
        for offset in (0., .45, -.45, .90, -.90, 1.50, -1.50):
            dest = pos + 7. * np.asarray((math.cos(angle+offset), math.sin(angle+offset)))
            try:
                # Reject candidates using the same sensed starting point as the
                # ground step, then verify using the flight controller's forward state.
                plan_path(pos, dest, self.env.obstacles)
                return FlightController(self.env, goal=dest)
            except ValueError:
                continue
        return None

    def _walk(self, elapsed, decision, pos):
        body = self.body
        target = body.neutral_action.copy()
        goal_angle, drive = 0., 0.
        if decision == "seek":
            point = self.route[self.waypoint]
            arrival = .25 if self.retreat_first and self.waypoint == 0 else .75
            if np.linalg.norm(point - pos) < arrival and self.waypoint+1 < len(self.route):
                self.waypoint += 1
                point = self.route[self.waypoint]
            dx, dy = point - pos
            goal_angle = wrap_angle(math.atan2(dy, dx) - heading(self.env.sim, self.root))
            distance = np.linalg.norm(self.food - pos)
            drive = .69 * min(1., distance / 2.3) * max(.08, math.cos(goal_angle))**2
            target, _ = self.decoder.decode(drive_command=drive, route_turn=0.)
        age = elapsed - self.state_since
        if decision == "groom":
            # Keep four legs at their stance targets; sweep the two forelegs.
            envelope = min(1., age * 10.)
            stroke = math.sin(2 * math.pi * 6. * age)
            for leg in ("LF", "RF"):
                for idx in body.leg_dof_indices[leg]:
                    dof = body.actuated_dof_objs[idx]
                    seg = dof.child.name.split("_", 1)[1]
                    delta = {("coxa", "yaw"): -.23, ("trochanterfemur", "pitch"): -.38,
                             ("tibia", "pitch"): .38 + .20 * stroke,
                             ("tarsus1", "pitch"): -.22 * stroke}.get((seg, dof.axis.value), 0.)
                    target[idx] += envelope * delta
        target = self.ground.apply(body_targets(body, target, self.data.time,
                                                 turn=math.sin(goal_angle)))
        if decision == "seek" and self.ground.upright > .35:
            # Bounded yaw assistance supplements leg motion; does not translate the body.
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                     self.root, self.vel, 0)
            self.data.xfrc_applied[self.root, 5] = self.mass * np.clip(
                2150. * goal_angle - 85. * self.vel[2], -1400., 1400.)
        self.env.step(target)

    def alarm(self):
        """Place a brief nearby stimulus, not a command to take off."""
        if self.pilot is None and self.data.time - self.started - self.pulse_at >= .65:
            pos = self.data.xpos[self.root, :2].copy()
            yaw = heading(self.env.sim, self.root)
            self.pulse_origin = pos + 1.5 * np.asarray((math.cos(yaw), math.sin(yaw)))
            self.pulse_at = self.data.time - self.started

    def step(self):
        elapsed = self.data.time - self.started
        pos = self.data.xpos[self.root, :2].copy()
        distance = float(np.linalg.norm(self.food - pos))
        if self.scene.threat_delay is not None and not self.auto_sent:
            if self.auto_at is None and distance <= self.policy.food_radius:
                self.auto_at = elapsed + self.scene.threat_delay
            if self.auto_at is not None and elapsed >= self.auto_at:
                self.pulse_at, self.pulse_origin = elapsed, self.scene.threat
                self.auto_sent = True
        threat = self.pulse_origin
        active = self.pulse_at <= elapsed < self.pulse_at + .65
        self.data.mocap_pos[self.threat_marker] = [*threat, 2.1] if active else [0, 0, -10]
        self.min_food_distance = min(self.min_food_distance, distance)
        action = self.policy.step(food_distance=distance,
                                  threat_distance=float(np.linalg.norm(threat-pos)) if active else None,
                                  airborne=self.pilot is not None)
        if self.pilot is not None:
            phase = self.pilot.step()
            if phase == "landed":
                self.landing_count += 1
                self.pilot = None
                self._reset_route()
                return self._record("landed", elapsed)
            return self._record("escape_" + phase, elapsed)
        if action == "escape":
            self.pilot = self._escape_pilot(pos, threat)
            if self.pilot is not None:
                phase = self.pilot.step()
                return self._record("escape_" + phase, elapsed)
            self.policy.cancel_escape()
            self._record("escape_blocked", elapsed)
            self._walk(elapsed, "rest", pos)
            return "escape_blocked"
        if action == "seek" and self.route is None:
            self._record("route_blocked", elapsed)
            self._walk(elapsed, "rest", pos)
            return "route_blocked"
        self._record(action, elapsed)
        self._walk(elapsed, action, pos)
        return action
