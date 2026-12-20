"""Deterministic simulator control. Lift is a force proxy, not CFD."""
import heapq
import math
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from configs.sim_config import SimConfig
from integration.brain_to_body import BrainToBodyDecoder


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def plan_path(start, goal, obstacles, margin=2.15):
    """Visibility graph around inflated pillar footprints; route includes goal, not start."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    circles = [(np.array((p.x, p.y)), p.radius + margin) for p in obstacles]
    nodes = [start, goal]
    for center, radius in circles:
        for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            point = center + 1.13 * radius * np.array([np.cos(angle), np.sin(angle)])
            if all(np.linalg.norm(point - c) > r for c, r in circles):
                nodes.append(point)

    def clear(a, b):
        delta = b - a
        d2 = float(delta @ delta)
        for center, radius in circles:
            t = np.clip((center - a) @ delta / d2, 0, 1) if d2 else 0
            if np.linalg.norm(a + t * delta - center) < radius:
                return False
        return True

    queue = [(0.0, 0)]
    dist = {0: 0.0}
    prev = {}
    while queue:
        cost, i = heapq.heappop(queue)
        if cost != dist[i]:
            continue
        if i == 1:
            break
        for j, b in enumerate(nodes):
            if i == j or not clear(nodes[i], b):
                continue
            candidate = cost + float(np.linalg.norm(b - nodes[i]))
            if candidate < dist.get(j, math.inf):
                dist[j], prev[j] = candidate, i
                heapq.heappush(queue, (candidate, j))

    if 1 not in prev:
        raise ValueError("No obstacle-free route for the requested fly clearance.")
    route, j = [], 1
    while j:
        route.append(nodes[j])
        j = prev[j]
    return np.asarray(route[::-1])


def heading(sim, body_id):
    rotation = sim.mj_data.xmat[body_id].reshape(3, 3)
    return math.atan2(rotation[1, 0], rotation[0, 0])


def body_targets(body, target, time, *, turn=0.0, airborne=0.0):
    """Bounded procedural posture on top of existing leg targets."""
    target = target.copy()
    wing_phase = 2 * math.pi * 140.0 * time
    body_phase = 2 * math.pi * 6.0 * time
    turn = float(np.clip(turn, -1, 1))
    airborne = float(np.clip(airborne, 0, 1))
    for index, (segment, axis) in body.extra_dofs.items():
        side = -1.0 if segment.startswith("r_") else 1.0
        delta = 0.0
        if segment.endswith("_wing"):
            # The right anatomical axes already mirror the left. The
            # model's "roll" axis is near vertical in the folded pose,
            # so drive the sweep there, with smaller lift and feathering.
            if axis == "roll":
                delta = airborne * (-1.30 + .55 * math.sin(wing_phase))
            elif axis == "yaw":
                delta = airborne * (.12 + .14 * math.cos(wing_phase))
            elif axis == "pitch":
                delta = airborne * .18 * math.sin(wing_phase + .65)
        elif segment.endswith("_head"):
            if axis == "yaw":
                delta = 0.38 * turn
            elif axis == "pitch":
                delta = airborne * -0.10 + 0.03 * math.sin(body_phase)
            elif axis == "roll":
                delta = -0.10 * turn
        elif "_abdomen" in segment:
            if axis == "yaw":
                delta = -0.07 * turn
            elif axis == "pitch":
                delta = -0.13 * airborne + 0.035 * math.sin(body_phase)
            elif axis == "roll":
                delta = 0.025 * math.cos(body_phase)
        elif segment.endswith("_pedicel"):
            delta = side * 0.035 * math.sin(body_phase + 0.35)
        elif segment.endswith("_haltere"):
            delta = side * airborne * 0.18 * math.sin(wing_phase + math.pi)
        target[index] += delta
    return body.limit(target)


def smoothstep(value):
    t = float(np.clip(value, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def tucked_legs(body):
    """Fold all six legs toward the thorax in this model's mirrored axes."""
    offsets = {
        ("coxa", "pitch"): -.12,
        ("trochanterfemur", "pitch"): -.42,
        ("tibia", "pitch"): .28,
        ("tarsus1", "pitch"): -.10,
    }
    target = body.neutral_action.copy()
    for leg, indexes in body.leg_dof_indices.items():
        rear = leg.endswith("H")
        for index in indexes:
            dof = body.actuated_dof_objs[index]
            segment = dof.child.name.split("_", 1)[1]
            axis = dof.axis.value
            delta = offsets.get((segment, axis), 0.0)
            if (segment, axis) == ("coxa", "roll"):
                delta = .18 if rear else -.18
            elif (segment, axis) == ("coxa", "yaw"):
                delta = -.25 if rear else -.12
            elif (segment, axis) == ("trochanterfemur", "roll"):
                delta = .15 if rear else -.16
            target[index] += delta
    return body.limit(target)


class FlightController:
    cruise_height = 4.5
    speed = 10.0  # mm/s

    def __init__(self, env, goal=(17.0, 0.0)):
        self.env = env
        self.sim = env.sim
        self.root = env.body.thorax_id
        self.sim.forward()
        pos = self.sim.mj_data.xpos[self.root].copy()
        self.start = pos.copy()
        self.route = plan_path(pos[:2], np.asarray(goal), env.obstacles)
        self.waypoint = 0
        self.phase = "takeoff"
        self.yaw = heading(self.sim, self.root)
        self.seconds_in_phase = 0.0
        self.mass = float(self.sim.mj_model.body_subtreemass[self.root])
        self.vel = np.zeros(6)
        self.air_pose = tucked_legs(env.body)
        self.bank = np.zeros(2)
        self.gait_elapsed = 0.0
        self.touchdown_time = 0.0
        self.floor = self.sim.mj_model.geom("ground_plane").id
        self.feet = set(env.body.tarsus_ids.values())
        procedural = SimpleNamespace(cfg=SimConfig(), dt=env.dt, motor_activation={},
                                     left_steer_rate=0., right_steer_rate=0.)
        self.gait = BrainToBodyDecoder(procedural, env.body.actuated_dof_objs,
                                       env.body.neutral_action, physics_dt=env.dt)

    def clear(self):
        self.sim.mj_data.xfrc_applied[self.root] = 0

    def _feet_on_ground(self):
        model = self.sim.mj_model
        supported = set()
        for contact in self.sim.mj_data.contact:
            a, b = contact.geom1, contact.geom2
            if a == self.floor or b == self.floor:
                body_id = int(model.geom_bodyid[b if a == self.floor else a])
                if body_id in self.feet:
                    supported.add(body_id)
        return len(supported)

    def _walk(self, data, pos):
        self.clear()
        yaw = heading(self.sim, self.root)
        turn = 0.0
        for pillar in self.env.obstacles:
            offset = np.array([pillar.x, pillar.y]) - pos[:2]
            distance = np.linalg.norm(offset)
            bearing = wrap_angle(math.atan2(offset[1], offset[0]) - yaw)
            if distance < 3.5 and abs(bearing) < .75:
                turn += (-1 if bearing >= 0 else 1) * (1 - distance / 3.5)
        turn = float(np.clip(turn, -1.0, 1.0))
        drive = .78 * smoothstep(self.gait_elapsed / .19)
        self.gait_elapsed += self.env.dt
        action, _ = self.gait.decode(drive_command=drive, route_turn=turn)
        self.env.step(body_targets(self.env.body, action, data.time, turn=turn))

    def step(self):
        model, data = self.sim.mj_model, self.sim.mj_data
        pos = data.xpos[self.root].copy()
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, self.root, self.vel, 0)
        angular, linear = self.vel[:3], self.vel[3:]
        self.seconds_in_phase += self.env.dt
        waypoint = self.route[self.waypoint]
        if self.phase == "takeoff" and pos[2] >= self.cruise_height - 0.25:
            self.phase, self.seconds_in_phase = "cruise", 0.0
        if self.phase == "cruise" and np.linalg.norm(pos[:2] - waypoint) < 0.45:
            if self.waypoint + 1 < len(self.route):
                self.waypoint += 1
                waypoint = self.route[self.waypoint]
            else:
                self.phase, self.seconds_in_phase = "landing", 0.0

        goal = np.r_[waypoint, self.cruise_height]
        wing, tuck = 1.0, 1.0
        if self.phase == "takeoff":
            goal[:2] = self.start[:2]
            wing = smoothstep(self.seconds_in_phase / .16)
            tuck = smoothstep((pos[2] - self.start[2] - .12) / 1.15)
        elif self.phase == "landing":
            goal[2] = max(self.start[2] + .10, self.cruise_height - 4.2 * self.seconds_in_phase)
            tuck = smoothstep((pos[2] - self.start[2] - .35) / 1.9)
            wing = .35 + .65 * tuck
            if goal[2] <= self.start[2] + .101 and pos[2] <= self.start[2] + .25:
                self.phase, self.seconds_in_phase = "settling", 0.0
        elif self.phase == "settling":
            # Aim slightly below standing height, letting the floor bear the
            # load as air assistance is smoothly faded out.
            goal[2] = self.start[2] - .10
            tuck = 0.0
            wing = .35 * (1.0 - smoothstep(self.seconds_in_phase / .20))
            self.touchdown_time = (self.touchdown_time + self.env.dt
                                   if self._feet_on_ground() >= 3 else 0.0)
            if self.seconds_in_phase >= .25 and self.touchdown_time >= .035:
                self.phase = "landed"
        if self.phase == "landed":
            self._walk(data, pos)
            return self.phase

        xy = goal[:2] - pos[:2]
        speed_factor = min(1.0, self.speed / max(np.linalg.norm(xy) * 7.0, 1e-6))
        desired_v = np.r_[xy * 7.0 * speed_factor, np.clip((goal[2] - pos[2]) * 12.0, -16, 22)]
        acc = np.clip((desired_v - linear) * np.array((46.0, 46.0, 58.0)), -2800.0, 2800.0)
        if self.phase == "cruise" and np.linalg.norm(xy) > 0.7:
            desired_yaw = math.atan2(xy[1], xy[0])
            self.yaw += np.clip(wrap_angle(desired_yaw - self.yaw), -8 * self.env.dt, 8 * self.env.dt)
        current = Rotation.from_matrix(data.xmat[self.root].reshape(3, 3))
        # Forward movement dips the nose; lateral acceleration gives a
        # modest coordinated bank. Both ease back to level before touchdown.
        cos_yaw, sin_yaw = math.cos(self.yaw), math.sin(self.yaw)
        forward = cos_yaw * acc[0] + sin_yaw * acc[1]
        lateral = -sin_yaw * acc[0] + cos_yaw * acc[1]
        tilt = np.clip(np.array((-lateral, forward)) * .0016, -.28, .28)
        level = tuck if self.phase in ("cruise", "landing") else 0.0
        self.bank += (level * tilt - self.bank) * (-math.expm1(-self.env.dt / .07))
        desired = Rotation.from_euler("ZYX", (self.yaw, self.bank[1], self.bank[0]))
        rot_error = (desired * current.inv()).as_rotvec()

        # The wrench is applied as a world-frame force at the thorax COM.
        # Cancel its lever arm about the subtree COM before stabilizing attitude.
        assistance = 1.0 if self.phase != "settling" else 1.0 - smoothstep(self.seconds_in_phase / .25)
        force = self.mass * assistance * (acc - model.opt.gravity)
        arm = data.xipos[self.root] - data.subtree_com[self.root]
        torque = self.mass * np.clip(2600.0 * rot_error - 75.0 * angular, -8500, 8500)
        data.xfrc_applied[self.root, :3] = force
        data.xfrc_applied[self.root, 3:] = assistance * torque - np.cross(arm, force)
        neutral = self.env.body.neutral_action
        leg_pose = neutral + tuck * (self.air_pose - neutral)
        pose = body_targets(self.env.body, leg_pose, data.time,
                            turn=wrap_angle(self.yaw - heading(self.sim, self.root)), airborne=wing)
        self.env.step(pose)
        return self.phase
