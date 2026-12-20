"""Deterministic simulator control. Lift is a force proxy, not CFD."""
import heapq
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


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
            # Mirrored wingbeats are mechanical actuator inputs. The flight
            # controller models averaged lift separately.
            if axis == "yaw":
                delta = side * airborne * (0.72 + 0.58 * math.sin(wing_phase))
            elif axis == "roll":
                delta = side * airborne * (0.11 + 0.18 * math.cos(wing_phase))
            elif axis == "pitch":
                delta = airborne * 0.14 * math.sin(wing_phase + 0.65)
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

    def clear(self):
        self.sim.mj_data.xfrc_applied[self.root] = 0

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
        wing = 1.0
        if self.phase == "takeoff":
            goal[:2] = self.start[:2]
            wing = min(1.0, 0.30 + self.seconds_in_phase * 10)
        elif self.phase == "landing":
            goal[2] = max(self.start[2] + 0.08, self.cruise_height - 5.0 * self.seconds_in_phase)
            wing = float(np.clip((goal[2] - self.start[2]) / 2.0, 0.15, 1.0))
            if goal[2] <= self.start[2] + 0.081 and abs(pos[2] - goal[2]) < 0.18:
                self.phase, self.seconds_in_phase = "settling", 0.0
        elif self.phase == "settling":
            goal[2] = self.start[2]
            wing = max(0.0, .35 - self.seconds_in_phase * 1.8)
            if self.seconds_in_phase >= 0.25:
                self.phase = "landed"
        if self.phase == "landed":
            self.clear()
            self.env.step(self.env.body.neutral_action)
            return self.phase

        xy = goal[:2] - pos[:2]
        speed_factor = min(1.0, self.speed / max(np.linalg.norm(xy) * 7.0, 1e-6))
        desired_v = np.r_[xy * 7.0 * speed_factor, np.clip((goal[2] - pos[2]) * 12.0, -16, 22)]
        acc = np.clip((desired_v - linear) * np.array((46.0, 46.0, 58.0)), -2800.0, 2800.0)
        if self.phase == "cruise" and np.linalg.norm(xy) > 0.7:
            desired_yaw = math.atan2(xy[1], xy[0])
            self.yaw += np.clip(wrap_angle(desired_yaw - self.yaw), -8 * self.env.dt, 8 * self.env.dt)
        current = Rotation.from_matrix(data.xmat[self.root].reshape(3, 3))
        desired = Rotation.from_euler("z", self.yaw)
        rot_error = (desired * current.inv()).as_rotvec()

        # The wrench is applied as a world-frame force at the thorax COM.
        # Cancel its lever arm about the subtree COM before stabilizing attitude.
        gravity_fraction = 1.0 if self.phase != "settling" else max(0.0, 1 - self.seconds_in_phase * 4)
        force = self.mass * (acc - gravity_fraction * model.opt.gravity)
        arm = data.xipos[self.root] - data.subtree_com[self.root]
        torque = self.mass * np.clip(2600.0 * rot_error - 75.0 * angular, -8500, 8500)
        data.xfrc_applied[self.root, :3] = force
        data.xfrc_applied[self.root, 3:] = torque - np.cross(arm, force)
        pose = body_targets(self.env.body, self.env.body.neutral_action, data.time,
                            turn=wrap_angle(self.yaw - heading(self.sim, self.root)), airborne=wing)
        self.env.step(pose)
        return self.phase
