"""Shared obstacle geometry for simulation, navigation and verification."""
from dataclasses import dataclass

import mujoco
from flygym import Simulation
from flygym.anatomy import ContactBodiesPreset
from flygym.compose import ActuatorType, FlatGroundWorld
from flygym.utils.math import Rotation3D

from body.fly_model import FlyBody


@dataclass(frozen=True)
class Pillar:
    name: str
    x: float
    y: float
    radius: float = 0.55
    height: float = 3.0
    rgba: tuple = (0.25, 0.35, 0.55, 1.0)


PILLARS = (
    Pillar("pillar_left", 4.5, 1.4, rgba=(0.10, 0.10, 0.12, 1.0)),
    Pillar("pillar_right", 8.0, -1.8, rgba=(0.85, 0.20, 0.15, 1.0)),
    Pillar("pillar_far", 13.0, 1.2, rgba=(0.15, 0.55, 0.85, 1.0)),
)


class FlyWorld:
    def __init__(self, body: FlyBody, *, timestep=None, obstacles=PILLARS, decorate=None):
        self.body = body
        self.obstacles = tuple(obstacles)
        self.world = FlatGroundWorld()
        root = self.world.mjcf_root.worldbody
        for pillar in self.obstacles:
            b = root.add_body(name=pillar.name, pos=[pillar.x, pillar.y, pillar.height / 2])
            b.add_geom(
                name=pillar.name + "_geom",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[pillar.radius, pillar.height / 2, 0.0],
                rgba=pillar.rgba,
            )
        if decorate is not None:
            decorate(root)
        self.world.add_fly(
            body.fly, [0, 0, 0.85], Rotation3D(format="quat", values=[1, 0, 0, 0]),
            bodysegs_with_ground_contact=ContactBodiesPreset.LEGS_THORAX_ABDOMEN_HEAD,
        )
        self.sim = Simulation(self.world, timestep=timestep)
        self.sim.mj_model.vis.map.force = 1e-8
        self.body.bind_simulation(self.sim)
        self.obstacle_geom_ids = {
            self.sim.mj_model.geom(p.name + "_geom").id for p in self.obstacles
        }

    @property
    def dt(self) -> float:
        return float(self.sim.mj_model.opt.timestep)

    def warmup(self, steps: int = 200) -> None:
        for _ in range(steps):
            self.step(self.body.neutral_action)

    def step(self, target_action) -> None:
        self.sim.set_actuator_inputs(self.body.name, ActuatorType.POSITION, self.body.limit(target_action))
        self.sim.step()

    def obstacle_contact(self) -> bool:
        return any(
            c.geom1 in self.obstacle_geom_ids or c.geom2 in self.obstacle_geom_ids
            for c in self.sim.mj_data.contact
        )

    def close(self) -> None:
        self.sim.close()
