import numpy as np
import mujoco
from flygym.anatomy import ActuatedDOFPreset, AxisOrder, JointPreset, Skeleton
from flygym.compose import ActuatorType, KinematicPosePreset
from flygym.compose.fly import NeuroMechFly
from nervous_system.motor_pathways import LEGS


def extract_leg_from_dof(dof_obj) -> str | None:
    """Извлекает код ноги (LF, LM, LH, RF, RM, RH) строго по префиксу сегмента child."""
    child_name = getattr(getattr(dof_obj, "child", None), "name", str(dof_obj)).lower()
    for leg in LEGS:
        if child_name.startswith(f"{leg.lower()}_"):
            return leg
    return None


class FlyBody:
    """Обёртка над моделью NeuroMechFly 2.0 и её индексными картами в MuJoCo."""

    def __init__(self, kp: float = 65.0, *, vision: bool = True):
        self.skeleton = Skeleton(
            joint_preset=JointPreset.ALL_BIOLOGICAL,
            axis_order=AxisOrder.ROLL_PITCH_YAW,
        )
        self.neutral_pose = KinematicPosePreset.NEUTRAL
        self.fly = NeuroMechFly()
        self.fly.add_joints(self.skeleton, neutral_pose=self.neutral_pose)

        leg_dofs = self.skeleton.get_actuated_dofs_from_preset(ActuatedDOFPreset.LEGS_ACTIVE_ONLY)
        self.fly.add_actuators(leg_dofs, actuator_type="position", kp=kp, neutral_input=self.neutral_pose)
        # Passive tarsal links and eyes are deliberately not given arbitrary drives.
        active_body = self.skeleton.get_actuated_dofs_from_preset(ActuatedDOFPreset.ALL)
        wings = [d for d in active_body if d.child.name.endswith("_wing")]
        posture = [d for d in active_body if any(tag in d.child.name for tag in
                   ("_head", "_abdomen", "_pedicel", "_haltere"))]
        # Walking presets use large damping and spring stiffness even for
        # unpowered wing axes. Tune these modeled joints for bounded motion.
        for dof in wings:
            joint = self.fly.jointdof_to_mjcfjoint[dof]
            joint.damping[0] = 0.006
            joint.stiffness[0] = 0.5
        self.fly.add_actuators(wings, actuator_type="position", kp=5.0, kv=0.006,
                               forcerange=(-7.0, 7.0), neutral_input=self.neutral_pose)
        self.fly.add_actuators(posture, actuator_type="position", kp=0.6, kv=0.002,
                               neutral_input=self.neutral_pose)
        if vision:
            self.fly.add_vision()
        self.fly.colorize()

        self.name = self.fly.name
        self.actuated_idx: np.ndarray | None = None
        self.actuated_dof_objs: list = []
        self.actuated_dofs: list[str] = []
        self.neutral_action: np.ndarray | None = None
        self.leg_dof_indices: dict[str, list[int]] = {}
        self.tarsus_ids: dict[str, int] = {}
        self.thorax_id: int | None = None
        self.extra_dofs: dict[int, tuple[str, str]] = {}
        self.control_low: np.ndarray | None = None
        self.control_high: np.ndarray | None = None

    def bind_simulation(self, sim) -> None:
        model = sim.mj_model
        sim.forward()
        qpos_by_dof = {str(d): i for i, d in enumerate(self.fly.get_jointdofs_order())}
        self.actuated_dof_objs = list(self.fly.get_actuated_jointdofs_order(ActuatorType.POSITION))
        self.actuated_dofs = [str(d) for d in self.actuated_dof_objs]
        self.actuated_idx = np.asarray([qpos_by_dof[d] for d in self.actuated_dofs], dtype=np.int32)
        self.neutral_action = sim.get_joint_angles(self.name)[self.actuated_idx].copy()

        self.leg_dof_indices = {leg: [] for leg in LEGS}
        self.extra_dofs = {}
        self.control_low = np.full(len(self.actuated_dofs), -np.inf)
        self.control_high = np.full(len(self.actuated_dofs), np.inf)
        # The flight wrench belongs on the fly subtree root, not a landmark.
        free_joints = np.flatnonzero(model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
        roots = [int(model.jnt_bodyid[j]) for j in free_joints
                 if model.joint(int(j)).name == self.name]
        if len(roots) != 1:
            raise RuntimeError(f"Expected one free body for {self.name}, found {len(roots)}")
        self.thorax_id = roots[0]

        for index, dof in enumerate(self.actuated_dof_objs):
            leg = extract_leg_from_dof(dof)
            if leg is not None:
                self.leg_dof_indices[leg].append(index)
            else:
                self.extra_dofs[index] = (dof.child.name, dof.axis.value)
            joint = model.joint(f"{self.name}/{dof.name}")
            if model.jnt_limited[joint.id]:
                self.control_low[index], self.control_high[index] = model.jnt_range[joint.id]

        for leg in LEGS:
            # Tarsus5 is the terminal foot of the bundled NeuroMechFly model.
            foot_name = f"{self.name}/{leg.lower()}_tarsus5"
            self.tarsus_ids[leg] = model.body(foot_name).id

    def limit(self, target: np.ndarray) -> np.ndarray:
        """Clamp targets to physical travel; MuJoCo retains passive joint dynamics."""
        return np.clip(target, self.control_low, self.control_high)
