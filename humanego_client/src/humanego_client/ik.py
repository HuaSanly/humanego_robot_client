from __future__ import annotations

from dataclasses import dataclass
import logging
import math

import numpy as np
import xml.etree.ElementTree as ET

from .transforms import validate_transform


LOG = logging.getLogger("humanego_client")


DAMIAO_JOINTS = (
    "ArmL02_Joint", "ArmL03_Joint", "ArmL04_Joint", "ArmL05_Joint",
    "ArmR02_Joint", "ArmR03_Joint", "ArmR04_Joint", "ArmR05_Joint",
)
FEETECH_JOINTS = (
    "Head02_Joint", "Head03_Joint", "ArmL06_Joint", "ArmL07_Joint",
    "ArmL08_Joint", "ArmR06_Joint", "ArmR07_Joint", "ArmR08_Joint",
)
WAIST_JOINTS = ("FoldingModularJoint02_Joint", "FoldingModularJoint03_Joint", "Trunk_Joint")
WAIST_ZERO_POSITION = (0.0, 0.0, 0.0)
RIGHT_ARM_JOINTS = ("ArmR02_Joint", "ArmR03_Joint", "ArmR04_Joint", "ArmR05_Joint",
                    "ArmR06_Joint", "ArmR07_Joint", "ArmR08_Joint")
LEFT_ARM_JOINTS = ("ArmL02_Joint", "ArmL03_Joint", "ArmL04_Joint", "ArmL05_Joint",
                   "ArmL06_Joint", "ArmL07_Joint", "ArmL08_Joint")
MOTOR_COMMAND_INDEX = {
    name: index
    for index, name in enumerate(WAIST_JOINTS + DAMIAO_JOINTS + FEETECH_JOINTS)
    if name in LEFT_ARM_JOINTS or name in RIGHT_ARM_JOINTS
}
LEFT_GRIPPER_COMMAND_INDEX = 19
RIGHT_GRIPPER_COMMAND_INDEX = 20
GRIPPER_FEEDBACK_INDEX = {"left": 8, "right": 9}
GRIPPER_COMMAND_INDEX = {"left": LEFT_GRIPPER_COMMAND_INDEX, "right": RIGHT_GRIPPER_COMMAND_INDEX}
IK_POSITION_RESIDUAL_TOLERANCE_M = 0.12
IK_ROTATION_RESIDUAL_TOLERANCE_RAD = 0.20
TCP_POSITION_TOLERANCE_M = 0.005
IK_JOINT_STEP_WEIGHT = 0.35
IK_POSITION_ONLY_JOINT_WEIGHT = 0.15


class TCPIKUnavailable(RuntimeError):
    """No joint candidate could be computed for this policy step."""


@dataclass(frozen=True)
class TCPIKSolution:
    joints: dict[str, float]
    T_base_from_ee: np.ndarray
    T_base_from_tcp: np.ndarray
    position_error_m: float
    rotation_error_rad: float
    position_only: bool


def joint_feedback_map(feedback: dict) -> dict[str, float]:
    positions = dict(zip(DAMIAO_JOINTS, feedback["damiao"].tolist()))
    positions.update(zip(FEETECH_JOINTS, feedback["feetech"][:8].tolist()))
    positions.update(zip(WAIST_JOINTS, WAIST_ZERO_POSITION))
    return positions


def motor_positions_from_feedback(feedback: dict, joint_targets: dict[str, float]) -> np.ndarray:
    command = np.concatenate((WAIST_ZERO_POSITION, feedback["damiao"], feedback["feetech"])).astype(np.float64)
    if command.shape != (21,) or not np.isfinite(command).all():
        raise ValueError("feedback must form a finite 21-motor vector")
    _apply_joint_targets(command, joint_targets)
    return command


def _apply_joint_targets(command: np.ndarray, joint_targets: dict[str, float]) -> None:
    for name, value in joint_targets.items():
        if name not in MOTOR_COMMAND_INDEX or not np.isfinite(value):
            raise ValueError(f"unsupported or invalid joint target {name}")
        command[MOTOR_COMMAND_INDEX[name]] = float(value)


def motor_command_from_feedback(feedback: dict, joint_targets: dict[str, float], gripper_closed: float,
                                gripper_open_angle: float) -> np.ndarray:
    return motor_command_from_feedback_multi(
        feedback, joint_targets, {"right": gripper_closed}, {"right": gripper_open_angle},
    )


def motor_command_from_feedback_multi(feedback: dict, joint_targets: dict[str, float],
                                      gripper_targets: dict[str, float],
                                      gripper_open_angles: dict[str, float]) -> np.ndarray:
    command = motor_positions_from_feedback(feedback, joint_targets)
    _apply_gripper_targets(command, gripper_targets, gripper_open_angles)
    return command


def _apply_gripper_targets(command: np.ndarray, gripper_targets: dict[str, float],
                           gripper_open_angles: dict[str, float]) -> None:
    for side, closed in gripper_targets.items():
        angle = gripper_open_angles[side]
        if closed not in (0.0, 1.0) or not math.isfinite(angle) or angle <= 0:
            raise ValueError(f"invalid {side} gripper target or calibration")
        command[GRIPPER_COMMAND_INDEX[side]] = (1.0 - closed) * angle


class MotorCommandHold:
    """Hold a feedback baseline or the last successfully sent motor command."""

    def __init__(self) -> None:
        self._command: np.ndarray | None = None

    @property
    def current(self) -> np.ndarray | None:
        return None if self._command is None else self._command.copy()

    def latch(self, feedback: dict, *, force: bool = False) -> np.ndarray:
        """Capture the initial feedback, replacing the baseline only when forced."""
        if self._command is None or force:
            self._command = motor_positions_from_feedback(feedback, {})
        return self._command.copy()

    def compose(self, feedback: dict, joint_targets: dict[str, float],
                gripper_targets: dict[str, float] | None = None,
                gripper_open_angles: dict[str, float] | None = None) -> np.ndarray:
        """Build a candidate without changing the held command."""
        command = self.current
        if command is None:
            command = motor_positions_from_feedback(feedback, {})
        _apply_joint_targets(command, joint_targets)
        if gripper_targets is not None:
            angles = {} if gripper_open_angles is None else gripper_open_angles
            _apply_gripper_targets(command, gripper_targets, angles)
        return command

    def commit(self, command: np.ndarray) -> None:
        if np.iscomplexobj(command):
            raise ValueError("command must be a finite 21-motor vector")
        positions = np.asarray(command, dtype=np.float64)
        if positions.shape != (21,) or not np.isfinite(positions).all():
            raise ValueError("command must be a finite 21-motor vector")
        self._command = positions.copy()


def urdf_chain_elements(urdf_path: str, base_link: str, tip_link: str) -> list[str]:
    root = ET.parse(urdf_path).getroot()
    parents = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        parents[child] = (parent, joint.get("name"))
    chain = []
    link = tip_link
    while link != base_link:
        if link not in parents:
            raise ValueError(f"URDF has no path from {base_link} to {tip_link}")
        parent, joint = parents[link]
        chain.append((joint, link))
        link = parent
    elements = [base_link]
    for joint, child in reversed(chain):
        elements.extend((joint, child))
    return elements


class ArmIK:
    """URDF-based FK and IK for one arm."""

    def __init__(
        self, urdf_path: str, base_link: str, tip_link: str, active_joint_names,
        *, side: str = "right",
    ):
        from ikpy.chain import Chain

        expected_joints = {"right": RIGHT_ARM_JOINTS, "left": LEFT_ARM_JOINTS}[side]
        if len(active_joint_names) != len(expected_joints) or set(active_joint_names) != set(expected_joints):
            raise ValueError(f"active_joint_names must name the seven {side} arm URDF joints")
        self.side = side
        elements = urdf_chain_elements(urdf_path, base_link, tip_link)
        self.chain = Chain.from_urdf_file(urdf_path, base_elements=elements)
        self.link_names = [getattr(link, "name", "") for link in self.chain.links]
        tip_joint_name = elements[-2]
        if tip_joint_name not in self.link_names:
            raise ValueError(f"IK chain does not include the joint leading to {tip_link}")
        tip_index = self.link_names.index(tip_joint_name)
        self.chain.links = self.chain.links[:tip_index + 1]
        self.chain._length = sum(link.length for link in self.chain.links)
        self.link_names = self.link_names[:tip_index + 1]
        self.active_joint_names = list(active_joint_names)
        missing = sorted(set(self.active_joint_names) - set(self.link_names))
        if missing:
            raise ValueError(f"{side} arm joints missing from IK chain: " + ", ".join(missing))
        self.active_indices = [self.link_names.index(name) for name in self.active_joint_names]
        self.chain.active_links_mask = np.asarray(
            [False] + [name in self.active_joint_names for name in self.link_names[1:]], dtype=bool
        )
        self.joint_limits = {name: tuple(map(float, self.chain.links[index].bounds))
                             for name, index in zip(self.active_joint_names, self.active_indices)}

    def _seed(self, joint_values: dict[str, float]) -> np.ndarray:
        seed = np.zeros(len(self.chain.links), dtype=np.float64)
        for index, name in enumerate(self.link_names):
            if name in joint_values:
                seed[index] = joint_values[name]
        return seed

    def forward(self, joint_values: dict[str, float]) -> np.ndarray:
        T = np.asarray(self.chain.forward_kinematics(self._seed(joint_values)), dtype=np.float64)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise RuntimeError("IKPy forward kinematics returned invalid pose")
        return T

    def solve_joint_target(self, T_base_from_ee: np.ndarray, current: dict[str, float]) -> dict[str, float]:
        """Return the finite IK solution within the URDF joint bounds."""
        target = np.asarray(T_base_from_ee, dtype=np.float64)
        if target.shape != (4, 4) or not np.isfinite(target).all():
            raise ValueError("IK target must be a finite 4x4 transform")
        seed = self._seed(current)
        for name, index in zip(self.active_joint_names, self.active_indices):
            low, high = self.joint_limits[name]
            measured = seed[index]
            if measured < low:
                seed[index] = math.nextafter(low, high)
            elif measured > high:
                seed[index] = math.nextafter(high, low)
            else:
                continue
            LOG.debug(
                "IK_SEED_CLAMPED joint=%s measured_rad=%.6f seed_rad=%.6f limits_rad=[%.6f, %.6f]",
                name, measured, seed[index], low, high,
            )
        solved = self.chain.inverse_kinematics_frame(target, initial_position=seed, orientation_mode="all")
        result = {}
        for name, index in zip(self.active_joint_names, self.active_indices):
            value = float(solved[index])
            if not np.isfinite(value):
                raise ValueError(f"IK result or joint limits are invalid for {name}")
            low, high = self.joint_limits[name]
            if not low <= value <= high:
                raise ValueError(
                    f"IK solution for {name} exceeds joint limits: "
                    f"target_rad={value:.4f} limits_rad=[{low:.4f}, {high:.4f}]"
                )
            result[name] = value
        return result

    def solve_tcp(
        self, T_base_from_target_tcp: np.ndarray, T_ee_from_tcp: np.ndarray,
        current: dict[str, float], max_delta_rad: float, *, previous: dict[str, float] | None = None,
    ) -> TCPIKSolution:
        """Optimize the policy's TCP directly under the existing joint bounds."""
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        target = validate_transform(T_base_from_target_tcp, "target TCP")
        tool = validate_transform(T_ee_from_tcp, "TCP transform")
        current_angles = np.array([current[name] for name in self.active_joint_names], dtype=np.float64)
        if not np.isfinite(current_angles).all() or math.isnan(max_delta_rad) or max_delta_rad < 0:
            raise ValueError("TCP IK requires finite joint feedback and a nonnegative joint delta limit")
        urdf_lower, urdf_upper = np.array([self.joint_limits[name] for name in self.active_joint_names]).T
        lower = np.maximum(urdf_lower, current_angles - max_delta_rad)
        upper = np.minimum(urdf_upper, current_angles + max_delta_rad)
        if np.any(lower > upper):
            raise TCPIKUnavailable("empty_joint_bounds")

        reference = (
            current_angles if previous is None
            else np.array([previous[name] for name in self.active_joint_names], dtype=np.float64)
        )
        if previous is not None:
            previous_lower = np.maximum(lower, reference - max_delta_rad)
            previous_upper = np.minimum(upper, reference + max_delta_rad)
            if np.all(previous_lower <= previous_upper):
                lower, upper = previous_lower, previous_upper
        reference = np.clip(reference, lower, upper)
        # SciPy requires strict bounds for variables. Joints with a single
        # allowed angle stay fixed at that angle during both solves.
        free = lower < upper
        full_seed = self._seed(current)
        target_rotation_transpose = target[:3, :3].T

        def evaluate(variables):
            angles = reference.copy()
            angles[free] = variables
            full = full_seed.copy()
            full[self.active_indices] = angles
            ee = self.chain.forward_kinematics(full)
            return angles, ee, ee @ tool

        def position_residual(tcp):
            return (tcp[:3, 3] - target[:3, 3]) / TCP_POSITION_TOLERANCE_M

        def rotation_residual(tcp):
            return Rotation.from_matrix(target_rotation_transpose @ tcp[:3, :3]).as_rotvec()

        def weighted_residual(variables):
            angles, _, tcp = evaluate(variables)
            return np.concatenate((
                position_residual(tcp),
                0.25 * rotation_residual(tcp) / IK_ROTATION_RESIDUAL_TOLERANCE_RAD,
                IK_JOINT_STEP_WEIGHT * (angles[free] - reference[free]) / 0.25,
            ))

        def position_only_residual(variables):
            angles, _, tcp = evaluate(variables)
            return np.concatenate((
                position_residual(tcp),
                IK_POSITION_ONLY_JOINT_WEIGHT * (angles[free] - reference[free]) / 0.25,
            ))

        variables = reference[free]
        bounds = (lower[free], upper[free])
        if variables.size:
            variables = least_squares(weighted_residual, variables, bounds=bounds, max_nfev=24).x
        angles, ee, tcp = evaluate(variables)
        position_error = float(np.linalg.norm(tcp[:3, 3] - target[:3, 3]))
        position_only = bool(variables.size and position_error > TCP_POSITION_TOLERANCE_M)
        if position_only:
            variables = least_squares(
                position_only_residual,
                variables, bounds=bounds, max_nfev=12,
            ).x
            angles, ee, tcp = evaluate(variables)
            position_error = float(np.linalg.norm(tcp[:3, 3] - target[:3, 3]))
        if not np.isfinite(angles).all() or not np.isfinite(tcp).all():
            raise TCPIKUnavailable("nonfinite_tcp_solution")
        if np.any(angles < lower) or np.any(angles > upper):
            raise TCPIKUnavailable("joint_solution_outside_bounds")
        return TCPIKSolution(
            joints=dict(zip(self.active_joint_names, map(float, angles), strict=True)),
            T_base_from_ee=ee,
            T_base_from_tcp=tcp,
            position_error_m=position_error,
            rotation_error_rad=float(np.linalg.norm(rotation_residual(tcp))),
            position_only=position_only,
        )

    def solve_tcp_pose(
        self, T_base_from_target_tcp: np.ndarray, T_ee_from_tcp: np.ndarray,
        current: dict[str, float], max_delta_rad: float, *,
        position_tolerance_m: float = 0.03, rotation_tolerance_rad: float = 0.20,
    ) -> TCPIKSolution:
        """Solve directly for an exact TCP pose (both position and orientation) for jogging."""
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        target = validate_transform(T_base_from_target_tcp, "target TCP")
        tool = validate_transform(T_ee_from_tcp, "TCP transform")
        current_angles = np.array([current[name] for name in self.active_joint_names], dtype=np.float64)
        if not np.isfinite(current_angles).all() or math.isnan(max_delta_rad) or max_delta_rad < 0:
            raise ValueError("TCP IK requires finite joint feedback and a nonnegative joint delta limit")
        urdf_lower, urdf_upper = np.array([self.joint_limits[name] for name in self.active_joint_names]).T
        if np.any(urdf_lower > urdf_upper):
            raise ValueError("TCP IK URDF joint limits are invalid")
        seed = np.clip(current_angles, urdf_lower, urdf_upper)
        lower = np.maximum(urdf_lower, seed - max_delta_rad)
        upper = np.minimum(urdf_upper, seed + max_delta_rad)
        free = lower < upper
        full_seed = self._seed(current)
        target_rotation_transpose = target[:3, :3].T

        def evaluate(variables):
            angles = seed.copy()
            angles[free] = variables
            full = full_seed.copy()
            full[self.active_indices] = angles
            ee = self.chain.forward_kinematics(full)
            return angles, ee, ee @ tool

        def rotation_error_vec(tcp):
            return Rotation.from_matrix(target_rotation_transpose @ tcp[:3, :3]).as_rotvec()

        def residual(variables):
            angles, _, tcp = evaluate(variables)
            return np.concatenate((
                (tcp[:3, 3] - target[:3, 3]) / 0.001,
                rotation_error_vec(tcp) / 0.005,
                0.02 * (angles[free] - seed[free]),
            ))

        variables = seed[free]
        if variables.size:
            variables = least_squares(residual, variables, bounds=(lower[free], upper[free]), max_nfev=100).x
        angles, ee, tcp = evaluate(variables)
        position_error = float(np.linalg.norm(tcp[:3, 3] - target[:3, 3]))
        rotation_error = float(np.linalg.norm(rotation_error_vec(tcp)))
        if not np.isfinite(angles).all() or not np.isfinite(tcp).all():
            raise ValueError("TCP IK produced a non-finite solution")
        if np.any(angles < lower) or np.any(angles > upper):
            raise ValueError("TCP IK solution exceeded joint bounds")
        if position_error > position_tolerance_m or rotation_error > rotation_tolerance_rad:
            raise RuntimeError(
                "TCP IK residual too large: "
                f"pos={position_error * 1000:.2f} mm (limit={position_tolerance_m * 1000:.1f} mm) "
                f"rot={math.degrees(rotation_error):.2f} deg (limit={math.degrees(rotation_tolerance_rad):.2f} deg)"
            )
        return TCPIKSolution(
            joints=dict(zip(self.active_joint_names, map(float, angles), strict=True)),
            T_base_from_ee=ee,
            T_base_from_tcp=tcp,
            position_error_m=position_error,
            rotation_error_rad=rotation_error,
            position_only=False,
        )

    def solve(
        self, T_base_from_ee: np.ndarray, current: dict[str, float], max_delta_rad: float,
        *, position_tolerance_m: float = IK_POSITION_RESIDUAL_TOLERANCE_M, report_solution=None,
    ) -> dict[str, float]:
        result = self.solve_joint_target(T_base_from_ee, current)
        for name, value in result.items():
            if abs(value - current[name]) > max_delta_rad:
                delta = abs(value - current[name])
                raise ValueError(
                    f"IK solution for {name} exceeds per-step joint limit: "
                    f"delta_rad={delta:.4f} limit_rad={max_delta_rad:.4f}"
                )
        actual = self.forward({**current, **result})
        target = np.asarray(T_base_from_ee, dtype=np.float64)
        pos_error = np.linalg.norm(actual[:3, 3] - target[:3, 3])
        rot_delta = actual[:3, :3].T @ target[:3, :3]
        rot_error = np.arccos(np.clip((np.trace(rot_delta) - 1.0) / 2.0, -1.0, 1.0))
        if report_solution is not None:
            report_solution(
                T_base_from_target_ee=target.tolist(),
                T_base_from_solved_ee=actual.tolist(),
                position_error_m=float(pos_error),
                rotation_error_rad=float(rot_error),
                position_tolerance_m=position_tolerance_m,
                rotation_tolerance_rad=IK_ROTATION_RESIDUAL_TOLERANCE_RAD,
            )
        if pos_error > position_tolerance_m or rot_error > IK_ROTATION_RESIDUAL_TOLERANCE_RAD:
            raise RuntimeError(
                "IK residual too large: "
                f"position={pos_error:.4f}m (limit={position_tolerance_m:.4f}m) "
                f"rotation={rot_error:.4f}rad (limit={IK_ROTATION_RESIDUAL_TOLERANCE_RAD:.4f}rad)"
            )
        return result


class RightArmIK(ArmIK):
    """Right-arm kinematics for policy control."""

    def __init__(self, urdf_path: str, base_link: str, tip_link: str, active_joint_names: list[str]):
        super().__init__(urdf_path, base_link, tip_link, active_joint_names)


class URDFFrameFK:
    """Forward kinematics from a robot base to any URDF frame on its chain."""

    def __init__(self, urdf_path: str, base_link: str, frame_link: str):
        root = ET.parse(urdf_path).getroot()
        if frame_link == base_link:
            links = {link.get("name") for link in root.findall("link")}
            if base_link not in links:
                raise ValueError(f"URDF has no link named {base_link}")
            self.chain = None
            self.link_names = [base_link]
            self.required_joints = set()
            return

        from ikpy.chain import Chain

        elements = urdf_chain_elements(urdf_path, base_link, frame_link)
        self.chain = Chain.from_urdf_file(urdf_path, base_elements=elements)
        self.link_names = [getattr(link, "name", "") for link in self.chain.links]
        tip_joint_name = elements[-2]
        if tip_joint_name not in self.link_names:
            raise ValueError(f"FK chain does not include the joint leading to {frame_link}")
        tip_index = self.link_names.index(tip_joint_name)
        self.chain.links = self.chain.links[:tip_index + 1]
        self.chain._length = sum(link.length for link in self.chain.links)
        self.link_names = self.link_names[:tip_index + 1]
        joint_types = {joint.get("name"): joint.get("type") for joint in root.findall("joint")}
        chain_joints = {name for name in self.link_names[1:] if name in joint_types}
        self.required_joints = {
            name for name in chain_joints if joint_types[name] != "fixed"
        }

    def forward(self, joint_values: dict[str, float]) -> np.ndarray:
        if self.chain is None:
            return np.eye(4, dtype=np.float64)
        missing = self.required_joints - joint_values.keys()
        if missing:
            raise ValueError("missing FK feedback for: " + ", ".join(sorted(missing)))
        seed = np.zeros(len(self.chain.links), dtype=np.float64)
        for index, name in enumerate(self.link_names):
            if name in joint_values:
                seed[index] = joint_values[name]
        T = np.asarray(self.chain.forward_kinematics(seed), dtype=np.float64)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise RuntimeError("URDF frame forward kinematics returned invalid pose")
        return T
