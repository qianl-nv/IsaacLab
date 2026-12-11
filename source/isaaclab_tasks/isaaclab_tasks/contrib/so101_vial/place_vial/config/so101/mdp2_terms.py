# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP2 state-policy terms sharing the tutorial's geometry and reset distribution."""

from types import SimpleNamespace

import torch
from isaaclab_experimental.mdp2 import State, Term

from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, subtract_frame_transforms

from ....assets import RESET_DATASET
from ...mdp import observations as task_obs
from ...mdp import task
from ...mdp.events import ResetFromDataset
from ...mdp.geometry import (
    RACK_HOLE_CENTERS,
    constant_like,
    hole_relative_positions,
    inside_bounds,
    symmetric_axial_keypoint_error,
)
from ...mdp.rewards import HELD_INSERTION_TARGET
from ...reset.curriculum import ALL_PHASES, CANONICAL_START


class SceneBindings(dict):
    """Scene entities needed by the shared tutorial geometry and dataset helpers."""

    def __init__(self, robot, vial, rack, env_origins, **sensors):
        super().__init__(robot=robot, vial=vial, rack=rack)
        self.env_origins = env_origins
        self.sensors = sensors


def task_view(robot, vial, rack, env_origins, **sensors):
    """Bind the native scene data to the shared geometry helpers."""
    return SimpleNamespace(
        scene=SceneBindings(robot, vial, rack, env_origins, **sensors),
        num_envs=env_origins.shape[0],
        device=env_origins.device,
    )


def reset_dataset(mask, robot, vial, rack, env_origins, initial_grasped, initial_lifted, phase, cache, training):
    """Apply the original dataset reset outside capture, retaining its phase metadata."""
    if "reset" not in cache:
        view = task_view(robot, vial, rack, env_origins)
        cfg = EventTermCfg(
            params={
                "dataset_path": str(RESET_DATASET),
                "phase_weights": ALL_PHASES if training else CANONICAL_START,
            }
        )
        cache["view"] = view
        cache["reset"] = ResetFromDataset(cfg, view)
    ids = mask.nonzero().flatten()
    if ids.numel() == 0:
        return
    reset = cache["reset"]
    view = cache["view"]
    reset(
        view,
        ids,
        str(RESET_DATASET),
        ALL_PHASES if training else CANONICAL_START,
        sequential=not training,
    )
    initial_grasped[ids] = view._so101_reset_grasped[ids].float()
    initial_lifted[ids] = view._so101_reset_lifted[ids].float()
    phase[ids] = reset.states["phase"][view._so101_reset_row[ids]].float()


dataset_reset = Term(
    torch=reset_dataset,
    state={
        "initial_grasped": State(persistent=True),
        "initial_lifted": State(persistent=True),
        "phase": State(persistent=True),
    },
    capturable=False,
)


def startup_physics(mask, robot, vial, rack, env_origins, training):
    """Reuse the tutorial's startup material and mass distributions outside capture."""
    from isaaclab.envs.mdp.events import randomize_rigid_body_mass, randomize_rigid_body_material
    from isaaclab.sim import SimulationContext

    from .env_cfg import VIAL_FRICTION_RANGE

    view = task_view(robot, vial, rack, env_origins)
    for values in (
        RACK_HOLE_CENTERS,
        task.SEATED_LOWER,
        task.SEATED_UPPER,
        (0.0, 0.0, 1.0),
        task.FIXED_FINGERTIP_OFFSET,
        task.MOVING_FINGERTIP_OFFSET,
        task.VIAL_GRASP_OFFSET,
        HELD_INSERTION_TARGET,
        (1.0, 2.0, 4.0),
        (-0.55, -0.62, -0.01),
        (0.45, 0.62, 1.0),
    ):
        constant_like(env_origins, values)
    view.sim = SimulationContext.instance()
    view.cfg = SimpleNamespace(sim=view.sim.cfg)
    friction = VIAL_FRICTION_RANGE if training else (0.7, 0.7)
    material_params = {
        "asset_cfg": SceneEntityCfg("vial"),
        "static_friction_range": friction,
        "dynamic_friction_range": friction,
        "restitution_range": (0.0, 0.02) if training else (0.0, 0.0),
        "num_buckets": 32,
    }
    mass_params = {
        "asset_cfg": SceneEntityCfg("vial"),
        "operation": "abs",
        "mass_distribution_params": (0.015, 0.025) if training else (0.020, 0.020),
    }
    for cls, params in ((randomize_rigid_body_material, material_params), (randomize_rigid_body_mass, mass_params)):
        params["asset_cfg"].resolve(view.scene)
        cfg = EventTermCfg(func=cls, params=params)
        term = cls(cfg, view)
        term(view, None, **cfg.params)


startup_randomization = Term(torch=startup_physics, capturable=False)


def conditions(robot, vial, rack, env_origins, fixed_jaw_contact, moving_jaw_contact):
    """Measure grasp, clearance, insertion and stable released seating using the original geometry."""
    view = task_view(
        robot,
        vial,
        rack,
        env_origins,
        fixed_jaw_contact=fixed_jaw_contact,
        moving_jaw_contact=moving_jaw_contact,
    )
    position, _, lowest = task.vial_in_rack(view)
    upright = task.vial_upright(view) > task.UPRIGHT_ALIGNMENT
    fixed, moving = task.jaw_contacts(view)
    holding = fixed & moving & (task.vial_height(view) > task.VIAL_REST_HEIGHT + 0.006)
    cleared = lowest >= task.RACK_CLEARANCE_HEIGHT
    inserted = (
        (task.nearest_hole_distance(position) < task.INSERTION_RADIUS) & (lowest < task.RACK_RIM_HEIGHT) & upright
    )
    still = (vial.data.root_lin_vel_w.torch.norm(dim=-1) < 0.06) & (vial.data.root_ang_vel_w.torch.norm(dim=-1) < 0.8)
    released = ~(fixed | moving) & (task.gripper_openness(view) > 0.2)
    seated = inside_bounds(hole_relative_positions(position), task.SEATED_LOWER, task.SEATED_UPPER).any(-1)
    return torch.stack((holding, cleared, inserted, seated & upright & released & still), dim=-1).float()


physical_conditions = Term(torch=conditions, shape=("worlds", 4))


def condition_column(values, index, initial=None):
    value = values[:, index]
    return value if initial is None else torch.maximum(value, initial)


condition = Term(torch=condition_column)


def flag_observation(grasped, lifted, inserted, initial_grasped, initial_lifted):
    return torch.stack((torch.maximum(grasped, initial_grasped), torch.maximum(lifted, initial_lifted), inserted), -1)


progress_flags = Term(torch=flag_observation, shape=("worlds", 3))


def state_observation(
    robot,
    vial,
    rack,
    env_origins,
    last_action,
    privileged,
    fixed_jaw_contact,
    moving_jaw_contact,
    grasped,
    lifted,
    inserted,
    initial_grasped,
    initial_lifted,
    cache,
):
    """Preserve the teacher's 60 actor inputs and 63 critic inputs, including term order."""
    from .env_cfg import JOINTS

    flags = flag_observation(grasped, lifted, inserted, initial_grasped, initial_lifted)
    if "joint_ids" not in cache:
        cache["joint_ids"] = torch.tensor(
            robot.find_joints(JOINTS, preserve_order=True)[0], device=env_origins.device, dtype=torch.long
        )
    ids = cache["joint_ids"]
    view = task_view(
        robot,
        vial,
        rack,
        env_origins,
        fixed_jaw_contact=fixed_jaw_contact,
        moving_jaw_contact=moving_jaw_contact,
    )
    root_p = robot.data.root_link_pos_w.torch
    root_q = robot.data.root_link_quat_w.torch

    def body_state(asset, body_id):
        t_R_B, q_R_B = subtract_frame_transforms(
            root_p, root_q, asset.data.body_pos_w.torch[:, body_id], asset.data.body_quat_w.torch[:, body_id]
        )
        return torch.cat(
            (
                t_R_B,
                q_R_B,
                quat_apply_inverse(root_q, asset.data.body_lin_vel_w.torch[:, body_id]),
                quat_apply_inverse(root_q, asset.data.body_ang_vel_w.torch[:, body_id]),
            ),
            -1,
        )

    result = torch.cat(
        (
            robot.data.joint_pos.torch[:, ids],
            robot.data.joint_vel.torch[:, ids],
            robot.data.joint_pos_target.torch[:, ids],
            last_action,
            body_state(robot, robot.find_bodies("gripper")[0][0]),
            body_state(vial, 0),
            task.vial_in_rack(view)[0],
            task_obs.placement_features(view),
            flags,
        ),
        -1,
    )
    if privileged:
        result = torch.cat((result, task_obs.jaw_contact_flags(view)), -1)
    return result


actor_state = Term(torch=state_observation, shape=("worlds", 60))
critic_state = Term(torch=state_observation, shape=("worlds", 63))


def approach_reward(robot, vial, rack, env_origins, grasped, initial_grasped, previous):
    view = task_view(robot, vial, rack, env_origins)
    distance = (task.grasp_center_w(view) - task.vial_grasp_point_w(view)).norm(dim=-1)
    value = ((previous - distance) / 0.01).clamp(-1.0, 1.0).nan_to_num(0.0)
    previous.copy_(distance)
    return torch.where((grasped > 0) | (initial_grasped > 0), 0.0, value)


approach = Term(torch=approach_reward, state={"previous": State(initial=float("nan"))})


def transport_reward(robot, vial, rack, env_origins, grasped, initial_grasped, inserted):
    view = task_view(robot, vial, rack, env_origins)
    position, axis, _ = task.vial_in_rack(view)
    error = symmetric_axial_keypoint_error(
        hole_relative_positions(position),
        axis[:, None],
        constant_like(position, HELD_INSERTION_TARGET),
        constant_like(position, (0.0, 0.0, 1.0)),
        task.VIAL_AXIS_MIN,
        task.VIAL_AXIS_MAX,
    ).amin(-1)
    return torch.where(((grasped > 0) | (initial_grasped > 0)) & (inserted == 0), torch.exp(-error / 0.10), 0.0)


transport = Term(torch=transport_reward)


def milestone_reward(grasped, lifted, inserted, initial_grasped, initial_lifted, paid, started):
    flags = flag_observation(grasped, lifted, inserted, initial_grasped, initial_lifted)
    reward = ((flags > 0) & (paid == 0)).float().mul(constant_like(flags, (1.0, 2.0, 4.0))).sum(-1)
    reward = torch.where(started > 0, reward, 0.0)
    paid.copy_(flags)
    started.fill_(1.0)
    return reward


milestones = Term(torch=milestone_reward, state={"paid": State(shape=("worlds", 3)), "started": State()})


def action_rate_reward(action, previous):
    value = (action - previous).square().sum(-1)
    previous.copy_(action)
    return value


action_rate = Term(torch=action_rate_reward, state={"previous": State(shape=("worlds", 6))})


def joint_limits_reward(joint_pos, limits):
    return ((limits[..., 0] - joint_pos).clamp_min(0.0) + (joint_pos - limits[..., 1]).clamp_min(0.0)).sum(-1)


joint_limits = Term(torch=joint_limits_reward)


def dropped(robot, vial, lifted, initial_lifted):
    return ((lifted > 0) | (initial_lifted > 0)) & (
        vial.data.root_pos_w.torch[:, 2] - robot.data.root_link_pos_w.torch[:, 2] < 0.004
    )


vial_dropped = Term(torch=dropped)


def outside_bounds(vial, env_origins):
    pose, vel = vial.data.root_link_pose_w.torch, vial.data.root_com_vel_w.torch
    t_E_V = pose[:, :3] - env_origins
    return (
        ~torch.isfinite(pose).all(-1)
        | ~torch.isfinite(vel).all(-1)
        | (t_E_V < constant_like(t_E_V, (-0.55, -0.62, -0.01))).any(-1)
        | (t_E_V > constant_like(t_E_V, (0.45, 0.62, 1.0))).any(-1)
    )


vial_out_of_bounds = Term(torch=outside_bounds)


def unstable(robot):
    return (robot.data.joint_vel.torch.abs() > 2.0 * robot.data.joint_vel_limits.torch).any(-1)


unstable_robot = Term(torch=unstable)
