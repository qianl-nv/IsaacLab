# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The SO-101 vial task on MDP2, preserving its state-policy interface."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from . import mdp2_terms as terms
from .env_cfg import PhysicsCfg, SO101SceneCfg


def make_task(training: bool = True):
    """Compose robot controls, original task measurements, milestones, and episode outcomes."""
    robot, vial, rack = (mdp2.Entity(name) for name in ("robot", "vial", "rack"))
    origins = mdp2.Entity("scene").env_origins
    scene = {"robot": robot, "vial": vial, "rack": rack, "env_origins": origins}
    contacts = {name: mdp2.Entity(name) for name in ("fixed_jaw_contact", "moving_jaw_contact")}
    initial = {name: mdp2.term_state("events.reset_dataset", name) for name in ("initial_grasped", "initial_lifted")}
    flags = {
        "grasped": mdp2.progress.grasp.done,
        "lifted": mdp2.progress.lift.done,
        "inserted": mdp2.progress.insert.done,
        **initial,
    }
    physical = mdp2.quantities.physical
    measurements = mdp2.TaskCfg(
        quantities={
            "physical": mdp2.Quantity(terms.physical_conditions, inputs={**scene, **contacts}),
            "holding": mdp2.Quantity(
                terms.condition, inputs={"values": physical, "initial": initial["initial_grasped"]}, params={"index": 0}
            ),
            "cleared": mdp2.Quantity(
                terms.condition, inputs={"values": physical, "initial": initial["initial_lifted"]}, params={"index": 1}
            ),
            "inserted": mdp2.Quantity(terms.condition, inputs={"values": physical}, params={"index": 2}),
            "seated": mdp2.Quantity(terms.condition, inputs={"values": physical}, params={"index": 3}),
            "reset_phase": mdp2.Quantity(
                mdp.value, inputs={"value": mdp2.term_state("events.reset_dataset", "phase")}, record=True
            ),
            "dropped": mdp2.Quantity(
                terms.vial_dropped,
                inputs={
                    "robot": robot,
                    "vial": vial,
                    "lifted": mdp2.progress.lift.done,
                    "initial_lifted": initial["initial_lifted"],
                },
            ),
            "outside_bounds": mdp2.Quantity(terms.vial_out_of_bounds, inputs={"vial": vial, "env_origins": origins}),
        }
    )
    policy_inputs = {**scene, **contacts, **flags, "last_action": mdp2.last_action}
    # Match the manager-based action term order and relative-to-measured-position semantics.
    arm = robot.joints("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
    gripper = robot.joints("gripper")
    common = mdp2.TaskCfg(
        actions={
            "arm_action": mdp2.DirectAction(robot.joint_pos_target, subset=arm, scale=0.033, offset=robot.joint_pos),
            "gripper_action": mdp2.DirectAction(
                robot.joint_pos_target, subset=gripper, scale=0.02, offset=robot.joint_pos
            ),
        },
        observations={
            "policy": {
                "state": mdp2.Observation(terms.actor_state, inputs=policy_inputs, params={"privileged": False})
            },
            "critic": {
                "state": mdp2.Observation(terms.critic_state, inputs=policy_inputs, params={"privileged": True})
            },
        },
        events={
            "startup_physics": mdp2.Event(
                terms.startup_randomization,
                inputs={"env_origins": origins},
                outputs={"robot": robot, "vial": vial, "rack": rack},
                params={"training": training},
                mode=mdp2.EventMode.STARTUP,
            ),
            "reset_dataset": mdp2.Event(
                terms.dataset_reset,
                inputs={"env_origins": origins},
                outputs={"robot": robot, "vial": vial, "rack": rack},
                params={"training": training},
            ),
        },
        rewards={
            "approach_progress": mdp2.Reward(terms.approach, inputs={**scene, **flags}, weight=1.0),
            "held_goal": mdp2.Reward(terms.transport, inputs={**scene, **flags}, weight=0.1),
            "milestones": mdp2.Reward(terms.milestones, inputs=flags, weight=10.0),
            "success": mdp2.Reward(
                mdp2.Term(torch=lambda value: value.float()),
                inputs={"value": mdp2.progress.place.done},
                weight=200.0,
            ),
            "vial_lost": mdp2.Reward(
                mdp2.Term(torch=lambda dropped, outside: ((dropped > 0) | (outside > 0)).float()),
                inputs={"dropped": mdp2.quantities.dropped, "outside": mdp2.quantities.outside_bounds},
                weight=-50.0,
            ),
            "action_rate": mdp2.Reward(terms.action_rate, inputs={"action": mdp2.last_action}, weight=-0.002),
            "joint_velocity": mdp2.Reward(
                mdp2.Term(torch=lambda joint_vel: joint_vel.square().sum(-1)),
                inputs={"joint_vel": robot.joint_vel},
                weight=-0.0002,
            ),
            "joint_limits": mdp2.Reward(
                terms.joint_limits,
                inputs={"joint_pos": robot.joint_pos, "limits": robot.soft_joint_pos_limits},
                weight=-1.0,
            ),
        },
        terminations={
            "success": mdp2.Termination(mdp.is_true, inputs={"value": mdp2.progress.place.done}),
            "vial_dropped": mdp2.Termination(mdp.is_positive, inputs={"value": mdp2.quantities.dropped}),
            "vial_out_of_bounds": mdp2.Termination(mdp.is_positive, inputs={"value": mdp2.quantities.outside_bounds}),
            "unstable_robot": mdp2.Termination(terms.unstable_robot, inputs={"robot": robot}),
            "time_out": mdp2.TimeLimit(episode_length_s=20.0),
        },
    )
    return mdp2.compose(
        common,
        measurements,
        grasp=mdp2.Milestone(mdp2.quantities.holding, hold=2, tracked=True),
        lift=mdp2.Milestone(mdp2.quantities.cleared, tracked=True),
        insert=mdp2.Milestone(mdp2.quantities.inserted, tracked=True),
        place=mdp2.Milestone(mdp2.quantities.seated, hold=10),
    )


@configclass
class SO101VialMDP2EnvCfg(MDP2RLEnvCfg):
    """State-only MDP2 counterpart; dataset sampling runs outside CUDA graph capture."""

    scene: SO101SceneCfg = SO101SceneCfg(num_envs=4096, env_spacing=0.9, replicate_physics=True)
    sim = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=4,
        physics=PhysicsCfg(),
        default_visualizer_cfg=VisualizerCfg(eye=(0.64, 0.0, 0.36), lookat=(0.19, 0.02, 0.075)),
    )
    task = make_task(training=True)
    decimation: int = 4
    compute_final_obs: bool = True

    def play_mode(self):
        """Evaluate complete episodes from the home rows with nominal material and mass."""
        self.task = make_task(training=False)
