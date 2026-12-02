# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare reset-time deformable rendering with PhysX or Newton VBD.

Run from the Lab root, with the isaacsim and tetrahedralization extras installed::

    uv run python scripts/reproductions/repro_physx_deformable_reset_render.py \\
        --output /tmp/physx-deformable-reset

Add --physics newton_vbd for the Newton comparison with the same Isaac RTX camera,
or --hard-reset to use record_demos' simulation-reset sequence. The standard Lab
recorder saves reset_frames.hdf5; its first two RGB observations are also exported
as PNGs. No teleop device, robot, or downloaded assets are needed.
"""

import argparse
from pathlib import Path

import h5py
import torch
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
from isaaclab_isaacsim.sim.schemas import PhysxDeformableBodyCfg
from isaaclab_isaacsim.sim.spawners.materials import PhysxDeformableBodyMaterialCfg
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import AssetBaseCfg, DeformableObjectCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedEnvCfg, mdp
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim.schemas import OmniPhysicsDeformableBodyCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--hard-reset", action="store_true")
parser.add_argument("--reset-renders", type=int, default=1)
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_vbd"])
add_launcher_args(parser)
args = parser.parse_args()

EYE_W = (0.0, -1.5, 0.9)
TARGET_W = (0.0, 0.0, 0.3)
q_W_C = quat_from_matrix(
    create_rotation_matrix_from_view(torch.tensor([EYE_W]), torch.tensor([TARGET_W]), "Z", device="cpu")
)[0].tolist()


@configclass
class ResetSceneCfg(InteractiveSceneCfg):
    """A green deformable and a red rigid control, in zero gravity without contact."""

    filter_collisions = False
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=1500.0))
    soft = DeformableObjectCfg(
        prim_path="{ENV_REGEX_NS}/Soft",
        init_state=DeformableObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.3)),
        spawn=sim_utils.MeshCuboidCfg(
            size=(0.15, 0.15, 0.15),
            volume_deformable_props=[OmniPhysicsDeformableBodyCfg(), PhysxDeformableBodyCfg()],
            physics_material=PhysxDeformableBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.02, 0.7, 0.02)),
        ),
    )
    rigid = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Rigid",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.65)),
        spawn=sim_utils.CuboidCfg(
            size=(0.12, 0.12, 0.12),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.02, 0.02)),
        ),
    )
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        renderer_cfg=IsaacRtxRendererCfg(),
        offset=CameraCfg.OffsetCfg(pos=EYE_W, rot=tuple(q_W_C), convention="opengl"),
        width=640,
        height=480,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955),
    )


@configclass
class EmptyActionsCfg:
    """No control actions are needed for the freely floating cubes."""


@configclass
class CameraObservationsCfg(ObservationGroupCfg):
    """Raw camera observations saved by Lab's standard pre-step recorder."""

    concatenate_terms = False
    rgb = ObservationTermCfg(func=mdp.image_rgb, params={"sensor_cfg": SceneEntityCfg("camera"), "normalize": False})


def main():
    """Follow record_demos' reset, step, and export loop with empty actions."""
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = ManagerBasedEnvCfg(
        seed=42,
        sim=sim_utils.SimulationCfg(dt=1.0 / 120.0, gravity=(0.0, 0.0, 0.0), device=args.device),
        scene=ResetSceneCfg(num_envs=1, env_spacing=0.0),
        decimation=1,
        actions=EmptyActionsCfg(),
        observations={"policy": CameraObservationsCfg()},
        # Refresh RTX without advancing physics; this isolates the stale-geometry issue.
        num_rerenders_on_reset=args.reset_renders,
        events={
            "soft_reset": EventTermCfg(
                func=mdp.reset_nodal_state_uniform,
                mode="reset",
                params={"asset_cfg": SceneEntityCfg("soft"), "position_range": {}, "velocity_range": {}},
            ),
            "rigid_reset": EventTermCfg(
                func=mdp.reset_root_state_uniform,
                mode="reset",
                params={"asset_cfg": SceneEntityCfg("rigid"), "pose_range": {}, "velocity_range": {}},
            ),
        },
        recorders=ActionStateRecorderManagerCfg(
            dataset_export_dir_path=str(args.output),
            dataset_filename="reset_frames",
            export_in_record_pre_reset=False,
            record_post_step_processed_actions=None,  # No actuators produce processed actions.
        ),
    )
    if args.physics == "newton_vbd":
        from isaaclab_newton.sim.spawners.materials import NewtonDeformableBodyMaterialCfg  # noqa: PLC0415

        # Use Newton's deformable schema with equivalent density and elastic constants.
        material = cfg.scene.soft.spawn.physics_material
        cfg.scene.soft.spawn.volume_deformable_props = []
        cfg.scene.soft.spawn.physics_material = NewtonDeformableBodyMaterialCfg(
            density=material.density,
            k_mu=material.youngs_modulus / (2.0 * (1.0 + material.poissons_ratio)),
            k_lambda=material.youngs_modulus
            * material.poissons_ratio
            / ((1.0 + material.poissons_ratio) * (1.0 - 2.0 * material.poissons_ratio)),
        )
    with launch_simulation(cfg, args):
        from isaaclab.envs import ManagerBasedEnv  # noqa: PLC0415

        env = ManagerBasedEnv(cfg)
        try:
            actions = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
            env.reset()
            for _ in range(16):  # Warm up camera resources; discard these observations.
                env.step(actions)
            for x_W in (-0.25, 0.25, -0.15):
                env.event_manager.get_term_cfg("soft_reset").params["position_range"] = {"x": (x_W, x_W)}
                env.event_manager.get_term_cfg("rigid_reset").params["pose_range"] = {"x": (x_W, x_W)}
                if args.hard_reset:
                    env.sim.reset()
                env.recorder_manager.reset()
                env.reset()
                for _ in range(2):
                    env.step(actions)  # Records the reset observation, then the observation after one step.
                env.recorder_manager.export_episodes()
        finally:
            env.close()
        # Export after the recorder closes, before Kit shutdown can exit the process.
        with h5py.File(args.output / "reset_frames.hdf5", "r") as dataset:
            for name, episode in dataset["data"].items():
                for frame, rgb in enumerate(episode["obs/rgb"]):
                    Image.fromarray(rgb).save(args.output / f"{name}_frame_{frame}.png")


if __name__ == "__main__":
    main()
