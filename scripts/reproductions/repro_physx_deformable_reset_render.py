# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Capture PhysX deformable reset geometry before and after one physics step.

Run from the Lab root, with the isaacsim and tetrahedralization extras installed::

    uv run python scripts/reproductions/repro_physx_deformable_reset_render.py \\
        --output /tmp/physx-deformable-reset

Add --hard-reset to also call sim.reset() before each episode reset. No Arena,
robot, policy, remote assets, or simulation-source modifications are required.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
from isaaclab_isaacsim.sim.schemas import PhysxDeformableBodyCfg
from isaaclab_isaacsim.sim.spawners.materials import PhysxDeformableBodyMaterialCfg
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import AssetBaseCfg, DeformableObjectCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim.schemas import OmniPhysicsDeformableBodyCfg
from isaaclab.utils import configclass, instantiate
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--hard-reset", action="store_true")
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx"])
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


def capture(sim, scene, label):
    """Render without stepping, then save pixels and read back native physics state."""
    sim.render()  # Advance render generation, avoiding the stale RTX-camera cache issue.
    scene["camera"].update(0.0, force_recompute=True)
    rgb = scene["camera"].data.output["rgb"].torch[0, ..., :3].cpu().numpy()
    Image.fromarray(rgb).save(args.output / f"{label}.png")
    colors = rgb.astype(float)
    record = {"label": label, "physics_step": sim.get_physics_step_count()}
    for name, channel in (("soft", 1), ("rigid", 0)):
        other_channels = [index for index in range(3) if index != channel]
        mask = (colors[..., channel] > 40) & (colors[..., channel] > 1.5 * colors[..., other_channels].max(axis=-1))
        rows, columns = np.nonzero(mask)
        record[f"{name}_pixels"] = len(rows)
        record[f"{name}_image_center_px"] = [float(columns.mean()), float(rows.mean())] if len(rows) else None
    record["soft_center_W"] = scene["soft"].root_view.get_simulation_nodal_positions().numpy()[0].mean(axis=0).tolist()
    record["rigid_position_W"] = scene["rigid"].root_view.get_transforms().numpy()[0, :3].tolist()
    print(json.dumps(record), flush=True)
    return record


def main():
    """Compare three reset captures with extra render-only and one-step controls."""
    args.output.mkdir(parents=True, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, gravity=(0.0, 0.0, 0.0), device=args.device)
    scene_cfg = ResetSceneCfg(num_envs=1, env_spacing=0.0)
    records = []
    comparisons = []
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = instantiate(scene_cfg)
        sim.reset()
        # Warm up camera resources before testing reset-time geometry publication.
        for _ in range(16):
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_cfg.dt)
            _ = scene["camera"].data.output["rgb"]
        for episode, x_W in enumerate((-0.25, 0.25, -0.15), start=1):
            records.append(capture(sim, scene, f"episode_{episode}_before_reset"))
            if args.hard_reset:
                sim.reset()
            nodal_state = scene["soft"].data.default_nodal_state_w.torch.clone()
            nodal_state[..., 0] += x_W
            nodal_state[..., 3:] = 0.0
            scene["soft"].write_nodal_state_to_sim_index(nodal_state)
            rigid_pose = scene["rigid"].data.default_root_pose.torch.clone()
            rigid_pose[:, 0] += x_W
            scene["rigid"].write_root_link_pose_to_sim_index(root_pose=rigid_pose)
            scene["rigid"].write_root_com_velocity_to_sim_index(
                root_velocity=scene["rigid"].data.default_root_vel.torch
            )
            scene.reset()
            scene.write_data_to_sim()
            sim.forward()
            before_step = scene["soft"].root_view.get_simulation_nodal_positions().numpy().copy()
            np.testing.assert_allclose(before_step, nodal_state[..., :3].cpu().numpy(), atol=1e-6)
            reset_record = capture(sim, scene, f"episode_{episode}_reset_frame_0")
            records.append(reset_record)
            for repeat in range(1, 4):
                records.append(capture(sim, scene, f"episode_{episode}_extra_render_{repeat}"))
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_cfg.dt)
            step_record = capture(sim, scene, f"episode_{episode}_after_one_step")
            records.append(step_record)
            after_step = scene["soft"].root_view.get_simulation_nodal_positions().numpy()
            comparison = {
                "episode": episode,
                "reset_translation_x_m": x_W,
                "max_node_movement_after_step_m": float(np.linalg.norm(after_step - before_step, axis=-1).max()),
            }
            for name in ("soft", "rigid"):
                first = reset_record[f"{name}_image_center_px"]
                last = step_record[f"{name}_image_center_px"]
                assert first is not None and last is not None, f"{name} is not visible in both captures"
                comparison[f"{name}_reset_image_error_px"] = float(np.linalg.norm(np.subtract(first, last)))
            comparisons.append(comparison)
            print(json.dumps(comparison), flush=True)
        report = {
            "hard_reset": args.hard_reset,
            "versions": {name: version(name) for name in ("isaaclab", "isaacsim", "warp-lang", "torch")},
            "records": records,
            "comparisons": comparisons,
        }
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
