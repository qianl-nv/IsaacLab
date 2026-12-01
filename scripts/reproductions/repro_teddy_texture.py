# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare the original teddy material under PhysX and Newton with the same Isaac RTX camera.

Run from the Lab root with its isaacsim and tetrahedralization extras installed::

    uv run --no-sync python scripts/reproductions/repro_teddy_texture.py \\
        --physics isaacsim_physx --output /tmp/teddy/physx
    uv run --no-sync python scripts/reproductions/repro_teddy_texture.py \\
        --physics newton_vbd --output /tmp/teddy/newton
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import torch
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import AssetBaseCfg, DeformableObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass, instantiate
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--physics", choices=["isaacsim_physx", "newton_vbd"], required=True)
parser.add_argument("--output", type=Path, required=True)
add_launcher_args(parser)
args = parser.parse_args()

if args.physics == "newton_vbd":
    from isaaclab_newton.sim.spawners.materials import NewtonDeformableBodyMaterialCfg

    body_props = []
    material = NewtonDeformableBodyMaterialCfg()
else:
    from isaaclab_isaacsim.sim.schemas import PhysxDeformableBodyCfg
    from isaaclab_isaacsim.sim.spawners.materials import PhysxDeformableBodyMaterialCfg

    from isaaclab.sim.schemas import OmniPhysicsDeformableBodyCfg

    body_props = [OmniPhysicsDeformableBodyCfg(), PhysxDeformableBodyCfg()]
    material = PhysxDeformableBodyMaterialCfg()

USD_PATH = f"{ISAACLAB_NUCLEUS_DIR}/Objects/Teddy_Bear/teddy_bear.usd"
EYE_W = (0.30, -0.38, 0.24)
TARGET_W = (0.0, 0.0, 0.10)
q_W_C = quat_from_matrix(
    create_rotation_matrix_from_view(torch.tensor([EYE_W]), torch.tensor([TARGET_W]), "Z", device="cpu")
)[0].tolist()


@configclass
class TeddySceneCfg(InteractiveSceneCfg):
    """One textured teddy and one camera; no robot, policy, contacts, or randomization."""

    filter_collisions = False
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    teddy = DeformableObjectCfg(
        prim_path="{ENV_REGEX_NS}/Teddy",
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD_PATH,
            scale=(0.01, 0.01, 0.01),
            volume_deformable_props=body_props,
            physics_material=material,
            visual_material=None,  # Preserve the USD's textured material on both backends.
        ),
    )
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        renderer_cfg=IsaacRtxRendererCfg(),
        offset=CameraCfg.OffsetCfg(pos=EYE_W, rot=tuple(q_W_C), convention="opengl"),
        width=800,
        height=800,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.01, 10.0)),
    )


def mesh_metadata(root):
    """Read mesh topology and primvar lengths without changing the stage."""
    from pxr import Usd, UsdGeom

    records = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        records.append(
            {
                "path": str(prim.GetPath()),
                "points": len(mesh.GetPointsAttr().Get() or []),
                "faces": len(mesh.GetFaceVertexCountsAttr().Get() or []),
                "face_corners": len(mesh.GetFaceVertexIndicesAttr().Get() or []),
                "normals": len(mesh.GetNormalsAttr().Get() or []),
                "normals_interpolation": str(mesh.GetNormalsInterpolation()),
                "uv_values": len(uv.Get() or []) if uv else 0,
                "uv_indices": len(uv.GetIndices() or []) if uv else 0,
                "uv_interpolation": str(uv.GetInterpolation()) if uv else None,
            }
        )
    return records


def main():
    """Save the two sampled frames and their original/spawned mesh metadata."""
    args.output.mkdir(parents=True, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, gravity=(0.0, 0.0, 0.0), device=args.device)
    scene_cfg = TeddySceneCfg(num_envs=1, env_spacing=0.0)
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args):
        from pxr import Usd

        sim = sim_utils.SimulationContext(sim_cfg)
        source_stage = Usd.Stage.Open(USD_PATH)
        source_meshes = mesh_metadata(source_stage.GetPseudoRoot())
        scene = instantiate(scene_cfg)
        sim.reset()
        for step in range(32):
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_cfg.dt)
            if step in (15, 31):
                rgb = scene["camera"].data.output["rgb"].torch[0, ..., :3].cpu().numpy()
                Image.fromarray(rgb).save(args.output / f"frame_{step + 1:03d}.png")
        report = {
            "physics": args.physics,
            "renderer": "isaac_rtx",
            "usd_path": USD_PATH,
            "camera_eye_W": EYE_W,
            "camera_target_W": TARGET_W,
            "versions": {name: version(name) for name in ("isaaclab", "isaacsim", "newton", "warp-lang")},
            "source_meshes": source_meshes,
            "spawned_meshes": mesh_metadata(sim_utils.get_current_stage().GetPrimAtPath("/World/envs/env_0/Teddy")),
        }
        (args.output / "mesh_metadata.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
