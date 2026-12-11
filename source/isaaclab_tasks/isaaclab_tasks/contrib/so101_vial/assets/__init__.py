# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Paths to the vial-placement scene assets and external reset dataset."""

import os
from pathlib import Path

ASSET_ROOT = Path(__file__).parent
VIAL_USD = ASSET_ROOT / "workshop/vial.usda"
VIAL_LABELED_USD = ASSET_ROOT / "workshop/vial_labeled.usda"
RACK_USD = ASSET_ROOT / "workshop/rack.usda"
DESK_USD = ASSET_ROOT / "workshop/desk.usda"
RESET_DATASET = Path(
    os.environ.get(
        "ISAACLAB_VIAL_RESET_DATASET",
        Path.home() / ".cache/isaaclab/so101_vial/reset_poses.pt",
    )
)
