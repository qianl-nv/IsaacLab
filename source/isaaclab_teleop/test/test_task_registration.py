# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task registration through the teleoperation command-line workflows."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("workflow", "explicit_callback"),
    [
        (["teleop", "run"], False),
        (["teleop", "record"], True),
        (["teleop", "replay"], False),
    ],
    ids=["teleop-run", "teleop-record", "teleop-replay"],
)
def test_workflow_registers_task_before_preset_help(tmp_path, workflow, explicit_callback):
    """Task help must see the config supplied by registration, including explicit overrides."""
    (tmp_path / "registration_plugin.py").write_text(
        """
import argparse
import sys
import gymnasium as gym

task = "Isaac-WorkflowRegistration-Test"

def environment_config():
    return {}

def register_task():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--callback_option")
    args, remaining = parser.parse_known_args()
    assert args.callback_option == "example"
    gym.registry.pop(task, None)
    gym.register(task, entry_point="unused:Env", kwargs={"env_cfg_entry_point": environment_config})
    print("WORKFLOW_TASK_REGISTERED", flush=True)
    return remaining

if "--external_callback" not in sys.argv:
    gym.register(task, entry_point="unused:Env", kwargs={"task_registration_callback": register_task})
""",
        encoding="utf-8",
    )
    dist_info = tmp_path / "registration_plugin-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: registration-plugin\nVersion: 0.1\n", encoding="utf-8")
    (dist_info / "entry_points.txt").write_text(
        "[isaaclab.tasks]\nregistration_test = registration_plugin\n", encoding="utf-8"
    )
    args = [*workflow, "--task", "Isaac-WorkflowRegistration-Test", "--callback_option", "example", "--help"]
    if explicit_callback:
        args.extend(["--external_callback", "registration_plugin.register_task"])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-m", "isaaclab", *args], env=env, capture_output=True, text=True, check=False, timeout=120
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("WORKFLOW_TASK_REGISTERED") == 1
    assert "preset selection:" in result.stdout
    assert "Available: (none)" in " ".join(result.stdout.split())


@pytest.mark.parametrize(
    "script",
    [
        "scripts/environments/teleoperation/teleop_se3_agent.py",
        "scripts/tools/record_demos.py",
        "scripts/tools/replay_demos.py",
    ],
)
def test_task_registration_preserves_remaining_overrides(monkeypatch, script):
    """Callbacks may consume task arguments without losing launcher options or preset selections."""
    task_name = "Isaac-TeleopRegistration-Test"
    selections = ["physics=newton_mjwarp", "renderer=newton_warp", "--viz", "none", "env.seed=3"]
    argv = ["--task", task_name, "--device", "cpu", "--callback_option=42", *selections]
    observed_argv = []

    def register_task():
        observed_argv.append(sys.argv[1:])
        return selections

    gym.register(id=task_name, entry_point="unused:Env", kwargs={"task_registration_callback": register_task})
    path = Path(__file__).resolve().parents[3] / script
    monkeypatch.setattr(sys, "argv", [str(path), *argv])
    try:
        workflow = runpy.run_path(str(path), run_name="registration_test")
    finally:
        gym.registry.pop(task_name, None)

    assert workflow["args_cli"].task == task_name
    assert workflow["args_cli"].device == "cpu"
    assert observed_argv == [argv]
    assert sorted(sys.argv[1:]) == ["env.seed=3", "physics=newton_mjwarp", "renderer=newton_warp"]
