from __future__ import annotations

import argparse
from pathlib import Path

from .config import ARM_MODES, configured_sides


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parents[2] / "config" / "client.yaml",
    )
    parser.add_argument("--control-mode", choices=("record_only", "execute"))
    parser.add_argument("--arm-mode", choices=ARM_MODES)
    parser.add_argument(
        "--jog", action="store_true",
        help="Jog either TCP with the keyboard and save both measured home poses",
    )
    parser.add_argument(
        "--record-dir", type=Path,
        help="Save one jog session as numbered NPZ observations in a new directory",
    )
    args = parser.parse_args(argv)
    if args.record_dir is not None and not args.jog:
        parser.error("--record-dir requires --jog")
    if args.record_dir is not None and args.control_mode is None:
        parser.error("--record-dir requires an explicit --control-mode")
    return args


def apply_control_mode(config, control_mode):
    if control_mode is not None:
        config["control"]["mode"] = control_mode
    return config


def apply_arm_mode(config, arm_mode):
    if arm_mode is not None:
        configured_sides(arm_mode)
        config["server"]["arm_mode"] = arm_mode
    return config
