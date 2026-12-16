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
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument(
        "--jog", action="store_true",
        help="Jog either TCP with the keyboard and save both measured home poses",
    )
    startup.add_argument("--init-head", action="store_true", help="Move the head to its target and exit")
    parser.add_argument("--head-yaw-deg", type=float, help="Override robot.head.yaw_deg for --init-head")
    parser.add_argument("--head-pitch-deg", type=float, help="Override robot.head.pitch_deg for --init-head")
    parser.add_argument(
        "--record-dir", type=Path,
        help="Save one jog session as numbered NPZ observations in a new directory",
    )
    args = parser.parse_args(argv)
    if not args.init_head and (args.head_yaw_deg is not None or args.head_pitch_deg is not None):
        parser.error("--head-yaw-deg and --head-pitch-deg require --init-head")
    if args.init_head and args.control_mode == "record_only":
        parser.error("--init-head requires execute mode")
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
