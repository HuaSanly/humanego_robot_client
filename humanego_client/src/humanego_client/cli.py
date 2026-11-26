from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--control-mode", choices=("record_only", "execute"))
    parser.add_argument("--log-level", choices=("INFO", "DEBUG"), default="INFO")
    parser.add_argument(
        "--trace-dir", type=Path,
        help="Save inference logs under this directory (default: client runs/client_logs)",
    )
    home_mode = parser.add_mutually_exclusive_group()
    home_mode.add_argument(
        "--capture-home-pose", action="store_true",
        help="Print the settled right-arm feedback for episode.home_joint_positions_rad",
    )
    home_mode.add_argument(
        "--jog-home-pose", action="store_true",
        help="Jog the right-hand TCP with the keyboard and save its measured home pose",
    )
    parser.add_argument(
        "--record-dir", type=Path,
        help="Save one jog session as numbered NPZ observations in a new directory",
    )
    args = parser.parse_args(argv)
    if args.record_dir is not None and not args.jog_home_pose:
        parser.error("--record-dir requires --jog-home-pose")
    if args.record_dir is not None and args.control_mode is None:
        parser.error("--record-dir requires an explicit --control-mode")
    if args.trace_dir is not None and (args.jog_home_pose or args.capture_home_pose):
        parser.error("--trace-dir is for the inference client")
    return args


def apply_control_mode(config, control_mode):
    if control_mode is not None:
        config["control"]["mode"] = control_mode
    return config
