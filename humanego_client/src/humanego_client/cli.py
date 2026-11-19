from __future__ import annotations

import argparse


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--control-mode", choices=("record_only", "execute"))
    parser.add_argument("--log-level", choices=("INFO", "DEBUG"), default="INFO")
    home_mode = parser.add_mutually_exclusive_group()
    home_mode.add_argument(
        "--capture-home-pose", action="store_true",
        help="Print the settled right-arm feedback for episode.home_joint_positions_rad",
    )
    home_mode.add_argument(
        "--jog-home-pose", action="store_true",
        help="Jog the right-hand TCP with the keyboard and save its measured home pose",
    )
    return parser.parse_args(argv)


def apply_control_mode(config, control_mode):
    if control_mode is not None:
        config["control"]["mode"] = control_mode
    return config
