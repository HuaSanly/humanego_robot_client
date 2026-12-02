#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import cv2

import _bootstrap  # noqa: F401

from humanego_hand_eye_calib.board import CalibrationBoard, write_print_board
from humanego_hand_eye_calib.settings import DEFAULT_DATA, cli, load_settings


def main():
    parser = cli("Generate a printable A4 calibration target (PDF and 300 DPI PNG).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA / "board")
    args = parser.parse_args()
    config = load_settings(args.config)
    pdf, png = write_print_board(CalibrationBoard(config["board"]), args.output_dir)
    print(pdf.resolve())
    print(png.resolve())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc
