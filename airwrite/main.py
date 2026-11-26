"""Airwrite CLI entry point and application launcher."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .config import Config


def parse_args(argv=None):
    defaults = Config()
    parser = argparse.ArgumentParser(description='Bridge-safe air writing (MediaPipe Tasks VIDEO)')
    parser.add_argument('--config', type=Path, help='Load config JSON; otherwise load airwrite-config.json if present')
    parser.add_argument('--setup', type=Path, help='Measured calibration JSON (default my_setup.json if present)')
    parser.add_argument('--camera', type=int)
    parser.add_argument('--camera-name', help='Select camera by friendly name (overrides index)')
    parser.add_argument('--camera-id', help='Select camera by OS device ID/path')
    parser.add_argument('--model', help=f'HandLandmarker .task (default {defaults.model})')
    parser.add_argument('--trigger', choices=['space', 'pinch'])
    parser.add_argument('--finger', choices=list(defaults.fingers))
    parser.add_argument('--hand', choices=['Left', 'Right'])
    parser.add_argument('--beta', type=float, help='One-Euro speed coefficient (pixel units)')
    parser.add_argument('--no-mirror', dest='mirror', action='store_false', default=True, help='Disable capture mirroring')
    parser.add_argument('--output', help='PNG output path')
    parser.add_argument('--record', type=Path, help='Record timestamped pre-filter canvas points as CSV for tuning')
    parser.add_argument('--web', '--localhost', action='store_true', help='Open the localhost browser interface instead of the native Qt whiteboard')
    parser.add_argument('--port', type=int, help=f'Localhost port (default {defaults.web_port})')
    parser.add_argument('--open-browser', action='store_true', help='Open the localhost URL in your default browser')
    return parser, parser.parse_args(argv)


def main(argv=None) -> int:
    parser, args = parse_args(argv)

    if args.config:
        config = Config.load(args.config)
    elif Path(Config.calibration_file).exists():
        config = Config.load(Config.calibration_file)
    else:
        config = Config()

    if args.setup:
        config.setup_file = str(args.setup)
    if args.camera is not None:
        config.camera = args.camera
        config.camera_explicit = True
        config.auto_select_camera = False
    elif args.camera_id:
        config.camera_device_id = args.camera_id
        config.camera_explicit = True
        config.auto_select_camera = False
    elif args.camera_name:
        config.camera_name = args.camera_name
        config.camera_explicit = True
        config.auto_select_camera = False
    elif not config.camera_explicit and not config.camera_device_id and not config.camera_name:
        config.auto_select_camera = True
    if args.model:
        config.model = args.model
    if args.trigger:
        config.trigger_mode = args.trigger
    if args.finger:
        config.pen_finger = args.finger
    if args.hand:
        config.preferred_handedness = args.hand
    if args.beta is not None:
        config.beta = args.beta
    if args.output:
        config.output = args.output

    if args.web:
        from .web import serve
        port = args.port or config.web_port
        return serve(config, port=port, open_browser=args.open_browser)

    from .whiteboard_ui import run_native
    return run_native(config, record_path=args.record)


if __name__ == "__main__":
    raise SystemExit(main())
