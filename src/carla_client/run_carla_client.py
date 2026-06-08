"""Minimal CARLA client connection check.

Run this after the CARLA server is started. It connects to the server and prints
the current map name so the environment can be verified before running TCP.
"""

from __future__ import annotations

import argparse


def connect_and_print_map(host: str = "localhost", port: int = 2000, timeout: float = 10.0) -> str:
    """Connect to CARLA and print the active map name."""
    import carla

    client = carla.Client(host, port)
    client.set_timeout(timeout)
    world = client.get_world()
    map_name = world.get_map().name
    print(f"Connected to CARLA at {host}:{port}")
    print(f"Current map: {map_name}")
    return map_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check CARLA server connection.")
    parser.add_argument("--host", default="localhost", help="CARLA server host.")
    parser.add_argument("--port", type=int, default=2000, help="CARLA server port.")
    parser.add_argument("--timeout", type=float, default=10.0, help="CARLA client timeout in seconds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    connect_and_print_map(host=args.host, port=args.port, timeout=args.timeout)


if __name__ == "__main__":
    main()
