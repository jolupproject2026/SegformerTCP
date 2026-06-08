"""Vehicle spawning helpers for CARLA experiments."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VehicleManager:
    """Minimal ego-vehicle helper.

    TODO: Add deterministic spawn-point selection, traffic actors, and cleanup
    rules matching the final experiment protocol.
    """

    world: object

    def spawn_ego_vehicle(self, blueprint_filter: str = "vehicle.tesla.model3", spawn_index: int = 0) -> object:
        blueprints = self.world.get_blueprint_library().filter(blueprint_filter)
        if not blueprints:
            raise RuntimeError(f"No CARLA blueprint matched: {blueprint_filter}")

        spawn_points = self.world.get_map().get_spawn_points()
        if not spawn_points:
            raise RuntimeError("Current CARLA map has no spawn points.")

        transform = spawn_points[spawn_index % len(spawn_points)]
        vehicle = self.world.try_spawn_actor(blueprints[0], transform)
        if vehicle is None:
            raise RuntimeError("Failed to spawn ego vehicle. Try another spawn_index.")
        return vehicle
