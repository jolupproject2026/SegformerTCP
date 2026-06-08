"""Sensor helpers for CARLA camera capture."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


ImageCallback = Callable[[np.ndarray, int, float], None]


def carla_image_to_rgb_array(image: object) -> np.ndarray:
    """Convert a CARLA BGRA image object to an RGB numpy array.

    Returns:
        Array with shape `[H, W, 3]` and dtype `uint8`.
    """
    raw = np.frombuffer(image.raw_data, dtype=np.uint8)
    bgra = raw.reshape((image.height, image.width, 4))
    rgb = bgra[:, :, :3][:, :, ::-1]
    return np.ascontiguousarray(rgb)


@dataclass
class CameraSpec:
    """Configuration for an ego-vehicle RGB camera."""

    name: str
    x: float
    y: float
    z: float
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    width: int = 1024
    height: int = 512
    fov: float = 90.0


@dataclass
class SensorManager:
    """Attach front/rear RGB cameras and route their images to callbacks."""

    world: object
    ego_vehicle: object
    sensors: list[object] = field(default_factory=list)

    def attach_rgb_camera(self, spec: CameraSpec, callback: ImageCallback) -> object:
        """Attach one RGB camera to the ego vehicle."""
        import carla

        blueprint = self.world.get_blueprint_library().find("sensor.camera.rgb")
        blueprint.set_attribute("image_size_x", str(spec.width))
        blueprint.set_attribute("image_size_y", str(spec.height))
        blueprint.set_attribute("fov", str(spec.fov))

        transform = carla.Transform(
            carla.Location(x=spec.x, y=spec.y, z=spec.z),
            carla.Rotation(pitch=spec.pitch, yaw=spec.yaw, roll=spec.roll),
        )
        sensor = self.world.spawn_actor(blueprint, transform, attach_to=self.ego_vehicle)

        def _on_image(image: object) -> None:
            array = carla_image_to_rgb_array(image)
            callback(array, image.frame, image.timestamp)

        sensor.listen(_on_image)
        self.sensors.append(sensor)
        return sensor

    def attach_front_and_rear_rgb(self, callback: Callable[[str, np.ndarray, int, float], None]) -> None:
        """Attach front and rear RGB cameras to the ego vehicle."""
        front = CameraSpec(name="front_rgb", x=1.5, y=0.0, z=2.4, yaw=0.0)
        rear = CameraSpec(name="rear_rgb", x=-1.5, y=0.0, z=2.4, yaw=180.0)

        self.attach_rgb_camera(front, lambda image, frame, ts: callback(front.name, image, frame, ts))
        self.attach_rgb_camera(rear, lambda image, frame, ts: callback(rear.name, image, frame, ts))

    def destroy(self) -> None:
        """Stop and destroy all sensors created by this manager."""
        for sensor in self.sensors:
            if sensor.is_listening:
                sensor.stop()
            sensor.destroy()
        self.sensors.clear()
