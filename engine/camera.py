from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np
import pygame

Vec3 = Tuple[float, float, float]


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def normalize(vector: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vector)
    if length == 0:
        return vector
    return vector / length


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = normalize(target - eye)
    side = normalize(np.cross(forward, up))
    true_up = np.cross(side, forward)

    matrix = np.identity(4, dtype=np.float32)
    matrix[0, :3] = side
    matrix[1, :3] = true_up
    matrix[2, :3] = -forward
    matrix[0, 3] = -np.dot(side, eye)
    matrix[1, 3] = -np.dot(true_up, eye)
    matrix[2, 3] = np.dot(forward, eye)
    return matrix


class Camera:
    def __init__(self) -> None:
        self.position = np.array([0.0, 12.0, 22.0], dtype=np.float32)
        self.front = normalize(np.array([0.0, -0.35, -1.0], dtype=np.float32))
        self.up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.yaw = -90.0
        self.pitch = -20.0
        self.speed = 5.0
        self.sensitivity = 0.12

    def view_matrix(self) -> np.ndarray:
        return look_at(self.position, self.position + self.front, self.up)

    def process_mouse(self, dx: float, dy: float) -> None:
        self.yaw += dx * self.sensitivity
        self.pitch -= dy * self.sensitivity
        self.pitch = clamp(self.pitch, -82.0, 82.0)

        yaw_rad = math.radians(self.yaw)
        pitch_rad = math.radians(self.pitch)
        front = np.array([
            math.cos(yaw_rad) * math.cos(pitch_rad),
            math.sin(pitch_rad),
            math.sin(yaw_rad) * math.cos(pitch_rad),
        ], dtype=np.float32)
        self.front = normalize(front)

    def process_keyboard(self, pressed: Sequence[bool], dt: float) -> None:
        velocity = self.speed * dt
        right = normalize(np.cross(self.front, self.up))
        if pressed[0] if False else False:
            pass
        if pressed[97] if False else False:
            pass
        if pressed[pygame.K_w]:
            self.position += self.front * velocity
        if pressed[pygame.K_s]:
            self.position -= self.front * velocity
        if pressed[pygame.K_a]:
            self.position -= right * velocity
        if pressed[pygame.K_d]:
            self.position += right * velocity
        if pressed[pygame.K_q]:
            self.position -= self.up * velocity
        if pressed[pygame.K_e]:
            self.position += self.up * velocity
