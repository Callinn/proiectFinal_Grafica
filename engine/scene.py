from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pygame
from OpenGL.GL import *

from .camera import Camera
from .mesh import (
    Mesh,
    create_plane,
)
from .model import Model
from .shader import ShaderProgram

Vec3 = Tuple[float, float, float]


def identity() -> np.ndarray:
    return np.identity(4, dtype=np.float32)


def translate(position: Vec3) -> np.ndarray:
    x, y, z = position
    return np.array([
        [1, 0, 0, x],
        [0, 1, 0, y],
        [0, 0, 1, z],
        [0, 0, 0, 1],
    ], dtype=np.float32)


def scale(scale_factors: Vec3) -> np.ndarray:
    sx, sy, sz = scale_factors
    return np.array([
        [sx, 0, 0, 0],
        [0, sy, 0, 0],
        [0, 0, sz, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)


def rotate_y(angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array([
        [c, 0, s, 0],
        [0, 1, 0, 0],
        [-s, 0, c, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)


def compose_transform(
    position: Vec3 = (0.0, 0.0, 0.0),
    rotation_yaw: float = 0.0,
    scale_factors: Vec3 = (1.0, 1.0, 1.0),
) -> np.ndarray:
    T = translate(position)
    R = rotate_y(rotation_yaw)
    S = scale(scale_factors)

    return T @ R @ S


def perspective(fovy_radians: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(fovy_radians / 2.0)

    matrix = np.zeros((4, 4), dtype=np.float32)

    matrix[0, 0] = f / aspect
    matrix[1, 1] = f
    matrix[2, 2] = (far + near) / (near - far)
    matrix[2, 3] = (2.0 * far * near) / (near - far)
    matrix[3, 2] = -1.0

    return matrix


def create_color_texture(color: Tuple[int, int, int]) -> int:
    image = np.array(
        [
            [color, color],
            [color, color],
        ],
        dtype=np.uint8,
    )

    texture = glGenTextures(1)

    glBindTexture(GL_TEXTURE_2D, texture)

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGB,
        2,
        2,
        0,
        GL_RGB,
        GL_UNSIGNED_BYTE,
        image,
    )

    glBindTexture(GL_TEXTURE_2D, 0)

    return texture


def load_texture_from_file(texture_path: Path) -> int:
    image = pygame.image.load(str(texture_path)).convert_alpha()
    image_data = pygame.image.tostring(image, "RGBA")
    width, height = image.get_size()

    texture = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, image_data)
    glGenerateMipmap(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, 0)
    return texture


@dataclass
class RenderItem:
    mesh: Mesh
    texture: int
    model: np.ndarray
    color: Vec3
    use_texture: bool = True


class Scene:
    def __init__(self, root: Path) -> None:
        self.root = root

        self.camera = Camera()

        self.meshes: dict[str, Mesh] = {}
        self.textures: dict[str, int] = {}

        self.shader: Optional[ShaderProgram] = None

    def _initialize_gl_resources(self) -> None:
        if self.shader is not None:
            return

        self.meshes = {
            "plane": create_plane(),
        }

        pine_path = self.root / "models" / "pine.obj"
        if pine_path.exists():
            pine_model = Model.from_obj(pine_path)
            if pine_model.parts:
                self.meshes["pine_model"] = pine_model

        ground_texture_path = self.root / "textures" / "ground" / "Ground003_2K-PNG_Color.png"

        self.textures = {
            "ground": load_texture_from_file(ground_texture_path) if ground_texture_path.exists() else create_color_texture((90, 120, 90)),
            "pine": create_color_texture((80, 140, 80)),
        }

        shader_dir = self.root / "shaders"

        self.shader = ShaderProgram.from_files(
            shader_dir / "default.vert",
            shader_dir / "default.frag",
        )

    def _transform(
        self,
        position=(0.0, 0.0, 0.0),
        rotation_yaw=0.0,
        scale_factors=(1.0, 1.0, 1.0),
        **kwargs,
    ) -> np.ndarray:
        return compose_transform(position, rotation_yaw, scale_factors)

    def build_scene(self, elapsed: float) -> List[RenderItem]:
        items: List[RenderItem] = []
        rng = np.random.default_rng(7)

        # PLATFORM
        items.append(
            RenderItem(
                mesh=self.meshes["plane"],
                texture=self.textures["ground"],
                model=self._transform(
                    position=(0.0, -1.0, -8.0),
                    scale_factors=(28.0, 1.0, 28.0),
                ),
                color=(1.0, 1.0, 1.0),
            )
        )

        if "pine_model" in self.meshes:
            pine_model = self.meshes["pine_model"]
            pine_positions = [
                (-12.0, -9.0),
                (-4.5, -2.0),
                (5.5, -12.0),
                (11.0, 4.5),
            ]

            for index, (x, z) in enumerate(pine_positions):
                tree_model = self._transform(
                    position=(x, -0.15, z),
                    rotation_yaw=float(rng.uniform(0.0, math.tau)),
                    scale_factors=(1.6 + 0.35 * index, 1.6 + 0.35 * index, 1.6 + 0.35 * index),
                )
                for part_index, part in enumerate(pine_model.parts):
                    items.append(
                        RenderItem(
                            mesh=part.mesh,
                            texture=0,
                            model=tree_model,
                            color=part.color,
                            use_texture=False,
                        )
                    )

        return items

    def render(self, width: int, height: int, elapsed: float) -> None:
        if self.shader is None:
            return

        glViewport(0, 0, width, height)

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        projection = perspective(
            math.radians(60.0),
            width / max(height, 1),
            0.1,
            100.0,
        )

        view = self.camera.view_matrix()

        self.shader.use()

        self.shader.set_mat4("uProjection", projection)
        self.shader.set_mat4("uView", view)
        self.shader.set_vec3("uAmbientColor", (0.95, 0.98, 1.0))
        self.shader.set_float("uAmbientStrength", 0.75)
        self.shader.set_vec3("uDirLight.direction", (-0.45, -1.0, -0.25))
        self.shader.set_vec3("uDirLight.color", (1.0, 0.96, 0.9))
        self.shader.set_float("uDirLight.intensity", 0.75)
        self.shader.set_vec3("uPointLight.position", (3.1, 2.0, -1.1))
        self.shader.set_vec3("uPointLight.color", (1.0, 0.82, 0.45))
        self.shader.set_float("uPointLight.intensity", 0.9)
        self.shader.set_vec3("uFogColor", (0.62, 0.74, 0.86))
        self.shader.set_float("uFogStart", 200.0)
        self.shader.set_float("uFogEnd", 500.0)

        for item in self.build_scene(elapsed):

            self.shader.set_mat4("uModel", item.model)
            self.shader.set_vec3("uBaseColor", item.color)
            self.shader.set_bool("uUseTexture", item.use_texture)

            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, item.texture)

            item.mesh.draw()

    def run(self) -> None:
        pygame.init()

        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(
            pygame.GL_CONTEXT_PROFILE_MASK,
            pygame.GL_CONTEXT_PROFILE_CORE,
        )

        pygame.display.set_mode(
            (1280, 720),
            pygame.OPENGL | pygame.DOUBLEBUF,
        )

        pygame.display.set_caption("OpenGL Test")
        pygame.event.set_grab(True)
        pygame.mouse.set_visible(False)

        self._initialize_gl_resources()

        glEnable(GL_DEPTH_TEST)

        glClearColor(0.5, 0.7, 1.0, 1.0)

        clock = pygame.time.Clock()

        running = True
        elapsed = 0.0

        while running:
            dt = clock.tick(60) / 1000.0
            elapsed += dt

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

                elif event.type == pygame.MOUSEMOTION:
                    self.camera.process_mouse(event.rel[0], event.rel[1])

            self.camera.process_keyboard(pygame.key.get_pressed(), dt)

            self.render(1280, 720, elapsed)

            pygame.display.flip()

        pygame.quit()