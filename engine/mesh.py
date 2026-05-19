from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from OpenGL.GL import *

Vec3 = Tuple[float, float, float]
Vec2 = Tuple[float, float]


def pack_vertex(position: Vec3, normal: Vec3, texcoord: Vec2, tangent: Vec3 = (0.0, 0.0, 0.0), bitangent: Vec3 = (0.0, 0.0, 0.0)) -> List[float]:
    return [
        position[0], position[1], position[2],
        normal[0], normal[1], normal[2],
        texcoord[0], texcoord[1],
        tangent[0], tangent[1], tangent[2],
        bitangent[0], bitangent[1], bitangent[2],
    ]


@dataclass
class Mesh:
    vertices: np.ndarray
    indices: np.ndarray

    def __post_init__(self) -> None:
        self.index_count = int(len(self.indices))
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        self.ebo = glGenBuffers(1)

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, self.vertices.nbytes, self.vertices, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, self.indices.nbytes, self.indices, GL_STATIC_DRAW)

        stride = 14 * 4
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(6 * 4))
        glEnableVertexAttribArray(3)
        glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(8 * 4))
        glEnableVertexAttribArray(4)
        glVertexAttribPointer(4, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(11 * 4))
        glBindVertexArray(0)

    @classmethod
    def from_lists(cls, vertices: Sequence[float], indices: Sequence[int]) -> "Mesh":
        return cls(np.array(vertices, dtype=np.float32), np.array(indices, dtype=np.uint32))

    def draw(self) -> None:
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)


def create_plane(size: float = 1.0, uv_scale: float = 1.0) -> Mesh:
    half = size / 2.0
    tangent = (1.0, 0.0, 0.0)
    bitangent = (0.0, 0.0, 1.0)
    vertices = []
    vertices += pack_vertex((-half, 0.0, -half), (0.0, 1.0, 0.0), (0.0, 0.0), tangent, bitangent)
    vertices += pack_vertex((half, 0.0, -half), (0.0, 1.0, 0.0), (uv_scale, 0.0), tangent, bitangent)
    vertices += pack_vertex((half, 0.0, half), (0.0, 1.0, 0.0), (uv_scale, uv_scale), tangent, bitangent)
    vertices += pack_vertex((-half, 0.0, half), (0.0, 1.0, 0.0), (0.0, uv_scale), tangent, bitangent)
    return Mesh.from_lists(vertices, [0, 1, 2, 0, 2, 3])


def create_box(width: float = 1.0, height: float = 1.0, depth: float = 1.0) -> Mesh:
    w = width / 2.0
    h = height / 2.0
    d = depth / 2.0
    vertices: List[float] = []
    indices: List[int] = []

    faces = [
        ((0.0, 0.0, 1.0), [(-w, -h, d), (w, -h, d), (w, h, d), (-w, h, d)], (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.0, 0.0, -1.0), [(w, -h, -d), (-w, -h, -d), (-w, h, -d), (w, h, -d)], (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((1.0, 0.0, 0.0), [(w, -h, d), (w, -h, -d), (w, h, -d), (w, h, d)], (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
        ((-1.0, 0.0, 0.0), [(-w, -h, -d), (-w, -h, d), (-w, h, d), (-w, h, -d)], (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
        ((0.0, 1.0, 0.0), [(-w, h, d), (w, h, d), (w, h, -d), (-w, h, -d)], (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        ((0.0, -1.0, 0.0), [(-w, -h, -d), (w, -h, -d), (w, -h, d), (-w, -h, d)], (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ]

    for normal, corners, tangent, bitangent in faces:
        base = len(vertices) // 14
        for corner, uv in zip(corners, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
            vertices += pack_vertex(corner, normal, uv, tangent, bitangent)
        indices += [base, base + 1, base + 2, base, base + 2, base + 3]

    return Mesh.from_lists(vertices, indices)


def create_cylinder(segments: int = 24) -> Mesh:
    vertices: List[float] = []
    indices: List[int] = []

    for i in range(segments + 1):
        angle = (i / segments) * math.tau
        x = math.cos(angle)
        z = math.sin(angle)
        normal = (x, 0.0, z)
        tangent = (-z, 0.0, x)
        bitangent = (0.0, 1.0, 0.0)
        vertices += pack_vertex((x, -0.5, z), normal, (i / segments, 0.0), tangent, bitangent)
        vertices += pack_vertex((x, 0.5, z), normal, (i / segments, 1.0), tangent, bitangent)

    for i in range(segments):
        start = i * 2
        indices += [start, start + 1, start + 3, start, start + 3, start + 2]

    center_bottom = len(vertices) // 14
    vertices += pack_vertex((0.0, -0.5, 0.0), (0.0, -1.0, 0.0), (0.5, 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    center_top = center_bottom + 1
    vertices += pack_vertex((0.0, 0.5, 0.0), (0.0, 1.0, 0.0), (0.5, 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0))

    for i in range(segments):
        a = (i / segments) * math.tau
        b = ((i + 1) / segments) * math.tau
        ax, az = math.cos(a), math.sin(a)
        bx, bz = math.cos(b), math.sin(b)
        ring_a = len(vertices) // 14
        vertices += pack_vertex((ax, -0.5, az), (0.0, -1.0, 0.0), ((ax + 1.0) * 0.5, (az + 1.0) * 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        vertices += pack_vertex((bx, -0.5, bz), (0.0, -1.0, 0.0), ((bx + 1.0) * 0.5, (bz + 1.0) * 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        indices += [center_bottom, ring_a, ring_a + 1]

    for i in range(segments):
        a = (i / segments) * math.tau
        b = ((i + 1) / segments) * math.tau
        ax, az = math.cos(a), math.sin(a)
        bx, bz = math.cos(b), math.sin(b)
        ring_a = len(vertices) // 14
        vertices += pack_vertex((ax, 0.5, az), (0.0, 1.0, 0.0), ((ax + 1.0) * 0.5, (az + 1.0) * 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        vertices += pack_vertex((bx, 0.5, bz), (0.0, 1.0, 0.0), ((bx + 1.0) * 0.5, (bz + 1.0) * 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        indices += [center_top, ring_a + 1, ring_a]

    return Mesh.from_lists(vertices, indices)


def create_cone(segments: int = 24) -> Mesh:
    vertices: List[float] = []
    indices: List[int] = []

    vertices += pack_vertex((0.0, 0.5, 0.0), (0.0, 1.0, 0.0), (0.5, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    for i in range(segments + 1):
        angle = (i / segments) * math.tau
        x = math.cos(angle)
        z = math.sin(angle)
        normal = np.array([x, 0.7, z], dtype=np.float32)
        normal = normal / np.linalg.norm(normal)
        tangent = (-z, 0.0, x)
        vertices += pack_vertex((x, -0.5, z), tuple(normal.tolist()), (i / segments, 0.0), tangent, (0.0, 1.0, 0.0))

    for i in range(segments):
        indices += [0, i + 1, i + 2]

    center = len(vertices) // 14
    vertices += pack_vertex((0.0, -0.5, 0.0), (0.0, -1.0, 0.0), (0.5, 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    for i in range(segments):
        a = (i / segments) * math.tau
        b = ((i + 1) / segments) * math.tau
        ax, az = math.cos(a), math.sin(a)
        bx, bz = math.cos(b), math.sin(b)
        ia = len(vertices) // 14
        vertices += pack_vertex((ax, -0.5, az), (0.0, -1.0, 0.0), ((ax + 1.0) * 0.5, (az + 1.0) * 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        vertices += pack_vertex((bx, -0.5, bz), (0.0, -1.0, 0.0), ((bx + 1.0) * 0.5, (bz + 1.0) * 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        indices += [center, ia, ia + 1]

    return Mesh.from_lists(vertices, indices)


def create_sphere(stacks: int = 18, slices: int = 24) -> Mesh:
    vertices: List[float] = []
    indices: List[int] = []
    for stack in range(stacks + 1):
        v = stack / stacks
        phi = math.pi * v
        y = math.cos(phi)
        r = math.sin(phi)
        for slice_index in range(slices + 1):
            u = slice_index / slices
            theta = math.tau * u
            x = r * math.cos(theta)
            z = r * math.sin(theta)
            normal = np.array([x, y, z], dtype=np.float32)
            normal = normal / np.linalg.norm(normal)
            tangent = np.array([-math.sin(theta), 0.0, math.cos(theta)], dtype=np.float32)
            tangent = tangent / np.linalg.norm(tangent)
            bitangent = np.cross(normal, tangent)
            vertices += pack_vertex((x * 0.5, y * 0.5, z * 0.5), tuple(normal.tolist()), (u, 1.0 - v), tuple(tangent.tolist()), tuple(bitangent.tolist()))

    row = slices + 1
    for stack in range(stacks):
        for slice_index in range(slices):
            start = stack * row + slice_index
            indices += [start, start + row, start + 1, start + 1, start + row, start + row + 1]
    return Mesh.from_lists(vertices, indices)
