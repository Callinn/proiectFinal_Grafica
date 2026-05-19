from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .mesh import Mesh, pack_vertex


Vec3 = Tuple[float, float, float]


@dataclass
class ModelPart:
    mesh: Mesh
    color: Vec3
    material_name: str


@dataclass
class Model:
    parts: List[ModelPart]

    @classmethod
    def from_obj(cls, obj_path: Path) -> "Model":
        return cls(load_obj(obj_path))

    @property
    def meshes(self) -> List[Mesh]:
        return [part.mesh for part in self.parts]

    def draw(self) -> None:
        for part in self.parts:
            part.mesh.draw()


def load_mtl(mtl_path: Path) -> Dict[str, Vec3]:
    materials: Dict[str, Vec3] = {}
    if not mtl_path.exists():
        return materials

    current_material: Optional[str] = None
    for line in mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split()
        prefix = parts[0]
        if prefix == "newmtl" and len(parts) > 1:
            current_material = parts[1]
            materials[current_material] = (0.8, 0.8, 0.8)
        elif prefix == "Kd" and current_material and len(parts) >= 4:
            materials[current_material] = tuple(map(float, parts[1:4]))  # type: ignore[assignment]

    return materials


def material_color(name: str, kd: Vec3) -> Vec3:
    lower_name = name.lower()
    if "leaf" in lower_name:
        return (0.36, 0.62, 0.22)
    if "bark" in lower_name or "trunk" in lower_name:
        return (0.42, 0.28, 0.14)
    return kd


def load_obj(obj_path: Path) -> List[Mesh]:
    if not obj_path.exists():
        return []

    positions: List[Tuple[float, float, float]] = []
    texcoords: List[Tuple[float, float]] = []
    normals: List[Tuple[float, float, float]] = []
    materials: Dict[str, Vec3] = {}
    current_material = "default"
    collectors: Dict[str, Dict[str, object]] = {}

    def resolve_index(value: str, count: int) -> int:
        if not value:
            return 0
        index = int(value)
        return index - 1 if index > 0 else count + index

    def get_collector(material_name: str) -> Dict[str, object]:
        if material_name not in collectors:
            collectors[material_name] = {
                "vertices": [],
                "indices": [],
                "vertex_map": {},
            }
        return collectors[material_name]

    def add_face_vertex(material_name: str, key: Tuple[int, int, int]) -> int:
        collector = get_collector(material_name)
        vertex_map: Dict[Tuple[int, int, int], int] = collector["vertex_map"]  # type: ignore[assignment]
        vertices: List[float] = collector["vertices"]  # type: ignore[assignment]
        if key not in vertex_map:
            v_index, vt_index, vn_index = key
            position = positions[v_index] if positions else (0.0, 0.0, 0.0)
            texcoord = texcoords[vt_index] if vt_index < len(texcoords) else (0.0, 0.0)
            normal = normals[vn_index] if vn_index < len(normals) else (0.0, 1.0, 0.0)
            vertices.extend(pack_vertex(position, normal, texcoord))
            vertex_map[key] = len(vertices) // 14 - 1
        return vertex_map[key]

    for line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        prefix = parts[0]
        if prefix == "mtllib" and len(parts) > 1:
            for mtl_name in parts[1:]:
                materials.update(load_mtl(obj_path.parent / mtl_name))
        if prefix == "v":
            positions.append(tuple(map(float, parts[1:4])))
        elif prefix == "vt":
            texcoords.append(tuple(map(float, parts[1:3])))
        elif prefix == "vn":
            normals.append(tuple(map(float, parts[1:4])))
        elif prefix == "usemtl" and len(parts) > 1:
            current_material = parts[1]
        elif prefix == "f":
            face_indices: List[int] = []
            for item in parts[1:]:
                values = item.split("/")
                v_index = resolve_index(values[0], len(positions)) if len(values) > 0 else 0
                vt_index = resolve_index(values[1], len(texcoords)) if len(values) > 1 else 0
                vn_index = resolve_index(values[2], len(normals)) if len(values) > 2 else 0
                key = (v_index, vt_index, vn_index)
                face_indices.append(add_face_vertex(current_material, key))
            for index in range(1, len(face_indices) - 1):
                collector = get_collector(current_material)
                indices: List[int] = collector["indices"]  # type: ignore[assignment]
                indices.extend([face_indices[0], face_indices[index], face_indices[index + 1]])

    parts: List[ModelPart] = []
    for material_name, collector in collectors.items():
        indices = collector["indices"]  # type: ignore[assignment]
        vertices = collector["vertices"]  # type: ignore[assignment]
        if not indices:
            continue
        kd = materials.get(material_name, (0.8, 0.8, 0.8))
        parts.append(
            ModelPart(
                mesh=Mesh(np.array(vertices, dtype=np.float32), np.array(indices, dtype=np.uint32)),
                color=material_color(material_name, kd),
                material_name=material_name,
            )
        )

    trunk_top_y = None
    for part in parts:
        if "leaf" in part.material_name.lower():
            continue
        part_vertices = part.mesh.vertices.reshape(-1, 14)
        if part_vertices.size == 0:
            continue
        current_top = float(np.max(part_vertices[:, 1]))
        trunk_top_y = current_top if trunk_top_y is None else max(trunk_top_y, current_top)

    if trunk_top_y is not None:
        for part in parts:
            if "leaf" not in part.material_name.lower():
                continue
            vertices = part.mesh.vertices.reshape(-1, 14).copy()
            leaf_min_y = float(np.min(vertices[:, 1]))
            if leaf_min_y < trunk_top_y:
                vertices[:, 1] += (trunk_top_y - leaf_min_y) + 0.15
                part.mesh.vertices = vertices.reshape(-1).astype(np.float32)

    if not parts:
        return []
    return parts
