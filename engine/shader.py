from __future__ import annotations

from pathlib import Path

import numpy as np
from OpenGL.GL import *


class ShaderProgram:
    def __init__(self, vertex_source: str, fragment_source: str) -> None:
        vertex_shader = glCreateShader(GL_VERTEX_SHADER)
        glShaderSource(vertex_shader, vertex_source)
        glCompileShader(vertex_shader)
        if not glGetShaderiv(vertex_shader, GL_COMPILE_STATUS):
            raise RuntimeError(glGetShaderInfoLog(vertex_shader).decode())

        fragment_shader = glCreateShader(GL_FRAGMENT_SHADER)
        glShaderSource(fragment_shader, fragment_source)
        glCompileShader(fragment_shader)
        if not glGetShaderiv(fragment_shader, GL_COMPILE_STATUS):
            raise RuntimeError(glGetShaderInfoLog(fragment_shader).decode())

        self.program = glCreateProgram()
        glAttachShader(self.program, vertex_shader)
        glAttachShader(self.program, fragment_shader)
        glLinkProgram(self.program)
        if not glGetProgramiv(self.program, GL_LINK_STATUS):
            raise RuntimeError(glGetProgramInfoLog(self.program).decode())

        glDeleteShader(vertex_shader)
        glDeleteShader(fragment_shader)

    @classmethod
    def from_files(cls, vertex_path: Path, fragment_path: Path) -> "ShaderProgram":
        return cls(vertex_path.read_text(encoding="utf-8"), fragment_path.read_text(encoding="utf-8"))

    def use(self) -> None:
        glUseProgram(self.program)

    def set_int(self, name: str, value: int) -> None:
        glUniform1i(glGetUniformLocation(self.program, name), value)

    def set_float(self, name: str, value: float) -> None:
        glUniform1f(glGetUniformLocation(self.program, name), value)

    def set_bool(self, name: str, value: bool) -> None:
        glUniform1i(glGetUniformLocation(self.program, name), int(value))

    def set_vec3(self, name: str, value) -> None:
        glUniform3f(glGetUniformLocation(self.program, name), value[0], value[1], value[2])

    def set_mat4(self, name: str, matrix: np.ndarray) -> None:
        glUniformMatrix4fv(glGetUniformLocation(self.program, name), 1, GL_TRUE, matrix.astype(np.float32))
