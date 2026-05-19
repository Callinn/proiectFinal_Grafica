#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;
layout (location = 3) in vec3 aTangent;
layout (location = 4) in vec3 aBitangent;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;

out VS_OUT {
    vec3 FragPos;
    vec3 Normal;
    vec2 TexCoord;
    mat3 TBN;
} vs_out;

void main() {
    vec4 worldPosition = uModel * vec4(aPos, 1.0);
    vs_out.FragPos = worldPosition.xyz;
    vs_out.Normal = mat3(transpose(inverse(uModel))) * aNormal;
    vs_out.TexCoord = aTexCoord;

    vec3 T = normalize(mat3(uModel) * aTangent);
    vec3 B = normalize(mat3(uModel) * aBitangent);
    vec3 N = normalize(mat3(uModel) * aNormal);
    vs_out.TBN = mat3(T, B, N);

    gl_Position = uProjection * uView * worldPosition;
}
