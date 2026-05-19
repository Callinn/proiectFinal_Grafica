#version 330 core
struct DirectionalLight {
    vec3 direction;
    vec3 color;
    float intensity;
};

struct PointLight {
    vec3 position;
    vec3 color;
    float intensity;
    float radius;
};

uniform sampler2D uDiffuseMap;
uniform sampler2D uNormalMap;
uniform bool uUseTexture;
uniform bool uUseNormalMap;
uniform vec3 uBaseColor;
uniform vec3 uAmbientColor;
uniform float uAmbientStrength;
uniform vec3 uViewPos;
uniform DirectionalLight uDirLight;
uniform PointLight uPointLight;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

in VS_OUT {
    vec3 FragPos;
    vec3 Normal;
    vec2 TexCoord;
    mat3 TBN;
} fs_in;

out vec4 FragColor;

vec3 applyNormalMap() {
    vec3 normal = normalize(fs_in.Normal);
    if (uUseNormalMap) {
        vec3 mapNormal = texture(uNormalMap, fs_in.TexCoord).xyz * 2.0 - 1.0;
        normal = normalize(fs_in.TBN * mapNormal);
    }
    return normal;
}

vec3 calculateDirectional(vec3 normal, vec3 viewDir, vec3 albedo) {
    vec3 lightDir = normalize(-uDirLight.direction);
    float diff = max(dot(normal, lightDir), 0.0);
    vec3 reflectDir = reflect(-lightDir, normal);
    float spec = pow(max(dot(viewDir, reflectDir), 0.0), 32.0);
    return (diff * albedo + 0.18 * spec * vec3(1.0)) * uDirLight.color * uDirLight.intensity;
}

vec3 calculatePoint(vec3 normal, vec3 viewDir, vec3 fragPos, vec3 albedo) {
    vec3 lightDir = uPointLight.position - fragPos;
    float distanceToLight = length(lightDir);
    float attenuation = 1.0 / (1.0 + 0.18 * distanceToLight + 0.12 * distanceToLight * distanceToLight);
    lightDir = normalize(lightDir);
    float diff = max(dot(normal, lightDir), 0.0);
    vec3 halfDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(normal, halfDir), 0.0), 24.0);
    vec3 result = (diff * albedo + spec * vec3(1.0)) * uPointLight.color * uPointLight.intensity;
    return result * attenuation;
}

void main() {
    vec3 albedo = uBaseColor;
    if (uUseTexture) {
        albedo *= texture(uDiffuseMap, fs_in.TexCoord).rgb;
    }

    vec3 normal = applyNormalMap();
    vec3 viewDir = normalize(uViewPos - fs_in.FragPos);
    vec3 ambient = uAmbientColor * uAmbientStrength * albedo;
    vec3 lighting = ambient;
    lighting += calculateDirectional(normal, viewDir, albedo);
    lighting += calculatePoint(normal, viewDir, fs_in.FragPos, albedo);

    float distanceToCamera = length(uViewPos - fs_in.FragPos);
    float fogFactor = clamp((uFogEnd - distanceToCamera) / (uFogEnd - uFogStart), 0.0, 1.0);
    vec3 foggedColor = mix(uFogColor, lighting, fogFactor);
    FragColor = vec4(foggedColor, 1.0);
}
