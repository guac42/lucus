#version 460
#extension GL_EXT_mesh_shader : require

#include "include/global_set.glsl"
#include "include/bindless_structs.glsl"
#include "include/bindless_set.glsl"

// #define DEBUG

layout(set = 1, binding = 5) uniform MeshletUniforms {
    uint debugMode; // 0 - None, 1 - meshlets, 2 - LOD
    float pixelErrorThreshold;
} uniforms;

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 3) perprimitiveEXT flat in uint matIndex;
layout(location = 4) flat in vec3 fragColor;

layout(location = 0) out vec4 outColor;

void main() {
    MaterialData mat = materials[matIndex];

    vec3 albedo = mat.phongDiffuse.rgb;
    if ((mat.materialFlags & HAS_ALBEDO_TEXTURE) != 0) {
        albedo = texture(materialTextures[nonuniformEXT(mat.albedoTextureIndex)], fragTexCoord).rgb;
    }
    if (uniforms.debugMode != 0) {
        albedo = fragColor;
    }

    vec3 normal = fragNormal;
    if ((mat.materialFlags & HAS_NORMAL_MAP) != 0) {
        // TODO: TBN
        normal = texture(materialTextures[nonuniformEXT(mat.normalTextureIndex)], fragTexCoord).xzy;
        normal = 2.0 * normal - 1.0;
    }

    vec3 N = normalize(normal);
    vec3 V = normalize(globals.camera - fragPos);
    vec3 L = normalize(-globals.lightDir);

    float diff = max(dot(N, L), 0.0);
    vec3  R    = reflect(-L, N);
    float spec = pow(max(dot(V, R), 0.0), mat.shininess);

    vec3 ambient  = 0.1 * albedo;
    vec3 diffuse  = globals.lightColor * diff * albedo;
    vec3 specular = globals.lightColor * spec * mat.phongSpecular.rgb;

    outColor = vec4(ambient + diffuse + specular, 1.0);
}
