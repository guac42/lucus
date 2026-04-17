#version 450

#include "include/bindless_structs.glsl"
#include "include/bindless_set.glsl"

layout(early_fragment_tests) in;

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 4) flat in uint matIndex;

layout(location = 0) out vec4 outPosition;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outAlbedo;

void main() {
    MaterialData mat = materials[matIndex];

    outPosition = vec4(fragPos, 1.0);

    vec3 albedo;
    if ((mat.materialFlags & HAS_ALBEDO_TEXTURE) != 0) {
        albedo = texture(materialTextures[nonuniformEXT(mat.albedoTextureIndex)], fragTexCoord).rgb;
    } else {
        albedo = mat.phongDiffuse.rgb;
    }
    float s = (albedo.r + albedo.g + albedo.b) / 3.0;
    outAlbedo = vec4(albedo, s);

    if ((mat.materialFlags & HAS_NORMAL_MAP) != 0) {
        // TODO: TBN
        vec3 normal = texture(materialTextures[nonuniformEXT(mat.normalTextureIndex)], fragTexCoord).xzy;
        outNormal = vec4(normalize(2.0 * normal - 1.0), mat.shininess);
    } else {
        outNormal = vec4(normalize(fragNormal), mat.shininess);
    }
}
