#version 450

#include "include/global_set.glsl"
#include "include/bindless_structs.glsl"
#include "include/bindless_set.glsl"

layout(early_fragment_tests) in;

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 4) flat in int drawIndex;

layout(location = 0) out vec4 outPosition;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outAlbedo;

void main() {
    DrawData draw = draws[drawIndex];
    MaterialData mat = materials[draw.materialIndex];

    outPosition = vec4(fragPos, 1.0);
    if (mat.materialFlags == 1) { // textured
        vec3 albedo = texture(materialTextures[nonuniformEXT(mat.albedoTextureIndex)], fragTexCoord).rgb;
        vec3 normal = texture(materialTextures[nonuniformEXT(mat.normalTextureIndex)], fragTexCoord).xzy;
        normal = normalize(2.0 * normal - 1.0);
        // TODO: Hacked
        float s = (albedo.r + albedo.g + albedo.b) / 3.0;
        outAlbedo = vec4(albedo.rgb, s);
        // TODO: TBN
        outNormal = vec4(normalize(normal), 16.0);
    } else if (mat.materialFlags == 2) { // phong
        outAlbedo = vec4(mat.phongDiffuse.rgb, mat.phongSpecular.r);
        outNormal = vec4(normalize(fragNormal), mat.shininess);
    }
}
