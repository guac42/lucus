#version 450

#include "include/global_set.glsl"
#include "include/bindless_structs.glsl"
#include "include/bindless_set.glsl"

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 4) flat in int drawIndex;

layout(location = 0) out vec4 outColor;

void main() {
    DrawData     draw = draws[drawIndex];
    MaterialData mat  = materials[draw.materialIndex];

    vec3 diffuseColor = texture(materialTextures[nonuniformEXT(mat.albedoTextureIndex)], fragTexCoord).rgb;
    // Sample normal map and convert from tangent-space-ish to world direction
    // TODO: full TBN; for now reconstruct from vertex normal blended with map
    vec3 N = texture(materialTextures[nonuniformEXT(mat.normalTextureIndex)], fragTexCoord).xzy;
    N = normalize(2.0 * N - 1.0);
    vec3 V = normalize(globals.camera - fragPos);
    vec3 L = normalize(-globals.lightDir);

    float diff = max(dot(N, L), 0.0);
    vec3  R    = reflect(-L, N);
    float spec = pow(max(dot(V, R), 0.0), 16.0);

    vec3 ambient  = 0.1 * diffuseColor;
    vec3 diffuse  = globals.lightColor * diff * diffuseColor;
    vec3 specular = globals.lightColor * spec * diffuseColor;

    outColor = vec4(ambient + diffuse + specular, 1.0);
}
