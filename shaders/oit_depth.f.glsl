#version 450

#include "include/global_set.glsl"
#include "include/bindless_structs.glsl"
#include "include/bindless_set.glsl"
#include "include/oit_structs.glsl"
#include "include/oit_set.glsl"

layout (early_fragment_tests) in;

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 4) flat in uint matIndex;

vec4 blinnPhong(MaterialData mat) {
    // TODO: We are ignoring textured materials
    vec3 N = normalize(fragNormal);
    vec3 V = normalize(globals.camera - fragPos);
    vec3 L = normalize(-globals.lightDir);

    float diff = max(dot(N, L), 0.0);
    vec3  R    = reflect(-L, N);
    float spec = pow(max(dot(V, R), 0.0), mat.shininess);

    vec4 ambient  = 0.1 * mat.phongDiffuse;
    vec4 diffuse  = vec4(globals.lightColor, 1.0) * diff * mat.phongDiffuse;
    vec4 specular = vec4(globals.lightColor, 1.0) * spec * mat.phongSpecular;

    return clamp(ambient + diffuse + specular, 0.0, 1.0);
}

void main() {
    MaterialData mat = materials[matIndex];

    uint nodeIdx = atomicAdd(oitSBO.count, 1);

    if (nodeIdx < oitSBO.maxCount) {
        // update the head pointer
        uint prevHead = imageAtomicExchange(headIndexImage, ivec2(gl_FragCoord.xy), nodeIdx);

        // set the color, depth, and next pointer of the new node
        oitNodes[nodeIdx].color = blinnPhong(mat);
        oitNodes[nodeIdx].depth = gl_FragCoord.z;
        oitNodes[nodeIdx].next = prevHead;
    }
}
