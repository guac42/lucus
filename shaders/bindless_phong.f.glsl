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

    vec3 N = normalize(fragNormal);
    vec3 V = normalize(globals.camera - fragPos);
    vec3 L = normalize(-globals.lightDir);

    float diff = max(dot(N, L), 0.0);
    vec3  R    = reflect(-L, N);
    float spec = pow(max(dot(V, R), 0.0), mat.shininess);

    vec3 ambient  = 0.1 * mat.phongDiffuse.rgb;
    vec3 diffuse  = globals.lightColor * diff * mat.phongDiffuse.rgb;
    vec3 specular = globals.lightColor * spec * mat.phongSpecular.rgb;

    outColor = vec4(ambient + diffuse + specular, 1.0);
}
