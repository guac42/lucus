#version 450

#include "include/global_set.glsl"
#include "include/bindless_structs.glsl"
#include "include/bindless_set.glsl"

// Vertex attributes
layout(location = 0) in vec4 inPosition; // position.xyz + uv.x
layout(location = 1) in vec4 inNormal; // normal.xyz + uv.y

// Outputs to fragment shader
layout(location = 0) out vec3 fragPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragTexCoord;
layout(location = 4) flat out uint matIndex;

void main() {
    DrawData draw      = draws[pc.drawOffset + gl_InstanceIndex];
    mat4     model     = transformToMat4(transforms[draw.transformIndex]);
    mat3     normalMat = transpose(inverse(mat3(model)));

    fragPos      = vec3(model * vec4(inPosition.xyz, 1.0));
    fragNormal   = normalMat * inNormal.xyz;
    fragTexCoord = vec2(inPosition.w, inNormal.w);

    matIndex = draw.materialIndex;

    gl_Position = globals.proj * globals.view * model * vec4(inPosition.xyz, 1.0);
}
