#version 450

#include "include/global_set.glsl"
#include "include/bindless_structs.glsl"
#include "include/bindless_set.glsl"

// Vertex attributes
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;

// Outputs to fragment shader
layout(location = 0) out vec3 fragPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragTexCoord;
layout(location = 4) flat out int drawIndex;

void main() {
    DrawData draw      = draws[pc.drawOffset + gl_InstanceIndex];
    mat4     model     = transformToMat4(transforms[draw.transformIndex]);
    mat3     normalMat = transpose(inverse(mat3(model)));

    fragPos      = vec3(model * vec4(inPosition, 1.0));
    fragNormal   = normalMat * inNormal;
    fragTexCoord = inTexCoord;

    drawIndex = int(pc.drawOffset + gl_InstanceIndex);

    gl_Position = globals.proj * globals.view * model * vec4(inPosition, 1.0);
}
