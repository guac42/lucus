#version 450

#include "include/global_uniforms.glsl"

layout(set = 1, binding = 0) uniform TexturedObjectUniforms {
    mat4 normalMatrix;
    mat4 model;
} object;

// ***** VERTEX SHADER INPUT *****
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;

// ***** VERTEX SHADER OUTPUT *****
layout(location = 0) out vec3 fragPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragTexCoord;

// ***** VERTEX SHADER HELPER FUNCTIONS *****


// ***** VERTEX SHADER MAIN FUNCTION *****
void main() {
    fragPos = vec3(object.model * vec4(inPosition, 1.0));
    fragNormal = mat3(object.normalMatrix) * inNormal;
    fragTexCoord = inTexCoord;

    gl_Position = globals.proj * globals.view * object.model * vec4(inPosition, 1.0);
}
