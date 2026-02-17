#version 450

// ***** VERTEX SHADER UNIFORMS *****
#include "include/global_uniforms.glsl"

layout(set = 2, binding = 0) uniform ModelUniforms {
    mat4 normalMatrix;
    mat4 transform;
} model;

// ***** VERTEX SHADER INPUT *****
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;

// ***** VERTEX SHADER OUTPUT *****
layout(location = 0) out vec3 fragPos;
layout(location = 1) out vec3 fragNormal;

// ***** VERTEX SHADER HELPER FUNCTIONS *****


// ***** VERTEX SHADER MAIN FUNCTION *****
void main() {
    fragPos = vec3(model.transform * vec4(inPosition, 1.0));
    fragNormal = mat3(model.normalMatrix) * inNormal;

    gl_Position = globals.proj * globals.view * model.transform * vec4(inPosition, 1.0);
}