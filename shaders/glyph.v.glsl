#version 450

// ***** VERTEX SHADER UNIFORMS *****
#include "include/global_uniforms.glsl"

// ***** VERTEX SHADER INPUT *****
layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec2 inTexCoord;
layout(location = 2) in vec4 inColor;

// ***** VERTEX SHADER OUTPUT *****
layout(location = 0) out vec2 outTexCoord;
layout(location = 1) out vec4 outColor;

// ***** VERTEX SHADER HELPER FUNCTIONS *****


// ***** VERTEX SHADER MAIN FUNCTION *****
void main() {
    outTexCoord = inTexCoord;
    outColor = inColor;

    gl_Position = globals.screenProj * vec4(inPosition, 0.0, 1.0);
}
