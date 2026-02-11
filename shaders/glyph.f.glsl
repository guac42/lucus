#version 450

// ***** FRAGMENT SHADER UNIFORMS *****
layout(set = 1, binding = 0) uniform sampler2D atlasSampler;

// ***** FRAGMENT SHADER INPUT *****
layout(location = 0) in vec2 inTexCoord;
layout(location = 1) in vec4 inColor;

// ***** FRAGMENT SHADER OUTPUT *****
layout(location = 0) out vec4 outColor;

// ***** FRAGMENT SHADER HELPER FUNCTIONS *****


// ***** FRAGMENT SHADER MAIN FUNCTION *****
void main() {
    vec4 result = inColor;
    result.a *= texture(atlasSampler,inTexCoord).r;
    outColor = result;
}
