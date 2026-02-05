#version 450

layout(set = 0, binding = 0) uniform GlobalUniforms {
    mat4 view;
    mat4 proj;
    vec3 camera;

    vec3 lightDir;
    vec3 lightColor;
} globals;

layout(set = 1, binding = 0) uniform TexturedObjectUniforms {
    mat4 normalMatrix;
    mat4 model;
} object;
layout(set = 1, binding = 1) uniform sampler2D texSampler;

// ***** FRAGMENT SHADER INPUT *****
layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;

// ***** FRAGMENT SHADER OUTPUT *****
layout(location = 0) out vec4 outColor;

// ***** FRAGMENT SHADER HELPER FUNCTIONS *****


// ***** FRAGMENT SHADER MAIN FUNCTION *****
void main() {
    outColor = texture(texSampler, fragTexCoord);
}
