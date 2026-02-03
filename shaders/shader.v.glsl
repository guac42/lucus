#version 450

// ***** VERTEX SHADER UNIFORMS *****
/*layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 normalMatrix;
    mat4 model;

    mat4 view;
    mat4 proj;
    vec3 camera;

    vec3 lightDir;
    vec3 lightColor;

    vec3 ambientColor;
    vec3 diffuseColor;
    vec3 specularColor;
} ubo;*/

layout(set = 0, binding = 0) uniform GlobalUniforms {
    mat4 view;
    mat4 proj;
    vec3 camera;

    vec3 lightDir;
    vec3 lightColor;
} globals;

layout(set = 1, binding = 0) uniform ObjectUniforms {
    mat4 normalMatrix;
    mat4 model;

    vec3 ambientColor;
    vec3 diffuseColor;
    vec3 specularColor;
    float shininess;
} object;

// ***** VERTEX SHADER INPUT *****
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;

// ***** VERTEX SHADER OUTPUT *****
layout(location = 0) out vec3 fragPos;
layout(location = 1) out vec3 fragNormal;

// ***** VERTEX SHADER HELPER FUNCTIONS *****


// ***** VERTEX SHADER MAIN FUNCTION *****
void main() {
    fragPos = vec3(object.model * vec4(inPosition, 1.0));
    fragNormal = mat3(object.normalMatrix) * inNormal;

    gl_Position = globals.proj * globals.view * object.model * vec4(inPosition, 1.0);
}