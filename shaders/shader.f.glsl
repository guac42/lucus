#version 450

// ***** FRAGMENT SHADER UNIFORMS *****
/*layout(binding = 0) uniform UniformBufferObject {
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

// ***** FRAGMENT SHADER INPUT *****
layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;

// ***** FRAGMENT SHADER OUTPUT *****
layout(location = 0) out vec4 outColor;

// ***** FRAGMENT SHADER HELPER FUNCTIONS *****


// ***** FRAGMENT SHADER MAIN FUNCTION *****
void main() {
    vec3 normalVector = normalize(fragNormal);
    vec3 viewVector = normalize(globals.camera - fragPos);

    // Directional Lighting
    vec3 lightVector = normalize(-globals.lightDir);
    // diffuse
    float diff = max(dot(normalVector, lightVector), 0.0);
    // specular
    vec3 reflectVector = reflect(-lightVector, normalVector);
    float spec = pow(max(dot(viewVector, reflectVector), 0.0), object.shininess);
    // combine
    vec3 ambient = object.ambientColor;
    vec3 diffuse = globals.lightColor * diff * object.diffuseColor;
    vec3 specular = globals.lightColor * spec * object.specularColor;

    vec3 result = (ambient + diffuse + specular);

    outColor = vec4(result, 1.0);
}