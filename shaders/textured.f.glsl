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
layout(set = 1, binding = 1) uniform sampler2D albedoSampler;
layout(set = 1, binding = 2) uniform sampler2D normalSampler;

// ***** FRAGMENT SHADER INPUT *****
layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;

// ***** FRAGMENT SHADER OUTPUT *****
layout(location = 0) out vec4 outColor;

// ***** FRAGMENT SHADER HELPER FUNCTIONS *****


// ***** FRAGMENT SHADER MAIN FUNCTION *****
void main() {
    vec3 diffuseColor = texture(albedoSampler, fragTexCoord).rgb;
    // TODO: Get world space normal, not object space
    vec3 normalVector = texture(normalSampler, fragTexCoord).xzy;
    normalVector = normalize(normalVector);
    vec3 viewVector = normalize(globals.camera - fragPos);

    // Directional Lighting
    vec3 lightVector = normalize(-globals.lightDir);
    // diffuse
    float diff = max(dot(normalVector, lightVector), 0.0);
    // specular
    vec3 reflectVector = reflect(-lightVector, normalVector);
    float spec = pow(max(dot(viewVector, reflectVector), 0.0), 16.0);
    // combine
    vec3 ambient = 0.05 * diffuseColor;
    vec3 diffuse = globals.lightColor * diff * diffuseColor;
    vec3 specular = globals.lightColor * spec * diffuseColor;

    vec3 result = (ambient + diffuse + specular);

    outColor = vec4(result, 1.0);
}
