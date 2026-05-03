// Global bindless set (set 0) declarations

// binding 0: camera matrices and light data
layout(set = 0, binding = 0) uniform GlobalUniforms {
    mat4 screenProj;
    mat4 view;
    mat4 proj;
    vec3 camera;
    float camCotFov;
    vec3 lightDir;
    vec3 lightColor;
} globals;
