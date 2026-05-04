// Global bindless set (set 0) declarations

#extension GL_EXT_nonuniform_qualifier : enable

// binding 0: camera matrices and light data
// in global_set.glsl

// binding 1: shared material array
layout(std430, set = 0, binding = 1) readonly buffer MaterialBuffer {
    MaterialData materials[];
};

// binding 2: per-frame transform array
layout(std430, set = 0, binding = 2) readonly buffer TransformBuffer {
    TransformData transforms[];
};

// binding 3: per-frame draw array
layout(std430, set = 0, binding = 3) readonly buffer DrawBuffer {
    DrawData draws[];
};

// binding 4: runtime texture array (PARTIALLY_BOUND | UPDATE_AFTER_BIND)
layout(set = 0, binding = 4) uniform sampler2D materialTextures[];

// push constant: one uint per draw
layout(push_constant) uniform PushConstants {
    mat4 viewProj;
    vec3 viewPos;
    uint drawOffset;
} pc;

// Reconstruct a column-major mat4 from the row-major 4x3 TransformData.
mat4 transformToMat4(TransformData td) {
    return mat4(
        td.transform[0][0], td.transform[1][0], td.transform[2][0], 0.0,
        td.transform[0][1], td.transform[1][1], td.transform[2][1], 0.0,
        td.transform[0][2], td.transform[1][2], td.transform[2][2], 0.0,
        td.transform[0][3], td.transform[1][3], td.transform[2][3], 1.0
    );
}
