#version 450

#include "include/bindless_structs.glsl"
#include "lygia/random.glsl"

layout(set = 0, binding = 0) uniform ComputeUniforms {
    float time;
    uint drawCount;
} uniforms;

// binding 2: per-frame transform array
layout(std430, set = 0, binding = 1) restrict buffer TransformBuffer {
    TransformData transforms[];
};

// binding 3: per-frame draw array
layout(std430, set = 0, binding = 2) restrict readonly buffer DrawBuffer {
    DrawData draws[];
};

// Reconstruct a column-major mat4 from the row-major 4x3 TransformData.
mat4 transformToMat4(TransformData td) {
    return mat4(
    td.transform[0][0], td.transform[1][0], td.transform[2][0], 0.0,
    td.transform[0][1], td.transform[1][1], td.transform[2][1], 0.0,
    td.transform[0][2], td.transform[1][2], td.transform[2][2], 0.0,
    td.transform[0][3], td.transform[1][3], td.transform[2][3], 1.0
    );
}

TransformData mat4ToTransform(mat4 m) {
    TransformData t;
    t.transform[0] = vec4(m[0][0], m[1][0], m[2][0], m[3][0]); // row 0
    t.transform[1] = vec4(m[0][1], m[1][1], m[2][1], m[3][1]); // row 1
    t.transform[2] = vec4(m[0][2], m[1][2], m[2][2], m[3][2]); // row 2
    return t;
}

mat4 translate(vec3 t) {
    return mat4(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        t.x, t.y, t.z, 1.0
    );
}

mat3 rotateXY(float a, float b) {
    return mat3(
        cos(b),  sin(a)*sin(b), -cos(a)*sin(b),
        0.0,     cos(a),         sin(a),
        sin(b), -sin(a)*cos(b),  cos(a)*cos(b)
    );
}

layout (local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

float R = 1.0;

void main() {
    uint index = gl_GlobalInvocationID.x;

    if (index < uniforms.drawCount && (draws[index].flags & APPLY_DANCE) > 0) {
        DrawData draw = draws[index];
        TransformData transform = transforms[draw.transformIndex];

        mat4 m = transformToMat4(transform);

        float time = uniforms.time;
        vec2 params = 3.1415*random2(float(index));

        // A point on a circle with radius R centered at the origin and rotated according to params
        vec3 circlePoint = rotateXY(params.x, params.y) * vec3(R*cos(time), R*sin(time), 0.0);

        m = m * translate(circlePoint);

        transform = mat4ToTransform(m);
        transforms[draw.transformIndex] = transform;
    }
}
