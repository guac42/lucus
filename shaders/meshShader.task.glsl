#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

// Set according to the device's maxPreferredTaskWorkGroupInvocations
const uint TASK_SHADER_DISPATCH_X = 32;

layout(local_size_x = TASK_SHADER_DISPATCH_X) in;

struct MeshletPayload {
    uint drawIndex;
    uint meshletBaseIndex;
    uint groupMeshletOffset;

    uint8_t meshletIndices[TASK_SHADER_DISPATCH_X];
};

struct Meshlet {
    vec4 boundingSphere;

    vec3 coneApex;
    float coneCutoff;

    vec3 coneAxis;
    float _pad0;

    uint vertexOffset;
    uint triangleOffset;
    uint vertexCount;
    uint triangleCount;
};

taskPayloadSharedEXT MeshletPayload payload;

layout(set = 1, binding = 1) readonly buffer MeshletBuffer  { Meshlet  meshlets[]; };

// --- Frustum cull: true if sphere is inside all 6 planes ---
// planes should be in the same space as the sphere center (world space here)
bool frustumCull(vec3 center, float radius, vec4 planes[6]) {
    for (int i = 0; i < 6; i++) {
        if (dot(planes[i].xyz, center) + planes[i].w < -radius)
        return false;
    }
    return true;
}

// --- Cone cull: true if meshlet is entirely backfacing ---
bool coneCull(vec3 apex, vec3 axis, float cutoff, vec3 cameraPos) {
    vec3 apexToCamera = normalize(cameraPos - apex);
    return dot(apexToCamera, axis) < cutoff;
}

// Extract world-space frustum planes from viewProj
// Returns planes pointing inward (positive = inside)
void extractFrustumPlanes(mat4 vp, out vec4 planes[6]) {
    // Each plane: xyz = normal, w = offset
    planes[0] = vec4( vp[0][3] + vp[0][0],  vp[1][3] + vp[1][0],
    vp[2][3] + vp[2][0],  vp[3][3] + vp[3][0]); // left
    planes[1] = vec4( vp[0][3] - vp[0][0],  vp[1][3] - vp[1][0],
    vp[2][3] - vp[2][0],  vp[3][3] - vp[3][0]); // right
    planes[2] = vec4( vp[0][3] + vp[0][1],  vp[1][3] + vp[1][1],
    vp[2][3] + vp[2][1],  vp[3][3] + vp[3][1]); // bottom
    planes[3] = vec4( vp[0][3] - vp[0][1],  vp[1][3] - vp[1][1],
    vp[2][3] - vp[2][1],  vp[3][3] - vp[3][1]); // top
    planes[4] = vec4( vp[0][3] + vp[0][2],  vp[1][3] + vp[1][2],
    vp[2][3] + vp[2][2],  vp[3][3] + vp[3][2]); // near
    planes[5] = vec4( vp[0][3] - vp[0][2],  vp[1][3] - vp[1][2],
    vp[2][3] - vp[2][2],  vp[3][3] - vp[3][2]); // far

    // Normalize plane normals
    for (int i = 0; i < 6; i++)
    planes[i] /= length(planes[i].xyz);
}

void main() {

}
