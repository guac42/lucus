#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

#include "include/global_set.glsl"
#include "include/bindless_structs.glsl"
#include "include/bindless_set.glsl"

// Set according to the device's maxPreferredTaskWorkGroupInvocations
const uint TASK_SHADER_DISPATCH_X = 32;

layout(local_size_x = TASK_SHADER_DISPATCH_X) in;

struct MeshletPayload {
    uint drawIndex;
    uint meshletBaseIndex;

    uint8_t meshletIndices[TASK_SHADER_DISPATCH_X];
};

struct Meshlet {
    uint vertexOffset;
    uint triangleOffset;
    uint8_t vertexCount;
    uint8_t triangleCount;

    int16_t refined;
    uint _pad0;

    vec4 boundingSphere;

    vec3 coneAxis;
    uint group;

    vec3 coneApex;
    float coneCutoff;
};

struct Group {
    vec4 boundingSphere;
    float simplifiedError;
    int depth;
    uint _pad0;
    uint _pad1;
};

taskPayloadSharedEXT MeshletPayload payload;

layout(set = 1, binding = 1) readonly buffer MeshletBuffer { Meshlet  meshlets[]; };
layout(set = 1, binding = 4) readonly buffer GroupBuffer   { Group groups[]; };

layout(set = 1, binding = 5) uniform MeshletUniforms {
    uint debugMode; // 0 - None, 1 - meshlets, 2 - LOD
    float pixelErrorThreshold;
} uniforms;

// --- Frustum cull: true if sphere is inside all 6 planes ---
// planes should be in the same space as the sphere center (world space)
bool frustumCull(vec4 sphere, vec4 planes[6]) {
    for (int i = 0; i < 6; i++) {
        float dist = dot(planes[i].xyz, sphere.xyz) + planes[i].w;
        if (dist < -sphere.w) {
            return false;
        }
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

const float cameraNear = 0.01;

float projectError(vec3 center, float radius, float error) {
    float d = max(cameraNear, length(center - globals.camera) - radius);
    return error / d * (globals.camCotFov * 0.5);
}

void main() {
    uint8_t localID      = uint8_t(gl_LocalInvocationID.x);
    uint batchBase    = gl_WorkGroupID.x * TASK_SHADER_DISPATCH_X;
    uint meshletIndex = batchBase + gl_LocalInvocationID.x;

    DrawData draw = draws[pc.drawOffset + gl_WorkGroupID.y];
    mat4 model    = transformToMat4(transforms[draw.transformIndex]);
    mat4 viewProj = globals.proj * globals.view;

    vec4 frustumPlanes[6];
    extractFrustumPlanes(viewProj, frustumPlanes);

    bool visible = false;

    // TODO: This is incredibly broken, don't pass the meshlet count this way
    if (meshletIndex < draw._pad0) {
        Meshlet m = meshlets[meshletIndex];

        // Transform bounding sphere center to world space
        vec3 worldCenter = vec3(model * vec4(m.boundingSphere.xyz, 1.0));
        float worldRadius = m.boundingSphere.w * length(vec3(model[0])); // uniform scale only
        vec4 worldBounds = vec4(worldCenter, worldRadius);

        Group group = groups[m.group];
        vec3 groupCenter = vec3(model * vec4(group.boundingSphere.xyz, 1.0));
        float groupRadius = group.boundingSphere.w * length(vec3(model[0])); // uniform scale only

        // TODO: I think we need to scale error from object space into world space (like the radius)
        bool lodSelect = projectError(groupCenter, groupRadius, group.simplifiedError) > uniforms.pixelErrorThreshold;

        if (m.refined >= 0) {
            // Check that the finer group it came from is too detailed to use
            // (i.e. the refined group's error exceeds threshold — we are the right level)
            vec3  refinedCenter = vec3(model * vec4(groups[m.refined].boundingSphere.xyz, 1.0));
            float refinedRadius = groups[m.refined].boundingSphere.w * length(vec3(model[0]));
            // TODO: I think we need to scale error from object space into world space (like the radius)
            float refinedScreen = projectError(refinedCenter, refinedRadius, groups[m.refined].simplifiedError);
            lodSelect = lodSelect && (refinedScreen <= uniforms.pixelErrorThreshold);
        }

        // --- Spatial culling (only bother if LOD selected) ---
        if (lodSelect) {
            // Frustum cull
            visible = frustumCull(worldBounds, frustumPlanes);

            // Cone cull (only if passed frustum)
            if (visible) {
                // Transform cone to world space
                vec3 worldApex = vec3(model * vec4(m.coneApex, 1.0));
                vec3 worldAxis = normalize(mat3(model) * m.coneAxis);

                // if (dot(normalize(cone_apex - camera_position), cone_axis) >= cone_cutoff) reject();
                if (dot(normalize(worldApex - globals.camera), worldAxis) >= m.coneCutoff) {
                    visible = false;
                }
            }
        }
    }

    // Compact surviving meshlets using subgroup ballot
    uvec4 ballot       = subgroupBallot(visible);
    uint  survivorCount = subgroupBallotBitCount(ballot);
    uint  slot          = subgroupBallotExclusiveBitCount(ballot);

    if (localID == 0) {
        payload.drawIndex        = pc.drawOffset + gl_WorkGroupID.y;
        payload.meshletBaseIndex = batchBase;
    }

    if (visible)
        payload.meshletIndices[slot] = localID; // local offset into batch

    EmitMeshTasksEXT(survivorCount, 1, 1);
}
