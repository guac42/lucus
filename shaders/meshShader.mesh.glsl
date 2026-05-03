#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

#include "include/global_set.glsl"
#include "include/bindless_structs.glsl"
#include "include/bindless_set.glsl"

const uint MAX_VERTS = 64;
const uint MAX_TRIS  = 126;
const uint TASK_SHADER_DISPATCH_X = 32;

layout(local_size_x = 32) in;
layout(triangles, max_vertices = MAX_VERTS, max_primitives = MAX_TRIS) out;

const uint COLOR_MAP_COUNT = 14;
const vec3 COLOR_MAP[COLOR_MAP_COUNT] = {
    vec3(0.188, 0.071, 0.231),
    vec3(0.255, 0.282, 0.667),
    vec3(0.271, 0.498, 0.945),
    vec3(0.216, 0.702, 0.945),
    vec3(0.141, 0.859, 0.737),
    vec3(0.247, 0.953, 0.486),
    vec3(0.514, 0.992, 0.286),
    vec3(0.741, 0.949, 0.22),
    vec3(0.898, 0.839, 0.22),
    vec3(0.98, 0.663, 0.192),
    vec3(0.957, 0.431, 0.122),
    vec3(0.843, 0.22, 0.031),
    vec3(0.659, 0.075, 0.004),
    vec3(0.478, 0.016, 0.012),
};

// ---- Descriptor bindings ----
struct Vertex {
    vec3 position;
    float uvX;
    vec3 normal;
    float uvY;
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

struct MeshletPayload {
    uint drawIndex;
    uint meshletBaseIndex;

    uint8_t meshletIndices[TASK_SHADER_DISPATCH_X];
};
taskPayloadSharedEXT MeshletPayload payload;

layout(set = 1, binding = 0) readonly buffer VertexBuffer   { Vertex   vertices[];         };
layout(set = 1, binding = 1) readonly buffer MeshletBuffer  { Meshlet  meshlets[];         };
layout(set = 1, binding = 2) readonly buffer MeshletVerts   { uint     meshletVertices[];  };
layout(set = 1, binding = 3) readonly buffer MeshletTris    { uint8_t  meshletTriangles[]; };
layout(set = 1, binding = 4) readonly buffer GroupBuffer    { Group    groups[];           };

layout(set = 1, binding = 5) uniform MeshletUniforms {
    uint debugMode; // 0 - None, 1 - meshlets, 2 - LOD
    float pixelErrorThreshold;
} uniforms;

// ---- Per-vertex outputs ----
layout(location = 0) out vec3 outPos[];
layout(location = 1) out vec3 outNormal[];
layout(location = 2) out vec2 outUV[];
layout(location = 3) perprimitiveEXT out uint outMatIndex[];
layout(location = 4) flat out vec3 outColor[];

void main()
{
    uint8_t localMeshletOffset = payload.meshletIndices[gl_WorkGroupID.x];
    uint meshletIndex       = payload.meshletBaseIndex + localMeshletOffset;

    Meshlet m = meshlets[meshletIndex];
    DrawData draw = draws[payload.drawIndex];
    mat4 model     = transformToMat4(transforms[draw.transformIndex]);
    mat3 normalMat = transpose(inverse(mat3(model)));

    vec3 color;
    if (uniforms.debugMode == 1) {
        uint hash = meshletIndex * 747796405u + 2891336453u;
        color = vec3(
            (hash & 0xFFu) / 255.0,
            ((hash >> 8) & 0xFFu) / 255.0,
            ((hash >> 16) & 0xFFu) / 255.0
        );
    } else {
        color = COLOR_MAP[groups[m.group].depth % COLOR_MAP_COUNT];
    }

    SetMeshOutputsEXT(m.vertexCount, m.triangleCount);

    // Loop Approach: theoretically the same as the branch approach
    for (uint i = gl_LocalInvocationIndex; i < m.vertexCount; i += gl_WorkGroupSize.x) {
        uint index = meshletVertices[m.vertexOffset + i];
        Vertex v = vertices[index];
        gl_MeshVerticesEXT[i].gl_Position = globals.proj * globals.view * model * vec4(v.position, 1.0);
        outPos[i] = vec3(model * vec4(v.position, 1.0));
        outNormal[i] = normalMat * v.normal;
        outUV[i]     = vec2(v.uvX, v.uvY);
        outColor[i] = color;
    }

    for (uint i = gl_LocalInvocationIndex; i < m.triangleCount; i += gl_WorkGroupSize.x) {
        uint base = m.triangleOffset + i * 3;
        gl_PrimitiveTriangleIndicesEXT[i] = uvec3(meshletTriangles[base], meshletTriangles[base + 1], meshletTriangles[base + 2]);
        outMatIndex[i] = draw.materialIndex;
    }
}
