#ifndef LUCUS_BINDLESSSTRUCTS_H
#define LUCUS_BINDLESSSTRUCTS_H

#include <glm/glm.hpp>
#include <cstdint>

// All structures use std430 layout for GLSL compatibility
// Note: vec3 must be padded to vec4 in std430

namespace MaterialFlags {
    constexpr uint32_t NONE               = 0;
    constexpr uint32_t HAS_ALBEDO_TEXTURE = 1 << 0;
    constexpr uint32_t HAS_NORMAL_MAP     = 1 << 1;
    constexpr uint32_t HAS_ROUGHNESS_MAP  = 1 << 2;
    constexpr uint32_t TRANSPARENT        = 1 << 3;
}

namespace DrawFlags {
    constexpr uint32_t NONE               = 0;
    constexpr uint32_t APPLY_DANCE        = 1 << 0;
}

struct MaterialData {
    glm::vec4 albedoTint;           // 16 bytes
    glm::vec4 phongDiffuse;         // 16 bytes
    glm::vec4 phongSpecular;        // 16 bytes (includes padding)
    float shininess;                // 4 bytes
    float _pad0, _pad1, _pad2;      // 12 bytes padding
    uint32_t albedoTextureIndex;    // 4 bytes (UINT32_MAX = no texture)
    uint32_t normalTextureIndex;    // 4 bytes
    uint32_t materialFlags;         // 4 bytes
    uint32_t _pad3;                 // 4 bytes padding
    // Total: 80 bytes
};

struct TransformData {
    glm::vec4 transform[3];         // 48 bytes - row-major 4x3 world matrix
    // Each vec4 represents a row: [m00 m01 m02 m03], [m10 m11 m12 m13], [m20 m21 m22 m23]
    // Total: 48 bytes
};

struct DrawData {
    uint32_t materialIndex;         // 4 bytes
    uint32_t transformIndex;        // 4 bytes
    uint32_t vertexOffset;          // 4 bytes - offset into megaVertexBuffer
    uint32_t flags;                 // 4 bytes padding
    // Total: 16 bytes
};

#endif //LUCUS_BINDLESSSTRUCTS_H
