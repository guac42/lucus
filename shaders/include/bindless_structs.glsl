// GPU-side struct definitions — must match BindlessStructs.h (std430 layout)

// Material flags
#define HAS_ALBEDO_TEXTURE  (1u << 0)
#define HAS_NORMAL_MAP      (1u << 1)
#define HAS_ROUGHNESS_MAP   (1u << 2)
#define TRANSPARENT         (1u << 3)

// Draw flags
#define APPLY_DANCE (1u << 0)

struct MaterialData {
    vec4  albedoTint;
    vec4  phongDiffuse;
    vec4  phongSpecular;
    float shininess;
    float _pad0, _pad1, _pad2;
    uint  albedoTextureIndex;   // UINT32_MAX = no texture
    uint  normalTextureIndex;
    uint  materialFlags;        // Material flags ^^
    uint  _pad3;
};

struct TransformData {
    vec4 transform[3];          // row-major 4x3 world matrix
};

struct DrawData {
    uint materialIndex;
    uint transformIndex;
    uint vertexOffset;          // reserved for megabuffer vertex fetch
    uint flags;                 // Draw flags ^^
};
