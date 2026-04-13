// GPU-side struct definitions — must match BindlessStructs.h (std430 layout)

struct MaterialData {
    vec4  albedoTint;
    vec4  phongDiffuse;
    vec4  phongSpecular;
    float shininess;
    float _pad0, _pad1, _pad2;
    uint  albedoTextureIndex;   // UINT32_MAX = no texture
    uint  normalTextureIndex;
    uint  materialFlags;        // bit 0 = has albedo tex, bit 1 = phong
    uint  _pad3;
};

struct TransformData {
    vec4 transform[3];          // row-major 4x3 world matrix
};

struct DrawData {
    uint materialIndex;
    uint transformIndex;
    uint vertexOffset;          // reserved for megabuffer vertex fetch
    uint _pad;
};
