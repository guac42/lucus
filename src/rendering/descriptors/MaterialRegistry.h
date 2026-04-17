#ifndef LUCUS_MATERIALREGISTRY_H
#define LUCUS_MATERIALREGISTRY_H

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"
#include "BindlessStructs.h"
#include "../VulkanBuffer.h"
#include <vector>

class MaterialRegistry {
public:
    static constexpr uint32_t MAX_MATERIALS = 64;

    void init(VmaAllocator allocator);

    uint32_t registerMaterial(const MaterialData& data);

    void setTextureIndices(uint32_t materialIndex, uint32_t albedoIdx, uint32_t normalIdx);

    void destroy(VmaAllocator allocator);

    [[nodiscard]] VkBuffer getBuffer() const { return materialBuffer.buffer; }
    [[nodiscard]] bool isTransparent(uint32_t materialIndex) const { return materials[materialIndex].materialFlags & MaterialFlags::TRANSPARENT; }
    [[nodiscard]] const MaterialData& getMaterialData(uint32_t materialIndex) const { return materials[materialIndex]; }
    [[nodiscard]] uint32_t materialCount() const { return static_cast<uint32_t>(materials.size()); }

private:
    AllocatedBuffer materialBuffer;
    std::vector<MaterialData> materials;
};

#endif //LUCUS_MATERIALREGISTRY_H
