#include "MaterialRegistry.h"

#include <stdexcept>

void MaterialRegistry::init(VmaAllocator allocator) {
    materialBuffer = VulkanBuffer::createMappedBuffer(
        allocator,
        sizeof(MaterialData) * MAX_MATERIALS,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
}

uint32_t MaterialRegistry::registerMaterial(const MaterialData& data) {
    if (materials.size() >= MAX_MATERIALS) {
        throw std::runtime_error("MaterialRegistry: MAX_MATERIALS exceeded");
    }

    const uint32_t index = static_cast<uint32_t>(materials.size());
    materials.push_back(data);

    static_cast<MaterialData*>(materialBuffer.mapped)[index] = data;
    return index;
}

void MaterialRegistry::setTextureIndices(uint32_t materialIndex, uint32_t albedoIdx, uint32_t normalIdx) {
    materials[materialIndex].albedoTextureIndex = albedoIdx;
    materials[materialIndex].normalTextureIndex = normalIdx;

    auto* ptr = static_cast<MaterialData*>(materialBuffer.mapped);
    ptr[materialIndex].albedoTextureIndex = albedoIdx;
    ptr[materialIndex].normalTextureIndex = normalIdx;
}

void MaterialRegistry::destroy(VmaAllocator allocator) {
    materialBuffer.destroy(allocator);
}
