#ifndef VULKANENGINE_MESHREGISTRY_H
#define VULKANENGINE_MESHREGISTRY_H

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"
#include <vector>
#include <cstdint>

struct MeshAllocation {
    uint32_t vertexOffset;      // Offset into megaVertexBuffer (in vertices, not bytes)
    uint32_t firstIndex;        // Offset into megaIndexBuffer (in indices, not bytes)
    uint32_t indexCount;
    uint32_t vertexCount;
};

class MeshRegistry {
public:
    void init(VkDevice device, VmaAllocator allocator, VkDeviceSize initialVertexCapacity, VkDeviceSize initialIndexCapacity);

    MeshAllocation allocateMesh(const void* vertexData, uint32_t vertexCount, uint32_t vertexSize,
                                const uint32_t* indexData, uint32_t indexCount);

    void destroy(VkDevice device, VmaAllocator allocator);

    VkBuffer getMegaVertexBuffer() const { return megaVertexBuffer; }
    VkBuffer getMegaIndexBuffer() const { return megaIndexBuffer; }

private:
    VkBuffer megaVertexBuffer = VK_NULL_HANDLE;
    VmaAllocation megaVertexAllocation = VK_NULL_HANDLE;
    VkDeviceSize megaVertexCapacity = 0;
    uint32_t nextVertexOffset = 0;

    VkBuffer megaIndexBuffer = VK_NULL_HANDLE;
    VmaAllocation megaIndexAllocation = VK_NULL_HANDLE;
    VkDeviceSize megaIndexCapacity = 0;
    uint32_t nextIndexOffset = 0;
};

#endif //VULKANENGINE_MESHREGISTRY_H
