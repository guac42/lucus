#ifndef LUCUS_MESHREGISTRY_H
#define LUCUS_MESHREGISTRY_H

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

    uint32_t allocateMesh(const void* vertexData, uint32_t vertexCount, uint32_t vertexSize,
                          const uint32_t* indexData, uint32_t indexCount);

    void destroy(VkDevice device, VmaAllocator allocator);

    VkBuffer getMegaVertexBuffer() const { return megaVertexBuffer; }
    VkBuffer getMegaIndexBuffer() const { return megaIndexBuffer; }

    const MeshAllocation& getMesh(uint32_t meshIndex) const { return allocations[meshIndex]; }
    uint32_t meshCount() const { return static_cast<uint32_t>(allocations.size()); }

private:
    std::vector<MeshAllocation> allocations;
    VkBuffer megaVertexBuffer = VK_NULL_HANDLE;
    VmaAllocation megaVertexAllocation = VK_NULL_HANDLE;
    VkDeviceSize megaVertexCapacity = 0;
    uint32_t nextVertexOffset = 0;

    VkBuffer megaIndexBuffer = VK_NULL_HANDLE;
    VmaAllocation megaIndexAllocation = VK_NULL_HANDLE;
    VkDeviceSize megaIndexCapacity = 0;
    uint32_t nextIndexOffset = 0;
};

#endif //LUCUS_MESHREGISTRY_H
