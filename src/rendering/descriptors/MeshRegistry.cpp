#include "MeshRegistry.h"
#include "vk_mem_alloc.h"
#include <stdexcept>
#include <cstring>

void MeshRegistry::init(VkDevice device, VmaAllocator allocator, VkDeviceSize initialVertexCapacity, VkDeviceSize initialIndexCapacity) {
    megaVertexCapacity = initialVertexCapacity;
    megaIndexCapacity = initialIndexCapacity;
    nextVertexOffset = 0;
    nextIndexOffset = 0;

    // Create mega vertex buffer
    VkBufferCreateInfo vertexBufferInfo{};
    vertexBufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    vertexBufferInfo.size = megaVertexCapacity;
    vertexBufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    vertexBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo vertexAllocInfo{};
    vertexAllocInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    vertexAllocInfo.flags = 0;

    if (vmaCreateBuffer(allocator, &vertexBufferInfo, &vertexAllocInfo, &megaVertexBuffer, &megaVertexAllocation, nullptr) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create mega vertex buffer");
    }

    // Create mega index buffer (using uint32 indices)
    VkBufferCreateInfo indexBufferInfo{};
    indexBufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    indexBufferInfo.size = megaIndexCapacity;
    indexBufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    indexBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo indexAllocInfo{};
    indexAllocInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    indexAllocInfo.flags = 0;

    if (vmaCreateBuffer(allocator, &indexBufferInfo, &indexAllocInfo, &megaIndexBuffer, &megaIndexAllocation, nullptr) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create mega index buffer");
    }
}

uint32_t MeshRegistry::allocateMesh(const void* vertexData, uint32_t vertexCount, uint32_t vertexSize,
                                    const uint32_t* indexData, uint32_t indexCount) {
    MeshAllocation allocation{};
    allocation.vertexOffset = nextVertexOffset;
    allocation.firstIndex = nextIndexOffset;
    allocation.indexCount = indexCount;
    allocation.vertexCount = vertexCount;

    // Note: Actual upload to GPU will happen via staging buffer in the calling code
    // This just reserves space and returns offsets

    const VkDeviceSize vertexBytes = static_cast<VkDeviceSize>(vertexCount) * vertexSize;
    const VkDeviceSize indexBytes = static_cast<VkDeviceSize>(indexCount) * sizeof(uint32_t);

    if ((nextVertexOffset * vertexSize + vertexBytes) > megaVertexCapacity) {
        throw std::runtime_error("Mega vertex buffer capacity exceeded");
    }

    if ((nextIndexOffset * sizeof(uint32_t) + indexBytes) > megaIndexCapacity) {
        throw std::runtime_error("Mega index buffer capacity exceeded");
    }

    nextVertexOffset += vertexCount;
    nextIndexOffset += indexCount;

    allocations.push_back(allocation);
    return static_cast<uint32_t>(allocations.size() - 1);
}

void MeshRegistry::destroy(VkDevice device, VmaAllocator allocator) {
    if (megaVertexBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator, megaVertexBuffer, megaVertexAllocation);
        megaVertexBuffer = VK_NULL_HANDLE;
        megaVertexAllocation = VK_NULL_HANDLE;
    }

    if (megaIndexBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator, megaIndexBuffer, megaIndexAllocation);
        megaIndexBuffer = VK_NULL_HANDLE;
        megaIndexAllocation = VK_NULL_HANDLE;
    }
}
