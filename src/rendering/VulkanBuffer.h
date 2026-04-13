#ifndef VULKANENGINE_VULKANBUFFER_H
#define VULKANENGINE_VULKANBUFFER_H

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"
#include <cstdint>

struct AllocatedBuffer {
    VkBuffer      buffer     = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    void*         mapped     = nullptr;  // non-null when persistently mapped

    [[nodiscard]] bool isValid() const { return buffer != VK_NULL_HANDLE; }
    void destroy(VmaAllocator allocator);
};

namespace VulkanBuffer {
    // Create GPU-only device-local buffer (caller must include TRANSFER_DST in usage)
    AllocatedBuffer createGpuBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage);

    // Create CPU-to-GPU persistently-mapped buffer (sets mapped ptr)
    AllocatedBuffer createMappedBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage);

    // Upload data to GPU buffer via a transient staging buffer (creates + destroys staging internally)
    void uploadToBuffer(VmaAllocator allocator, VkDevice device, VkCommandPool commandPool,
                        VkQueue graphicsQueue, VkBuffer dst, VkDeviceSize dstOffset,
                        const void* data, VkDeviceSize size);

    // Convenience overload: dstOffset = 0
    inline void uploadToBuffer(VmaAllocator allocator, VkDevice device, VkCommandPool commandPool,
                                VkQueue graphicsQueue, VkBuffer dst,
                                const void* data, VkDeviceSize size) {
        uploadToBuffer(allocator, device, commandPool, graphicsQueue, dst, 0, data, size);
    }

    // Template convenience: typed pointer + element count
    template<typename T>
    void uploadToBuffer(VmaAllocator allocator, VkDevice device, VkCommandPool commandPool,
                        VkQueue graphicsQueue, VkBuffer dst, VkDeviceSize dstOffset,
                        const T* data, uint32_t count) {
        uploadToBuffer(allocator, device, commandPool, graphicsQueue, dst, dstOffset,
                       static_cast<const void*>(data), sizeof(T) * count);
    }
}

#endif //VULKANENGINE_VULKANBUFFER_H