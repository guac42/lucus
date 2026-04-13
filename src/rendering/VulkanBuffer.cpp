#include "VulkanBuffer.h"

#include <cstring>
#include <stdexcept>

#include "../utils/VulkanUtils.h"

void AllocatedBuffer::destroy(VmaAllocator allocator) {
    if (buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator, buffer, allocation);
        buffer = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;
        mapped = nullptr;
    }
}

namespace VulkanBuffer {
    AllocatedBuffer createGpuBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage) {
        VkBufferCreateInfo bufferInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };

        VmaAllocationCreateInfo allocInfo{
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        };

        AllocatedBuffer result{};
        if (vmaCreateBuffer(allocator, &bufferInfo, &allocInfo,
                            &result.buffer, &result.allocation, nullptr) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create GPU buffer");
        }
        return result;
    }

    AllocatedBuffer createMappedBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage) {
        VkBufferCreateInfo bufferInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };

        VmaAllocationCreateInfo allocInfo{
            .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO,
        };

        VmaAllocationInfo allocResult{};
        AllocatedBuffer result{};
        if (vmaCreateBuffer(allocator, &bufferInfo, &allocInfo,
                            &result.buffer, &result.allocation, &allocResult) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create mapped buffer");
        }
        result.mapped = allocResult.pMappedData;
        return result;
    }

    void uploadToBuffer(VmaAllocator allocator, VkDevice device, VkCommandPool commandPool,
                        VkQueue graphicsQueue, VkBuffer dst, VkDeviceSize dstOffset,
                        const void* data, VkDeviceSize size) {
        // Create a transient staging buffer
        VkBufferCreateInfo stagingInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };

        VmaAllocationCreateInfo stagingAllocInfo{
            .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO,
        };

        VkBuffer stagingBuffer{};
        VmaAllocation stagingAllocation{};
        VmaAllocationInfo stagingResult{};
        if (vmaCreateBuffer(allocator, &stagingInfo, &stagingAllocInfo,
                            &stagingBuffer, &stagingAllocation, &stagingResult) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create staging buffer");
        }

        memcpy(stagingResult.pMappedData, data, static_cast<size_t>(size));

        VulkanUtils::submitSingleTimeCommands(device, commandPool, graphicsQueue, [&](VkCommandBuffer cmdBuf) {
            VkBufferCopy copyRegion{
                .srcOffset = 0,
                .dstOffset = dstOffset,
                .size = size,
            };
            vkCmdCopyBuffer(cmdBuf, stagingBuffer, dst, 1, &copyRegion);
        });

        vmaDestroyBuffer(allocator, stagingBuffer, stagingAllocation);
    }
} // namespace VulkanBuffer
