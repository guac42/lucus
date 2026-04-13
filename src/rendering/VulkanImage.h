#ifndef VULKANENGINE_VULKANIMAGE_H
#define VULKANENGINE_VULKANIMAGE_H

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"

struct AllocatedImage {
    VkImage       image      = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView   view       = VK_NULL_HANDLE;
    VkFormat      format     = VK_FORMAT_UNDEFINED;

    [[nodiscard]] bool isValid() const { return image != VK_NULL_HANDLE; }
    void destroy(VmaAllocator allocator, VkDevice device);
};

namespace VulkanImage {
    // Allocate a device-local image via VMA (no view created).
    // Caller must include VK_IMAGE_USAGE_TRANSFER_DST_BIT in usage when uploading pixels.
    AllocatedImage createGpuImage(VmaAllocator allocator,
                                   uint32_t width, uint32_t height,
                                   VkFormat format,
                                   VkImageTiling tiling,
                                   VkImageUsageFlags usage);

    // Create a VkImageView and assign it to img.view.
    void attachView(VkDevice device, AllocatedImage& img, VkImageAspectFlags aspectFlags);

    // Transition the image layout via a one-time-submit command buffer.
    void transitionLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout);

    // Upload pixel data: stages through a transient CPU buffer, transitions
    // UNDEFINED -> TRANSFER_DST_OPTIMAL, copies, then TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL.
    void uploadPixels(VmaAllocator allocator, VkDevice device,
                      VkCommandPool commandPool, VkQueue graphicsQueue,
                      VkImage image, uint32_t width, uint32_t height,
                      const void* data, VkDeviceSize size);
}

#endif //VULKANENGINE_VULKANIMAGE_H
