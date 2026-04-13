#ifndef VULKANENGINE_DESCRIPTORWRITER_H
#define VULKANENGINE_DESCRIPTORWRITER_H

#include <vulkan/vulkan.h>
#include <deque>
#include <vector>
#include "../VulkanBuffer.h"
#include "../VulkanImage.h"

class DescriptorWriter {
public:
    // Buffer bindings
    DescriptorWriter& writeBuffer(uint32_t binding, const AllocatedBuffer& buf,
                                  VkDeviceSize offset, VkDeviceSize range,
                                  VkDescriptorType type);

    // Convenience: write the whole buffer
    DescriptorWriter& writeBuffer(uint32_t binding, const AllocatedBuffer& buf,
                                  VkDescriptorType type);

    // Image + sampler binding (combined image sampler or storage image)
    DescriptorWriter& writeImage(uint32_t binding, const AllocatedImage& img,
                                 VkSampler sampler, VkImageLayout layout,
                                 VkDescriptorType type);

    // Raw image view overload for cases without an AllocatedImage
    DescriptorWriter& writeImage(uint32_t binding, VkImageView view,
                                 VkSampler sampler, VkImageLayout layout,
                                 VkDescriptorType type);

    void updateSet(VkDevice device, VkDescriptorSet set);
    void clear();

private:
    // deque keeps existing elements stable as new ones are pushed
    std::deque<VkDescriptorBufferInfo> bufferInfos;
    std::deque<VkDescriptorImageInfo>  imageInfos;
    std::vector<VkWriteDescriptorSet>  writes;
};

#endif //VULKANENGINE_DESCRIPTORWRITER_H