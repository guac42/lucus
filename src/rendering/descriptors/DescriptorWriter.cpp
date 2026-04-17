#include "DescriptorWriter.h"



DescriptorWriter& DescriptorWriter::writeBuffer(uint32_t binding, const AllocatedBuffer& buf,
                                                 VkDeviceSize offset, VkDeviceSize range,
                                                 VkDescriptorType type) {
    VkDescriptorBufferInfo& info = bufferInfos.emplace_back(VkDescriptorBufferInfo{
        .buffer = buf.buffer,
        .offset = offset,
        .range  = range,
    });

    writes.push_back(VkWriteDescriptorSet{
        .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstBinding      = binding,
        .descriptorCount = 1,
        .descriptorType  = type,
        .pBufferInfo     = &info,
    });

    return *this;
}

DescriptorWriter& DescriptorWriter::writeBuffer(uint32_t binding, const AllocatedBuffer& buf,
                                                 VkDescriptorType type) {
    return writeBuffer(binding, buf, 0, VK_WHOLE_SIZE, type);
}

DescriptorWriter& DescriptorWriter::writeImage(uint32_t binding, const AllocatedImage& img,
                                                VkSampler sampler, VkImageLayout layout,
                                                VkDescriptorType type) {
    return writeImage(binding, img.view, sampler, layout, type);
}

DescriptorWriter& DescriptorWriter::writeImage(uint32_t binding, VkImageView view,
                                                VkSampler sampler, VkImageLayout layout,
                                                VkDescriptorType type) {
    VkDescriptorImageInfo& info = imageInfos.emplace_back(VkDescriptorImageInfo{
        .sampler     = sampler,
        .imageView   = view,
        .imageLayout = layout,
    });

    writes.push_back(VkWriteDescriptorSet{
        .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstBinding      = binding,
        .descriptorCount = 1,
        .descriptorType  = type,
        .pImageInfo      = &info,
    });

    return *this;
}

void DescriptorWriter::updateSet(VkDevice device, VkDescriptorSet set) {
    for (auto& write : writes) {
        write.dstSet = set;
    }
    vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void DescriptorWriter::clear() {
    bufferInfos.clear();
    imageInfos.clear();
    writes.clear();
}