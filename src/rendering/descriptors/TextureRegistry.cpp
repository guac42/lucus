#include "TextureRegistry.h"
#include <array>
#include <stdexcept>

void TextureRegistry::init(VkDevice device, uint32_t frameCount) {
    // ---------------------------------------------------------------
    // Build the descriptor set layout (all five bindings).
    // Only binding 4 carries PARTIALLY_BOUND | UPDATE_AFTER_BIND.
    // ---------------------------------------------------------------
    std::array<VkDescriptorBindingFlags, 5> bindingFlags{};
    bindingFlags[0] = 0;
    bindingFlags[1] = 0;
    bindingFlags[2] = 0;
    bindingFlags[3] = 0;
    bindingFlags[4] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;

    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{};
    flagsInfo.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    flagsInfo.bindingCount = static_cast<uint32_t>(bindingFlags.size());
    flagsInfo.pBindingFlags = bindingFlags.data();

    std::array<VkDescriptorSetLayoutBinding, 5> bindings{};

    // binding 0: GlobalUniforms UBO
    bindings[0] = {
        .binding         = 0,
        .descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1,
        .stageFlags      = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
    };

    // binding 1: MaterialData[] SSBO (shared across frames)
    bindings[1] = {
        .binding         = 1,
        .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT,
    };

    // binding 2: TransformData[] SSBO (per-frame)
    bindings[2] = {
        .binding         = 2,
        .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags      = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
    };

    // binding 3: DrawData[] SSBO (per-frame)
    bindings[3] = {
        .binding         = 3,
        .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags      = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
    };

    // binding 4: materialTextures[] — PARTIALLY_BOUND + UPDATE_AFTER_BIND
    bindings[4] = {
        .binding         = 4,
        .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = MAX_TEXTURES,
        .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT,
    };

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.pNext        = &flagsInfo;
    layoutInfo.flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings    = bindings.data();

    if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &bindlessLayout) != VK_SUCCESS) {
        throw std::runtime_error("TextureRegistry: failed to create bindless descriptor set layout");
    }

    // ---------------------------------------------------------------
    // Create the dedicated descriptor pool with UPDATE_AFTER_BIND_BIT.
    // Sizes account for one full set per frame.
    // ---------------------------------------------------------------
    std::array<VkDescriptorPoolSize, 3> poolSizes{};
    poolSizes[0] = { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                     frameCount };                          // binding 0 × frames
    poolSizes[1] = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     frameCount * 3 };                     // bindings 1,2,3 × frames
    poolSizes[2] = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                     MAX_TEXTURES * frameCount };           // binding 4 × frames

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.flags         = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    poolInfo.maxSets       = frameCount;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes    = poolSizes.data();

    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &bindlessPool) != VK_SUCCESS) {
        throw std::runtime_error("TextureRegistry: failed to create bindless descriptor pool");
    }

    // ---------------------------------------------------------------
    // Allocate one descriptor set per frame from the dedicated pool.
    // ---------------------------------------------------------------
    std::vector<VkDescriptorSetLayout> layouts(frameCount, bindlessLayout);
    bindlessSets.resize(frameCount);

    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool     = bindlessPool;
    allocInfo.descriptorSetCount = frameCount;
    allocInfo.pSetLayouts        = layouts.data();

    if (vkAllocateDescriptorSets(device, &allocInfo, bindlessSets.data()) != VK_SUCCESS) {
        throw std::runtime_error("TextureRegistry: failed to allocate bindless descriptor sets");
    }
}

uint32_t TextureRegistry::registerTexture(VkImageView view, VkSampler sampler) {
    const uint32_t index = static_cast<uint32_t>(textures.size());
    if (index >= MAX_TEXTURES) {
        throw std::runtime_error("TextureRegistry: texture slot limit reached");
    }
    textures.push_back({ view, sampler });
    return index;
}

void TextureRegistry::updateDescriptors(VkDevice device) {
    const uint32_t newCount = static_cast<uint32_t>(textures.size());
    if (newCount <= lastUpdatedCount) return;

    const uint32_t updateStart = lastUpdatedCount;
    const uint32_t updateCount = newCount - updateStart;

    // Build image info array for newly added textures.
    std::vector<VkDescriptorImageInfo> imageInfos(updateCount);
    for (uint32_t i = 0; i < updateCount; ++i) {
        imageInfos[i] = {
            .sampler     = textures[updateStart + i].sampler,
            .imageView   = textures[updateStart + i].view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
    }

    // Write the same range into every per-frame descriptor set.
    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(bindlessSets.size());
    for (VkDescriptorSet set : bindlessSets) {
        writes.push_back({
            .sType            = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet           = set,
            .dstBinding       = 4,
            .dstArrayElement  = updateStart,
            .descriptorCount  = updateCount,
            .descriptorType   = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo       = imageInfos.data(),
        });
    }

    vkUpdateDescriptorSets(device,
                           static_cast<uint32_t>(writes.size()),
                           writes.data(), 0, nullptr);

    lastUpdatedCount = newCount;
}

void TextureRegistry::writeFrameDescriptors(VkDevice device, uint32_t frameIndex,
                                            const FrameBuffers& buffers) {
    VkDescriptorSet set = bindlessSets[frameIndex];

    VkDescriptorBufferInfo globalInfo{
        .buffer = buffers.globalUniformBuffer,
        .offset = 0,
        .range  = VK_WHOLE_SIZE,
    };

    VkDescriptorBufferInfo materialInfo{
        .buffer = buffers.materialBuffer,
        .offset = 0,
        .range  = VK_WHOLE_SIZE,
    };

    VkDescriptorBufferInfo transformInfo{
        .buffer = buffers.transformBuffer,
        .offset = 0,
        .range  = VK_WHOLE_SIZE,
    };

    VkDescriptorBufferInfo drawInfo{
        .buffer = buffers.drawBuffer,
        .offset = 0,
        .range  = VK_WHOLE_SIZE,
    };

    std::array<VkWriteDescriptorSet, 4> writes{};

    writes[0] = {
        .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet          = set,
        .dstBinding      = 0,
        .descriptorCount = 1,
        .descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .pBufferInfo     = &globalInfo,
    };

    writes[1] = {
        .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet          = set,
        .dstBinding      = 1,
        .descriptorCount = 1,
        .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo     = &materialInfo,
    };

    writes[2] = {
        .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet          = set,
        .dstBinding      = 2,
        .descriptorCount = 1,
        .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo     = &transformInfo,
    };

    writes[3] = {
        .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet          = set,
        .dstBinding      = 3,
        .descriptorCount = 1,
        .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo     = &drawInfo,
    };

    vkUpdateDescriptorSets(device,
                           static_cast<uint32_t>(writes.size()),
                           writes.data(), 0, nullptr);
}

void TextureRegistry::destroy(VkDevice device) {
    // Descriptor sets are freed implicitly when the pool is destroyed.
    bindlessSets.clear();

    if (bindlessPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device, bindlessPool, nullptr);
        bindlessPool = VK_NULL_HANDLE;
    }

    if (bindlessLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, bindlessLayout, nullptr);
        bindlessLayout = VK_NULL_HANDLE;
    }

    textures.clear();
    lastUpdatedCount = 0;
}
