#include "DescriptorAllocator.h"
#include <algorithm>
#include <stdexcept>

void DescriptorAllocator::init(VkDevice device, uint32_t maxSets, std::span<PoolSizeRatio> ratios) {
    this->ratios.clear();
    for (auto ratio : ratios) {
        this->ratios.push_back(ratio);
    }
    this->setsPerPool = maxSets;

    // Start with one pool ready
    VkDescriptorPool pool = createPool(device, maxSets, ratios);
    readyPools.push_back(pool);
}

void DescriptorAllocator::clearPools(VkDevice device) {
    // Reset all used pools and move them back to ready
    for (auto pool : readyPools) {
        vkResetDescriptorPool(device, pool, 0);
    }
    for (auto pool : fullPools) {
        vkResetDescriptorPool(device, pool, 0);
        readyPools.push_back(pool);
    }
    fullPools.clear();
}

void DescriptorAllocator::destroyPools(VkDevice device) {
    for (auto pool : readyPools) {
        vkDestroyDescriptorPool(device, pool, nullptr);
    }
    readyPools.clear();

    for (auto pool : fullPools) {
        vkDestroyDescriptorPool(device, pool, nullptr);
    }
    fullPools.clear();
}

VkDescriptorSet DescriptorAllocator::allocate(VkDevice device, VkDescriptorSetLayout layout) {
    VkDescriptorPool poolToUse = getPool(device);

    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.pNext = nullptr;
    allocInfo.descriptorPool = poolToUse;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &layout;

    VkDescriptorSet descriptorSet;
    VkResult result = vkAllocateDescriptorSets(device, &allocInfo, &descriptorSet);

    // Handle allocation failure by switching to a new pool
    if (result == VK_ERROR_OUT_OF_POOL_MEMORY || result == VK_ERROR_FRAGMENTED_POOL) {
        // Mark current pool as full
        fullPools.push_back(poolToUse);

        // Remove it from ready pools using std::algorithm's remove
        using std::remove;
        readyPools.erase(remove(readyPools.begin(), readyPools.end(), poolToUse), readyPools.end());

        // Get a new pool and retry
        poolToUse = getPool(device);

        allocInfo.descriptorPool = poolToUse;
        result = vkAllocateDescriptorSets(device, &allocInfo, &descriptorSet);
    }

    if (result != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate descriptor set");
    }

    return descriptorSet;
}

VkDescriptorPool DescriptorAllocator::getPool(VkDevice device) {
    // If we have ready pools, use one
    if (!readyPools.empty()) {
        return readyPools.back();
    }

    // Otherwise, create a new pool
    VkDescriptorPool newPool = createPool(device, setsPerPool, ratios);
    readyPools.push_back(newPool);
    return newPool;
}

VkDescriptorPool DescriptorAllocator::createPool(VkDevice device, uint32_t setCount, std::span<PoolSizeRatio> ratios) {
    std::vector<VkDescriptorPoolSize> poolSizes;
    poolSizes.reserve(ratios.size());

    for (auto ratio : ratios) {
        VkDescriptorPoolSize poolSize{};
        poolSize.type = ratio.type;
        poolSize.descriptorCount = static_cast<uint32_t>(ratio.ratio * static_cast<float>(setCount));
        poolSizes.push_back(poolSize);
    }

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.pNext = nullptr;
    poolInfo.flags = 0; // Do NOT use VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT
    poolInfo.maxSets = setCount;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();

    VkDescriptorPool pool;
    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &pool) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create descriptor pool");
    }

    return pool;
}
