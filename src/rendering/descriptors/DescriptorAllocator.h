#ifndef VULKANENGINE_DESCRIPTORALLOCATOR_H
#define VULKANENGINE_DESCRIPTORALLOCATOR_H

#include <vulkan/vulkan.h>
#include <vector>
#include <span>

class DescriptorAllocator {
public:
    struct PoolSizeRatio {
        VkDescriptorType type;
        float ratio;
    };

    void init(VkDevice device, uint32_t maxSets, std::span<PoolSizeRatio> ratios);

    void clearPools(VkDevice device);

    void destroyPools(VkDevice device);

    VkDescriptorSet allocate(VkDevice device, VkDescriptorSetLayout layout);

private:
    VkDescriptorPool getPool(VkDevice device);

    VkDescriptorPool createPool(VkDevice device, uint32_t setCount, std::span<PoolSizeRatio> ratios);

    std::vector<PoolSizeRatio> ratios;
    std::vector<VkDescriptorPool> fullPools;
    std::vector<VkDescriptorPool> readyPools;
    uint32_t setsPerPool = 0;
};

#endif //VULKANENGINE_DESCRIPTORALLOCATOR_H
