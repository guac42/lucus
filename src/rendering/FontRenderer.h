#ifndef VULKANENGINE_FONTRENDERER_H
#define VULKANENGINE_FONTRENDERER_H

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"
#include <glm/glm.hpp>

#include <string>
#include <unordered_map>
#include <vector>
#include <array>

#include "VulkanBuffer.h"
#include "VulkanImage.h"

class FontRenderer {
public:
    struct FontVertex {
        glm::vec2 pos;
        glm::vec2 texCoord;
        glm::vec4 color;

        static std::array<VkVertexInputBindingDescription, 1>  getBindingDescriptions();
        static std::array<VkVertexInputAttributeDescription, 3> getAttributeDescriptions();
    };

    struct InitInfo {
        VkDevice                 device;
        VkPhysicalDevice         physicalDevice;
        VmaAllocator             allocator;
        VkCommandPool            commandPool;
        VkQueue                  graphicsQueue;
        VkFormat                 colorFormat;
        VkFormat                 depthFormat;
        VkSampler                textureSampler;
        VkDescriptorSetLayout    globalDescriptorSetLayout;
        std::string              fontPath;
    };

    void init(const InitInfo& info);

    [[nodiscard]] VkDescriptorSetLayout getDescriptorSetLayout() const { return descriptorSetLayout; }
    [[nodiscard]] const AllocatedImage& getAtlas()               const { return fontAtlas; }

    void addText(const std::string& text, glm::ivec2 pos, glm::vec4 color, float scale = 1.0f);
    void clearText();
    void uploadText();
    void recordDrawCommands(VkCommandBuffer cmd, VkDescriptorSet globalSet, VkDescriptorSet fontSet) const;
    void destroy();

private:
    struct Character {
        glm::ivec2 size;
        glm::ivec2 bearing;
        uint32_t   offset;
        uint32_t   advance;
    };

    void loadFont(const std::string& fontPath);

    // Device handles (borrowed, not owned)
    VkDevice         device         = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VmaAllocator     allocator      = VK_NULL_HANDLE;
    VkCommandPool    commandPool    = VK_NULL_HANDLE;
    VkQueue          graphicsQueue  = VK_NULL_HANDLE;
    VkSampler        textureSampler = VK_NULL_HANDLE;

    // Font atlas
    AllocatedImage fontAtlas;
    glm::ivec2     fontAtlasSize = {};

    // Text geometry buffers
    std::vector<FontVertex>  textVertices;
    std::vector<uint16_t>    textIndices;
    size_t                   textVertexBufferCapacity = 0;
    size_t                   textIndexBufferCapacity  = 0;
    AllocatedBuffer          textVertexBuffer;
    AllocatedBuffer          textIndexBuffer;

    // Character metrics
    std::unordered_map<char, Character> characters;

    // Font pipeline
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout      pipelineLayout      = VK_NULL_HANDLE;
    VkPipeline            pipeline            = VK_NULL_HANDLE;
};

#endif //VULKANENGINE_FONTRENDERER_H