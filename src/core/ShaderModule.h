#ifndef VULKANENGINE_SHADERMODULE_H
#define VULKANENGINE_SHADERMODULE_H
#include <string>
#include <vector>

#include <vulkan/vulkan_core.h>

class ShaderModule {
public:
    static ShaderModule fromBinary(const std::vector<uint32_t>& bytes, VkDevice device);

    static ShaderModule fromFile(const std::string& filePath, VkDevice device);

    void destroy(VkDevice device) const;

    [[nodiscard]] VkShaderModule getShaderModule() const;
    [[nodiscard]] VkShaderStageFlagBits getStage() const;
    [[nodiscard]] VkPipelineShaderStageCreateInfo getStageCreateInfo() const;

private:
    static constexpr uint32_t SPIRV_MAGIC_NUMBER = 0x07230203;
    static constexpr uint32_t ENTRY_POINT_OPCODE = 15;

    VkShaderModule _module;
    // TODO: We should store a map of stages and entrypoints
    // Rather than just assuming one stage
    VkShaderStageFlagBits _stage;
    std::string _entry;

    ShaderModule();

    void parseSource(const std::vector<uint32_t>& bytes);

    static VkShaderStageFlagBits parseStage(uint32_t executionModel);
};


#endif //VULKANENGINE_SHADERMODULE_H