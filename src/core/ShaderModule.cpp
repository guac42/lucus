#include "ShaderModule.h"

#include "../utils/Logger.h"
#include "../utils/VulkanUtils.h"

ShaderModule ShaderModule::fromBinary(const std::vector<uint32_t>& bytes, VkDevice device) {
    if (bytes.size() < 6) {
        throw std::runtime_error("byte array too short to be shader module source!");
    }
    if (bytes[0] != SPIRV_MAGIC_NUMBER) {
        throw std::runtime_error("unsupported shader module source! SPIR-V only!");
    }

    ShaderModule shaderModule;
    shaderModule.parseSource(bytes);

    VkShaderModuleCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = bytes.size() * sizeof(uint32_t),
        .pCode = bytes.data()
    };

    if (vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule._module) != VK_SUCCESS) {
        throw std::runtime_error("failed to create shader module!");
    }

    return shaderModule;
}

ShaderModule ShaderModule::fromFile(const std::string& filePath, VkDevice device) {
    if (const auto fileBytes = VulkanUtils::readFile<uint32_t>(filePath)) {
        return fromBinary(*fileBytes, device);
    }
    throw std::runtime_error("failed to read shader module file.");
}

void ShaderModule::destroy(VkDevice device) const {
    vkDestroyShaderModule(device, _module, nullptr);
}

VkShaderModule ShaderModule::getShaderModule() const {
    return _module;
}

VkShaderStageFlagBits ShaderModule::getStage() const {
    return _stage;
}

VkPipelineShaderStageCreateInfo ShaderModule::getStageCreateInfo() const {
    const VkPipelineShaderStageCreateInfo stageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = _stage,
        .module = _module,
        .pName = _entry.c_str()
    };
    return stageCreateInfo;
}

ShaderModule::ShaderModule()
    : _module(VK_NULL_HANDLE),
      _stage(VK_SHADER_STAGE_FLAG_BITS_MAX_ENUM) {}

void ShaderModule::parseSource(const std::vector<uint32_t>& bytes) {
    uint32_t wordIndex = 5;

    // TODO: SPIR-V can have multiple entrypoints for differing shader stages
    // std::unordered_map<VkShaderStageFlagBits, std::string> stageEntryMap;

    while (wordIndex < bytes.size()) {
        uint32_t instructionWord = bytes[wordIndex];
        uint32_t wordCount = instructionWord >> 16;
        uint32_t opcode = instructionWord & 0xFFFF;

        // Ensure that bytes contains the entire instruction
        if (wordIndex + wordCount - 1 >= bytes.size()) {
            throw std::runtime_error("invalid shader module source!");
        }

        if (opcode == ENTRY_POINT_OPCODE) {
            if (_stage != VK_SHADER_STAGE_FLAG_BITS_MAX_ENUM) {
                LUCUS_WARN("Shader modules with multiple entry points are not yet supported");
                return;
            }

            _stage = parseStage(bytes[wordIndex + 1]);
            _entry = std::string((char*)&bytes[wordIndex + 3]);
        }

        wordIndex += wordCount;
    }

    if (_stage == VK_SHADER_STAGE_FLAG_BITS_MAX_ENUM) {
        throw std::runtime_error("shader module source has no entry point!");
    }
}

VkShaderStageFlagBits ShaderModule::parseStage(const uint32_t executionModel) {
    switch (executionModel) {
    case 0:
        return VK_SHADER_STAGE_VERTEX_BIT;
    case 1:
        return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    case 2:
        return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    case 3:
        return VK_SHADER_STAGE_GEOMETRY_BIT;
    case 4:
        return VK_SHADER_STAGE_FRAGMENT_BIT;
    case 5:
        return VK_SHADER_STAGE_COMPUTE_BIT;
    case 6:
        throw std::runtime_error("kernel execution models are not supported for shader modules!");
    case 5267:
        return VK_SHADER_STAGE_TASK_BIT_NV;
    case 5268:
        return VK_SHADER_STAGE_MESH_BIT_NV;
    case 5313:
        return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    case 5314:
        return VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
    case 5315:
        return VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
    case 5316:
        return VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
    case 5317:
        return VK_SHADER_STAGE_MISS_BIT_KHR;
    case 5318:
        return VK_SHADER_STAGE_CALLABLE_BIT_KHR;
    case 5364:
        return VK_SHADER_STAGE_TASK_BIT_EXT;
    case 5365:
        return VK_SHADER_STAGE_MESH_BIT_EXT;
    default:
        throw std::runtime_error("invalid execution model found in shader module source!");
    }
}
