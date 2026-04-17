#include "PipelineBuilder.h"

#include <stdexcept>

static void resetDepthStencilState(VkPipelineDepthStencilStateCreateInfo& info,
                                    VkBool32 testEnable, VkBool32 writeEnable,
                                    VkCompareOp compareOp) {
    info.depthTestEnable       = testEnable;
    info.depthWriteEnable      = writeEnable;
    info.depthCompareOp        = compareOp;
    info.depthBoundsTestEnable = VK_FALSE;
    info.stencilTestEnable     = VK_FALSE;
    info.front                 = {};
    info.back                  = {};
    info.minDepthBounds        = 0.0f;
    info.maxDepthBounds        = 1.0f;
}

static void setColorBlendAttachment(VkPipelineColorBlendAttachmentState& att,
                                     VkBool32 enable,
                                     VkBlendFactor srcColor, VkBlendFactor dstColor) {
    att.blendEnable         = enable;
    att.srcColorBlendFactor = srcColor;
    att.dstColorBlendFactor = dstColor;
    att.colorBlendOp        = VK_BLEND_OP_ADD;
    att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    att.alphaBlendOp        = VK_BLEND_OP_ADD;
    att.colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
}

PipelineBuilder::PipelineBuilder() {
    clear();
}

PipelineBuilder& PipelineBuilder::clear() {
    _shaderStages.clear();
    _vertexBindingDescriptions.clear();
    _vertexAttributeDescriptions.clear();
    _inputAssemblyInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        .primitiveRestartEnable = VK_FALSE
    };
    _rasterizationInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .depthClampEnable = VK_FALSE,
        .rasterizerDiscardEnable = VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = VK_FALSE,
        .depthBiasConstantFactor = 0.0f,
        .depthBiasClamp = 0.0f,
        .depthBiasSlopeFactor = 0.0f,
        .lineWidth = 1.0f
    };
    _depthStencilInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_FALSE,
        .depthWriteEnable = VK_FALSE,
        .depthCompareOp = VK_COMPARE_OP_NEVER,
        .depthBoundsTestEnable = VK_FALSE,
        .stencilTestEnable = VK_FALSE,
        .front = {},
        .back = {},
        .minDepthBounds = 0.0f,
        .maxDepthBounds = 1.0f
    };
    _descriptorSetLayouts.clear();
    _pushConstantRanges.clear();
    clearColorAttachments();
    _depthAttachment = VK_FORMAT_UNDEFINED;

    return *this;
}

VulkanPipeline PipelineBuilder::buildPipeline(VkDevice device) {
    VulkanPipeline pipeline{};

    VkPipelineVertexInputStateCreateInfo vertexInputInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = static_cast<uint32_t>(_vertexBindingDescriptions.size()),
        .pVertexBindingDescriptions = _vertexBindingDescriptions.data(),
        .vertexAttributeDescriptionCount = static_cast<uint32_t>(_vertexAttributeDescriptions.size()),
        .pVertexAttributeDescriptions = _vertexAttributeDescriptions.data()
    };

    // TODO: Add support for dynamic states
    // Pipeline dynamic states.
    // I.e. states that can be changed in an immutable pipeline.
    std::vector dynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamicState{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
        .pDynamicStates = dynamicStates.data()
    };

    VkPipelineViewportStateCreateInfo viewportState{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1
    };

    VkPipelineMultisampleStateCreateInfo multisampling{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        .sampleShadingEnable = VK_FALSE,
        .minSampleShading = 1.0f, // Optional
        .pSampleMask = nullptr, // Optional
        .alphaToCoverageEnable = VK_FALSE, // Optional
        .alphaToOneEnable = VK_FALSE // Optional
    };

    VkPipelineColorBlendStateCreateInfo colorBlending{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .logicOpEnable = VK_FALSE,
        .logicOp = VK_LOGIC_OP_COPY, // Optional
        .attachmentCount = static_cast<uint32_t>(_colorBlendAttachments.size()),
        .pAttachments = _colorBlendAttachments.empty() ? nullptr : _colorBlendAttachments.data(),
        .blendConstants = {0.0f, 0.0f, 0.0f, 0.0f}, // Optional
    };

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = static_cast<uint32_t>(_descriptorSetLayouts.size()),
        .pSetLayouts = _descriptorSetLayouts.data(),
        .pushConstantRangeCount = static_cast<uint32_t>(_pushConstantRanges.size()),
        .pPushConstantRanges = _pushConstantRanges.empty() ? nullptr : _pushConstantRanges.data()
    };

    if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipeline.layout) != VK_SUCCESS) {
        throw std::runtime_error("failed to create pipeline layout!");
    }

    VkPipelineRenderingCreateInfoKHR renderingCreateInfo{
        .sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR,
        .colorAttachmentCount    = static_cast<uint32_t>(_colorAttachments.size()),
        .pColorAttachmentFormats = _colorAttachments.empty() ? nullptr : _colorAttachments.data(),
        .depthAttachmentFormat   = _depthAttachment,
    };

    VkGraphicsPipelineCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &renderingCreateInfo,
        .stageCount = static_cast<uint32_t>(_shaderStages.size()),
        .pStages = _shaderStages.data(),
        .pVertexInputState = &vertexInputInfo,
        .pInputAssemblyState = &_inputAssemblyInfo,
        .pViewportState = &viewportState,
        .pRasterizationState = &_rasterizationInfo,
        .pMultisampleState = &multisampling,
        .pDepthStencilState = &_depthStencilInfo,
        .pColorBlendState = &colorBlending,
        .pDynamicState = &dynamicState,
        .layout = pipeline.layout,
        .renderPass = VK_NULL_HANDLE,
        .subpass = 0,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = -1
    };

    if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline.pipeline) != VK_SUCCESS) {
        vkDestroyPipelineLayout(device, pipeline.layout, nullptr);
        throw std::runtime_error("failed to create graphics pipeline!");
    }

    return pipeline;
}

VulkanPipeline PipelineBuilder::buildComputePipeline(VkDevice device) {
    VulkanPipeline pipeline{};

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = static_cast<uint32_t>(_descriptorSetLayouts.size()),
        .pSetLayouts = _descriptorSetLayouts.data(),
        .pushConstantRangeCount = static_cast<uint32_t>(_pushConstantRanges.size()),
        .pPushConstantRanges = _pushConstantRanges.empty() ? nullptr : _pushConstantRanges.data()
    };
    if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipeline.layout) != VK_SUCCESS) {
        throw std::runtime_error("failed to create pipeline layout!");
    }

    VkComputePipelineCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = _shaderStages[0],
        .layout = pipeline.layout,
    };
    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline.pipeline) != VK_SUCCESS) {
        vkDestroyPipelineLayout(device, pipeline.layout, nullptr);
        throw std::runtime_error("failed to create compute pipeline!");
    }

    return pipeline;
}

PipelineBuilder& PipelineBuilder::addShaderStage(const VkPipelineShaderStageCreateInfo& stageCreateInfo) {
    _shaderStages.push_back(stageCreateInfo);
    return *this;
}

PipelineBuilder& PipelineBuilder::clearShaderStages() {
    _shaderStages.clear();
    return *this;
}

PipelineBuilder& PipelineBuilder::
addVertexBindingDescription(const VkVertexInputBindingDescription& bindingDescription) {
    _vertexBindingDescriptions.push_back(bindingDescription);
    return *this;
}

PipelineBuilder& PipelineBuilder::addVertexAttributeDescription(
    const VkVertexInputAttributeDescription& attributeDescription) {
    _vertexAttributeDescriptions.push_back(attributeDescription);
    return *this;
}

PipelineBuilder& PipelineBuilder::setInputTopology(const VkPrimitiveTopology topology) {
    _inputAssemblyInfo.topology = topology;
    _inputAssemblyInfo.primitiveRestartEnable = VK_FALSE;
    return *this;
}

PipelineBuilder& PipelineBuilder::setPolygonMode(const VkPolygonMode mode) {
    _rasterizationInfo.polygonMode = mode;
    _rasterizationInfo.lineWidth = 1.f;
    return *this;
}

PipelineBuilder& PipelineBuilder::setCullMode(const VkCullModeFlags mode, const VkFrontFace front) {
    _rasterizationInfo.cullMode = mode;
    _rasterizationInfo.frontFace = front;
    return *this;
}

PipelineBuilder& PipelineBuilder::enableDepthTest(const VkBool32 depthWrite, const VkCompareOp compareOp) {
    resetDepthStencilState(_depthStencilInfo, VK_TRUE, depthWrite, compareOp);
    return *this;
}

PipelineBuilder& PipelineBuilder::disableDepthTest() {
    resetDepthStencilState(_depthStencilInfo, VK_FALSE, VK_FALSE, VK_COMPARE_OP_NEVER);
    return *this;
}

PipelineBuilder& PipelineBuilder::addDescriptorSetLayout(VkDescriptorSetLayout layout) {
    _descriptorSetLayouts.push_back(layout);
    return *this;
}

PipelineBuilder& PipelineBuilder::clearDescriptorSetLayouts() {
    _descriptorSetLayouts.clear();
    return *this;
}

PipelineBuilder& PipelineBuilder::addPushConstantRange(const VkPushConstantRange& range) {
    _pushConstantRanges.push_back(range);
    return *this;
}

PipelineBuilder& PipelineBuilder::clearPushConstantRanges() {
    _pushConstantRanges.clear();
    return *this;
}

PipelineBuilder& PipelineBuilder::addColorAttachment(const VkFormat format, VkBool32 blend) {
    VkPipelineColorBlendAttachmentState colorBlendAttachment{};

    if (blend) {
        setColorBlendAttachment(colorBlendAttachment, VK_TRUE,
        VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
    } else {
        setColorBlendAttachment(colorBlendAttachment, VK_FALSE,
        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO);
    }

    _colorBlendAttachments.push_back(colorBlendAttachment);
    _colorAttachments.push_back(format);
    return *this;
}

PipelineBuilder& PipelineBuilder::clearColorAttachments() {
    _colorBlendAttachments.clear();
    _colorAttachments.clear();
    return *this;
}

PipelineBuilder& PipelineBuilder::setDepthAttachment(const VkFormat format) {
    _depthAttachment = format;
    return *this;
}
