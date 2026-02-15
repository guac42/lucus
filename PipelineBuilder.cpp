#include "PipelineBuilder.h"

#include <stdexcept>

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
    _colorBlendAttachment = {
        .blendEnable = VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
            VK_COLOR_COMPONENT_A_BIT
    };
    _descriptorSetLayouts.clear();
    _renderPass = VK_NULL_HANDLE;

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
        .attachmentCount = 1,
        .pAttachments = &_colorBlendAttachment,
        .blendConstants = {0.0f, 0.0f, 0.0f, 0.0f}, // Optional
    };

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = static_cast<uint32_t>(_descriptorSetLayouts.size()),
        .pSetLayouts = _descriptorSetLayouts.data(),
        .pushConstantRangeCount = 0, // Optional
        .pPushConstantRanges = nullptr // Optional
    };

    if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipeline.layout) != VK_SUCCESS) {
        throw std::runtime_error("failed to create pipeline layout!");
    }

    VkGraphicsPipelineCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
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
        .renderPass = _renderPass,
        .subpass = 0,
        .basePipelineHandle = VK_NULL_HANDLE, // Optional
        .basePipelineIndex = -1 // Optional
    };

    if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline.pipeline) != VK_SUCCESS) {
        vkDestroyPipelineLayout(device, pipeline.layout, nullptr);
        throw std::runtime_error("failed to create graphics pipeline!");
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
    _depthStencilInfo.depthTestEnable = VK_TRUE;
    _depthStencilInfo.depthWriteEnable = depthWrite;
    _depthStencilInfo.depthCompareOp = compareOp;
    _depthStencilInfo.depthBoundsTestEnable = VK_FALSE;
    _depthStencilInfo.stencilTestEnable = VK_FALSE;
    _depthStencilInfo.front = {};
    _depthStencilInfo.back = {};
    _depthStencilInfo.minDepthBounds = 0.0f;
    _depthStencilInfo.maxDepthBounds = 1.0f;
    return *this;
}

PipelineBuilder& PipelineBuilder::disableDepthTest() {
    _depthStencilInfo.depthTestEnable = VK_FALSE;
    _depthStencilInfo.depthWriteEnable = VK_FALSE;
    _depthStencilInfo.depthCompareOp = VK_COMPARE_OP_NEVER;
    _depthStencilInfo.depthBoundsTestEnable = VK_FALSE;
    _depthStencilInfo.stencilTestEnable = VK_FALSE;
    _depthStencilInfo.front = {};
    _depthStencilInfo.back = {};
    _depthStencilInfo.minDepthBounds = 0.0f;
    _depthStencilInfo.maxDepthBounds = 1.0f;
    return *this;
}

PipelineBuilder& PipelineBuilder::enableAlphaBlend() {
    _colorBlendAttachment.blendEnable = VK_TRUE;
    _colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    _colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    _colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
    _colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    _colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    _colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
    _colorBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    return *this;
}

PipelineBuilder& PipelineBuilder::disableBlending() {
    _colorBlendAttachment.blendEnable = VK_FALSE;
    _colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    _colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    _colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
    _colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    _colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    _colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
    _colorBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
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

PipelineBuilder& PipelineBuilder::setRenderPass(VkRenderPass renderPass) {
    _renderPass = renderPass;
    return *this;
}
