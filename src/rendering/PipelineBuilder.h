#ifndef LUCUS_PIPELINEBUILDER_H
#define LUCUS_PIPELINEBUILDER_H

#include <vector>

#include <vulkan/vulkan_core.h>

struct VulkanPipeline {
    VkPipeline pipeline;
    VkPipelineLayout layout;

    VulkanPipeline() : pipeline(VK_NULL_HANDLE), layout(VK_NULL_HANDLE) {}
};

class PipelineBuilder {
public:
    std::vector<VkPipelineShaderStageCreateInfo> _shaderStages;
    std::vector<VkVertexInputBindingDescription> _vertexBindingDescriptions;
    std::vector<VkVertexInputAttributeDescription> _vertexAttributeDescriptions;
    VkPipelineInputAssemblyStateCreateInfo _inputAssemblyInfo;
    // TODO: Make dynamic states editable
    VkPipelineRasterizationStateCreateInfo _rasterizationInfo;
    // TODO: Enable multisampling
    VkPipelineDepthStencilStateCreateInfo _depthStencilInfo;
    std::vector<VkDescriptorSetLayout> _descriptorSetLayouts;
    std::vector<VkPushConstantRange>   _pushConstantRanges;
    std::vector<VkPipelineColorBlendAttachmentState> _colorBlendAttachments;
    std::vector<VkFormat> _colorAttachments;
    VkFormat _depthAttachment;

    /**
     * A Vulkan graphics pipeline builder.
     * Defaults:
     *   - Shader stages: None
     *   - Vertex bindings: None
     *   - Vertex attributes: None
     *   - Topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
     *   - Polygon mode: VK_POLYGON_MODE_FILL
     *   - Cull mode: Cull back, front face CCW
     *   - Depth test: Disabled
     *   - Blending: None
     *   - Descriptor set layouts: None
     *   - Color/depth formats: VK_FORMAT_UNDEFINED
     */
    PipelineBuilder();

    /**
     * Returns the builder to its default state.
     * Defaults:
     *   - Shader stages: None
     *   - Vertex bindings: None
     *   - Vertex attributes: None
     *   - Topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
     *   - Polygon mode: VK_POLYGON_MODE_FILL
     *   - Cull mode: Cull back, front face CCW
     *   - Depth test: Disabled
     *   - Blending: None
     *   - Descriptor set layouts: None
     *   - Render pass: None
     * @return A reference to the PipelineBuilder
     */
    [[maybe_unused]] PipelineBuilder& clear();

    VulkanPipeline buildPipeline(VkDevice device);
    VulkanPipeline buildComputePipeline(VkDevice device);

    [[maybe_unused]] PipelineBuilder& addShaderStage(const VkPipelineShaderStageCreateInfo& stageCreateInfo);
    [[maybe_unused]] PipelineBuilder& clearShaderStages();
    [[maybe_unused]] PipelineBuilder& addVertexBindingDescription(const VkVertexInputBindingDescription& bindingDescription);
    [[maybe_unused]] PipelineBuilder& addVertexAttributeDescription(const VkVertexInputAttributeDescription& attributeDescription);
    [[maybe_unused]] PipelineBuilder& setInputTopology(VkPrimitiveTopology topology);
    [[maybe_unused]] PipelineBuilder& setPolygonMode(VkPolygonMode mode);
    [[maybe_unused]] PipelineBuilder& setCullMode(VkCullModeFlags mode, VkFrontFace front = VK_FRONT_FACE_COUNTER_CLOCKWISE);
    [[maybe_unused]] PipelineBuilder& enableDepthTest(VkBool32 depthWrite, VkCompareOp compareOp = VK_COMPARE_OP_LESS);
    [[maybe_unused]] PipelineBuilder& disableDepthTest();
    [[maybe_unused]] PipelineBuilder& addDescriptorSetLayout(VkDescriptorSetLayout layout);
    [[maybe_unused]] PipelineBuilder& clearDescriptorSetLayouts();
    [[maybe_unused]] PipelineBuilder& addPushConstantRange(const VkPushConstantRange& range);
    [[maybe_unused]] PipelineBuilder& clearPushConstantRanges();
    [[maybe_unused]] PipelineBuilder& addColorAttachment(VkFormat format, VkBool32 blend = VK_FALSE);
    [[maybe_unused]] PipelineBuilder& clearColorAttachments();
    [[maybe_unused]] PipelineBuilder& setDepthAttachment(VkFormat format);
};


#endif //LUCUS_PIPELINEBUILDER_H