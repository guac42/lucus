#include "VulkanUtils.h"

#include "Logger.h"

static constexpr const char* deviceTypeToString(const VkPhysicalDeviceType deviceType) {
    if (deviceType < VK_PHYSICAL_DEVICE_TYPE_MAX_ENUM) {
        constexpr const char* deviceTypes[] = {
            "Other",
            "Integrated GPU",
            "Discrete GPU",
            "Virtual GPU",
            "CPU"
        };
        return deviceTypes[deviceType];
    }
    return "Unknown";
}

namespace VulkanUtils {
    void printAvailableExtensions(const std::vector<VkExtensionProperties>& extensions) {
        LUCUS_DEBUG("/-------------------------------------------\\");
        LUCUS_DEBUG("| Vulkan Available Extensions ({: >2})          |", extensions.size());
        LUCUS_DEBUG("|-------------------------------------------|");
        for (const auto& extension : extensions) {
            LUCUS_DEBUG("|   {:<39} |", extension.extensionName);
        }
        LUCUS_DEBUG("\\-------------------------------------------/");
    }

    void printEnabledExtensions(const std::vector<const char*>& extensionNames) {
        LUCUS_DEBUG("/-------------------------------------------\\");
        LUCUS_DEBUG("| Enabled Extensions ({: >2})                   |", extensionNames.size());
        LUCUS_DEBUG("|-------------------------------------------|");
        for (const auto extension : extensionNames) {
            LUCUS_DEBUG("|   {:<39} |", extension);
        }
        LUCUS_DEBUG("\\-------------------------------------------/");
    }

    void printDevicesAndInfos(const std::vector<VkPhysicalDevice>& devices) {
        LUCUS_DEBUG("/-------------------------------------------\\");
        LUCUS_DEBUG("| Physical Devices ({: >2})                     |", devices.size());
        LUCUS_DEBUG("|-------------------------------------------|");
        for (const auto& device : devices) {
            VkPhysicalDeviceProperties deviceProperties;
            vkGetPhysicalDeviceProperties(device, &deviceProperties);

            LUCUS_DEBUG("| {:<41} |", deviceProperties.deviceName);
            LUCUS_DEBUG("|    Type: {:>32} |", deviceTypeToString(deviceProperties.deviceType));
            LUCUS_DEBUG("|    ID: {:>34} |", deviceProperties.deviceID);
            LUCUS_DEBUG("|    API Version: {:>23}.{:1} |", VK_API_VERSION_MAJOR(deviceProperties.apiVersion),
                           VK_API_VERSION_MINOR(deviceProperties.apiVersion));
            LUCUS_DEBUG("|    Driver Version: {:>22} |", deviceProperties.apiVersion);
        }
        LUCUS_DEBUG("\\-------------------------------------------/");
    }

    void printSelectedDevice(const VkPhysicalDeviceProperties& deviceProperties) {
        LUCUS_INFO("/-------------------------------------------\\");
        LUCUS_INFO("| Selected Device ({:4})                    |", deviceProperties.deviceID);
        LUCUS_INFO("|-------------------------------------------|");
        LUCUS_INFO("| {:<41} |", deviceProperties.deviceName);
        LUCUS_INFO("|    Type: {:>32} |", deviceTypeToString(deviceProperties.deviceType));
        LUCUS_INFO("|    ID: {:>34} |", deviceProperties.deviceID);
        LUCUS_INFO("|    API Version: {:>23}.{:1} |", VK_API_VERSION_MAJOR(deviceProperties.apiVersion),
                      VK_API_VERSION_MINOR(deviceProperties.apiVersion));
        LUCUS_INFO("|    Driver Version: {:>22} |", deviceProperties.apiVersion);
        LUCUS_INFO("\\-------------------------------------------/");
    }

    void printDeviceLimits(const VkPhysicalDeviceProperties& deviceProperties) {
#define PRINT_LIMIT(name, value) LUCUS_DEBUG("| {0}{1:>{2}} |", name, deviceProperties.limits.value, 51-sizeof(name));

        LUCUS_DEBUG("/----------------------------------------------------\\");
        LUCUS_DEBUG("| Device Limits ({:4})                               |", deviceProperties.deviceID);
        LUCUS_DEBUG("| {:<50} |", deviceProperties.deviceName);
        LUCUS_DEBUG("|----------------------------------------------------|");
        PRINT_LIMIT("maxImageDimension1D", maxImageDimension1D)
        PRINT_LIMIT("maxImageDimension2D", maxImageDimension2D)
        PRINT_LIMIT("maxImageDimension3D", maxImageDimension3D)
        PRINT_LIMIT("maxImageDimensionCube", maxImageDimensionCube)
        PRINT_LIMIT("maxImageArrayLayers", maxImageArrayLayers)
        PRINT_LIMIT("maxTexelBufferElements", maxTexelBufferElements)
        PRINT_LIMIT("maxUniformBufferRange", maxUniformBufferRange)
        PRINT_LIMIT("maxStorageBufferRange", maxStorageBufferRange)
        PRINT_LIMIT("maxPushConstantsSize", maxPushConstantsSize)
        PRINT_LIMIT("maxMemoryAllocationCount", maxMemoryAllocationCount)
        PRINT_LIMIT("maxSamplerAllocationCount", maxSamplerAllocationCount)
        PRINT_LIMIT("bufferImageGranularity", bufferImageGranularity)
        PRINT_LIMIT("sparseAddressSpaceSize", sparseAddressSpaceSize)
        PRINT_LIMIT("maxBoundDescriptorSets", maxBoundDescriptorSets)
        PRINT_LIMIT("maxPerStageDescriptorSamplers", maxPerStageDescriptorSamplers)
        PRINT_LIMIT("maxPerStageDescriptorUniformBuffers", maxPerStageDescriptorUniformBuffers)
        PRINT_LIMIT("maxPerStageDescriptorStorageBuffers", maxPerStageDescriptorStorageBuffers)
        PRINT_LIMIT("maxPerStageDescriptorSampledImages", maxPerStageDescriptorSampledImages)
        PRINT_LIMIT("maxPerStageDescriptorStorageImages", maxPerStageDescriptorStorageImages)
        PRINT_LIMIT("maxPerStageDescriptorInputAttachments", maxPerStageDescriptorInputAttachments)
        PRINT_LIMIT("maxPerStageResources", maxPerStageResources)
        PRINT_LIMIT("maxDescriptorSetSamplers", maxDescriptorSetSamplers)
        PRINT_LIMIT("maxDescriptorSetUniformBuffers", maxDescriptorSetUniformBuffers)
        PRINT_LIMIT("maxDescriptorSetUniformBuffersDynamic", maxDescriptorSetUniformBuffersDynamic)
        PRINT_LIMIT("maxDescriptorSetStorageBuffers", maxDescriptorSetStorageBuffers)
        PRINT_LIMIT("maxDescriptorSetStorageBuffersDynamic", maxDescriptorSetStorageBuffersDynamic)
        PRINT_LIMIT("maxDescriptorSetSampledImages", maxDescriptorSetSampledImages)
        PRINT_LIMIT("maxDescriptorSetStorageImages", maxDescriptorSetStorageImages)
        PRINT_LIMIT("maxDescriptorSetInputAttachments", maxDescriptorSetInputAttachments)
        PRINT_LIMIT("maxVertexInputAttributes", maxVertexInputAttributes)
        PRINT_LIMIT("maxVertexInputBindings", maxVertexInputBindings)
        PRINT_LIMIT("maxVertexInputAttributeOffset", maxVertexInputAttributeOffset)
        PRINT_LIMIT("maxVertexInputBindingStride", maxVertexInputBindingStride)
        PRINT_LIMIT("maxVertexOutputComponents", maxVertexOutputComponents)
        PRINT_LIMIT("maxTessellationGenerationLevel", maxTessellationGenerationLevel)
        PRINT_LIMIT("maxTessellationPatchSize", maxTessellationPatchSize)
        PRINT_LIMIT("maxTessellationControlPerVertexInputComponents", maxTessellationControlPerVertexInputComponents)
        PRINT_LIMIT("maxTessellationControlPerVertexOutputComponents", maxTessellationControlPerVertexOutputComponents)
        PRINT_LIMIT("maxTessellationControlPerPatchOutputComponents", maxTessellationControlPerPatchOutputComponents)
        PRINT_LIMIT("maxTessellationControlTotalOutputComponents", maxTessellationControlTotalOutputComponents)
        PRINT_LIMIT("maxTessellationEvaluationInputComponents", maxTessellationEvaluationInputComponents)
        PRINT_LIMIT("maxTessellationEvaluationOutputComponents", maxTessellationEvaluationOutputComponents)
        PRINT_LIMIT("maxGeometryShaderInvocations", maxGeometryShaderInvocations)
        PRINT_LIMIT("maxGeometryInputComponents", maxGeometryInputComponents)
        PRINT_LIMIT("maxGeometryOutputComponents", maxGeometryOutputComponents)
        PRINT_LIMIT("maxGeometryOutputVertices", maxGeometryOutputVertices)
        PRINT_LIMIT("maxGeometryTotalOutputComponents", maxGeometryTotalOutputComponents)
        PRINT_LIMIT("maxFragmentInputComponents", maxFragmentInputComponents)
        PRINT_LIMIT("maxFragmentOutputAttachments", maxFragmentOutputAttachments)
        PRINT_LIMIT("maxFragmentDualSrcAttachments", maxFragmentDualSrcAttachments)
        PRINT_LIMIT("maxFragmentCombinedOutputResources", maxFragmentCombinedOutputResources)
        PRINT_LIMIT("maxComputeSharedMemorySize", maxComputeSharedMemorySize)
        LUCUS_DEBUG(
            "| {0}{1:>{2}} |",
            "maxComputeWorkGroupCount",
            fmt::format(
                "{} {} {}",
                deviceProperties.limits.maxComputeWorkGroupCount[0],
                deviceProperties.limits.maxComputeWorkGroupCount[1],
                deviceProperties.limits.maxComputeWorkGroupCount[2]
            ),
            51 - sizeof("maxComputeWorkGroupCount")
        );
        PRINT_LIMIT("maxComputeWorkGroupInvocations", maxComputeWorkGroupInvocations)
        LUCUS_DEBUG(
            "| {0}{1:>{2}} |",
            "maxComputeWorkGroupSize",
            fmt::format(
                "{} {} {}",
                deviceProperties.limits.maxComputeWorkGroupSize[0],
                deviceProperties.limits.maxComputeWorkGroupSize[1],
                deviceProperties.limits.maxComputeWorkGroupSize[2]
            ),
            51 - sizeof("maxComputeWorkGroupSize")
        );
        PRINT_LIMIT("subPixelPrecisionBits", subPixelPrecisionBits)
        PRINT_LIMIT("subTexelPrecisionBits", subTexelPrecisionBits)
        PRINT_LIMIT("mipmapPrecisionBits", mipmapPrecisionBits)
        PRINT_LIMIT("maxDrawIndexedIndexValue", maxDrawIndexedIndexValue)
        PRINT_LIMIT("maxDrawIndirectCount", maxDrawIndirectCount)
        PRINT_LIMIT("maxSamplerLodBias", maxSamplerLodBias)
        PRINT_LIMIT("maxSamplerAnisotropy", maxSamplerAnisotropy)
        PRINT_LIMIT("maxViewports", maxViewports)
        LUCUS_DEBUG(
            "| {0}{1:>{2}} |",
            "maxViewportDimensions",
            fmt::format(
                "{} {}",
                deviceProperties.limits.maxViewportDimensions[0],
                deviceProperties.limits.maxViewportDimensions[1]
            ),
            51 - sizeof("maxViewportDimensions")
        );
        LUCUS_DEBUG(
            "| {0}{1:>{2}} |",
            "viewportBoundsRange",
            fmt::format(
                "[{},{}]",
                deviceProperties.limits.viewportBoundsRange[0],
                deviceProperties.limits.viewportBoundsRange[1]
            ),
            51 - sizeof("viewportBoundsRange")
        );
        PRINT_LIMIT("viewportSubPixelBits", viewportSubPixelBits)
        PRINT_LIMIT("minMemoryMapAlignment", minMemoryMapAlignment)
        PRINT_LIMIT("minTexelBufferOffsetAlignment", minTexelBufferOffsetAlignment)
        PRINT_LIMIT("minUniformBufferOffsetAlignment", minUniformBufferOffsetAlignment)
        PRINT_LIMIT("minStorageBufferOffsetAlignment", minStorageBufferOffsetAlignment)
        PRINT_LIMIT("minTexelOffset", minTexelOffset)
        PRINT_LIMIT("maxTexelOffset", maxTexelOffset)
        PRINT_LIMIT("minTexelGatherOffset", minTexelGatherOffset)
        PRINT_LIMIT("maxTexelGatherOffset", maxTexelGatherOffset)
        PRINT_LIMIT("minInterpolationOffset", minInterpolationOffset)
        PRINT_LIMIT("maxInterpolationOffset", maxInterpolationOffset)
        PRINT_LIMIT("subPixelInterpolationOffsetBits", subPixelInterpolationOffsetBits)
        PRINT_LIMIT("maxFramebufferWidth", maxFramebufferWidth)
        PRINT_LIMIT("maxFramebufferHeight", maxFramebufferHeight)
        PRINT_LIMIT("maxFramebufferLayers", maxFramebufferLayers)
        PRINT_LIMIT("framebufferColorSampleCounts", framebufferColorSampleCounts)
        PRINT_LIMIT("framebufferDepthSampleCounts", framebufferDepthSampleCounts)
        PRINT_LIMIT("framebufferStencilSampleCounts", framebufferStencilSampleCounts)
        PRINT_LIMIT("framebufferNoAttachmentsSampleCounts", framebufferNoAttachmentsSampleCounts)
        PRINT_LIMIT("maxColorAttachments", maxColorAttachments)
        PRINT_LIMIT("sampledImageColorSampleCounts", sampledImageColorSampleCounts)
        PRINT_LIMIT("sampledImageIntegerSampleCounts", sampledImageIntegerSampleCounts)
        PRINT_LIMIT("sampledImageDepthSampleCounts", sampledImageDepthSampleCounts)
        PRINT_LIMIT("sampledImageStencilSampleCounts", sampledImageStencilSampleCounts)
        PRINT_LIMIT("storageImageSampleCounts", storageImageSampleCounts)
        PRINT_LIMIT("maxSampleMaskWords", maxSampleMaskWords)
        PRINT_LIMIT("timestampComputeAndGraphics", timestampComputeAndGraphics)
        PRINT_LIMIT("timestampPeriod", timestampPeriod)
        PRINT_LIMIT("maxClipDistances", maxClipDistances)
        PRINT_LIMIT("maxCullDistances", maxCullDistances)
        PRINT_LIMIT("maxCombinedClipAndCullDistances", maxCombinedClipAndCullDistances)
        PRINT_LIMIT("discreteQueuePriorities", discreteQueuePriorities)
        LUCUS_DEBUG(
            "| {0}{1:>{2}} |",
            "pointSizeRange",
            fmt::format(
                "[{},{}]",
                deviceProperties.limits.pointSizeRange[0],
                deviceProperties.limits.pointSizeRange[1]
            ),
            51 - sizeof("pointSizeRange")
        );
        LUCUS_DEBUG(
            "| {0}{1:>{2}} |",
            "lineWidthRange",
            fmt::format(
                "[{},{}]",
                deviceProperties.limits.lineWidthRange[0],
                deviceProperties.limits.lineWidthRange[1]
            ),
            51 - sizeof("lineWidthRange")
        );
        PRINT_LIMIT("pointSizeGranularity", pointSizeGranularity)
        PRINT_LIMIT("lineWidthGranularity", lineWidthGranularity)
        PRINT_LIMIT("strictLines", strictLines)
        PRINT_LIMIT("standardSampleLocations", standardSampleLocations)
        PRINT_LIMIT("optimalBufferCopyOffsetAlignment", optimalBufferCopyOffsetAlignment)
        PRINT_LIMIT("optimalBufferCopyRowPitchAlignment", optimalBufferCopyRowPitchAlignment)
        PRINT_LIMIT("nonCoherentAtomSize", nonCoherentAtomSize)
        LUCUS_DEBUG("\\----------------------------------------------------/");

#undef PRINT_LIMIT
    }

    void printMeshShaderLimits(const VkPhysicalDeviceMeshShaderPropertiesEXT& meshShaderProperties) {
#define PRINT_PROPERTY_CASTED(property, type) LUCUS_DEBUG("| {0}{1:>{2}} |", #property, (type)meshShaderProperties.property, 51-sizeof(#property));
#define PRINT_PROPERTY(property) PRINT_PROPERTY_CASTED(property, typeof(meshShaderProperties.property))
#define PRINT_PROPERTY3(property) \
LUCUS_DEBUG( \
    "| {0}{1:>{2}} |", \
    #property, \
    fmt::format( \
        "{} {} {}", \
        meshShaderProperties.property[0], \
        meshShaderProperties.property[1], \
        meshShaderProperties.property[2] \
    ), \
    51 - sizeof(#property) \
);

        LUCUS_DEBUG("/----------------------------------------------------\\");
        LUCUS_DEBUG("| Mesh Shader Properties                             |");
        LUCUS_DEBUG("|----------------------------------------------------|");
        PRINT_PROPERTY(maxTaskWorkGroupTotalCount)
        PRINT_PROPERTY3(maxTaskWorkGroupCount)
        PRINT_PROPERTY(maxTaskWorkGroupInvocations)
        PRINT_PROPERTY3(maxTaskWorkGroupSize)
        PRINT_PROPERTY(maxTaskPayloadSize)
        PRINT_PROPERTY(maxTaskSharedMemorySize)
        PRINT_PROPERTY(maxTaskPayloadAndSharedMemorySize)
        PRINT_PROPERTY(maxMeshWorkGroupTotalCount)
        PRINT_PROPERTY3(maxMeshWorkGroupCount)
        PRINT_PROPERTY(maxMeshWorkGroupInvocations)
        PRINT_PROPERTY3(maxMeshWorkGroupSize)
        PRINT_PROPERTY(maxMeshSharedMemorySize)
        PRINT_PROPERTY(maxMeshPayloadAndSharedMemorySize)
        PRINT_PROPERTY(maxMeshOutputMemorySize)
        PRINT_PROPERTY(maxMeshPayloadAndOutputMemorySize)
        PRINT_PROPERTY(maxMeshOutputComponents)
        PRINT_PROPERTY(maxMeshOutputVertices)
        PRINT_PROPERTY(maxMeshOutputPrimitives)
        PRINT_PROPERTY(maxMeshOutputLayers)
        PRINT_PROPERTY(maxMeshMultiviewViewCount)
        PRINT_PROPERTY(meshOutputPerVertexGranularity)
        PRINT_PROPERTY(meshOutputPerPrimitiveGranularity)
        PRINT_PROPERTY(maxPreferredTaskWorkGroupInvocations)
        PRINT_PROPERTY(maxPreferredMeshWorkGroupInvocations)
        PRINT_PROPERTY_CASTED(prefersLocalInvocationVertexOutput, bool)
        PRINT_PROPERTY_CASTED(prefersLocalInvocationPrimitiveOutput, bool)
        PRINT_PROPERTY_CASTED(prefersCompactVertexOutput, bool)
        PRINT_PROPERTY_CASTED(prefersCompactPrimitiveOutput, bool)
        LUCUS_DEBUG("\\----------------------------------------------------/");

#undef PRINT_PROPERTY3
#undef PRINT_PROPERTY
#undef PRINT_PROPERTY_CASTED
    }

    void submitSingleTimeCommands(VkDevice device, VkCommandPool commandPool, VkQueue graphicsQueue, std::function<void(VkCommandBuffer cmd)>&& function) {
        VkCommandBufferAllocateInfo allocInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = commandPool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1
        };

        VkCommandBuffer commandBuffer;
        vkAllocateCommandBuffers(device, &allocInfo, &commandBuffer);

        VkCommandBufferBeginInfo beginInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
        };

        vkBeginCommandBuffer(commandBuffer, &beginInfo);

        function(commandBuffer);

        vkEndCommandBuffer(commandBuffer);

        VkSubmitInfo submitInfo{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &commandBuffer
        };

        vkQueueSubmit(graphicsQueue, 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(graphicsQueue);

        vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
    }
}
