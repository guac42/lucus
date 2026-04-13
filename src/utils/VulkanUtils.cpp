#include "VulkanUtils.h"

static constexpr const char* deviceTypeToString(const VkPhysicalDeviceType deviceType) {
    switch (deviceType) {
    case VK_PHYSICAL_DEVICE_TYPE_OTHER: return "Other";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "Integrated GPU";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "Discrete GPU";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "Virtual GPU";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "CPU";
    default: return "Unknown";
    }
}

namespace VulkanUtils {
    void initLogger() {
        _logger = spdlog::stdout_color_mt(LOGGER_NAME);
    }

    std::shared_ptr<spdlog::logger> logger() {
        return _logger;
    }

    void initValidationLogger() {
        _validationLogger = spdlog::stdout_color_mt(VALIDATION_LOGGER_NAME);
    }

    std::shared_ptr<spdlog::logger> validationLogger() {
        return _validationLogger;
    }

    void printAvailableExtensions(const std::vector<VkExtensionProperties>& extensions) {
        _logger->debug("/-------------------------------------------\\");
        _logger->debug("| Vulkan Available Extensions ({: >2})          |", extensions.size());
        _logger->debug("|-------------------------------------------|");
        for (const auto& extension : extensions) {
            _logger->debug("|   {:<39} |", extension.extensionName);
        }
        _logger->debug("\\-------------------------------------------/");
    }

    void printEnabledExtensions(const std::vector<const char*>& extensionNames) {
        _logger->debug("/-------------------------------------------\\");
        _logger->debug("| Enabled Extensions ({: >2})                   |", extensionNames.size());
        _logger->debug("|-------------------------------------------|");
        for (const auto extension : extensionNames) {
            _logger->debug("|   {:<39} |", extension);
        }
        _logger->debug("\\-------------------------------------------/");
    }

    void printDevicesAndInfos(const std::vector<VkPhysicalDevice>& devices) {
        _logger->debug("/-------------------------------------------\\");
        _logger->debug("| Physical Devices ({: >2})                     |", devices.size());
        _logger->debug("|-------------------------------------------|");
        for (const auto& device : devices) {
            VkPhysicalDeviceProperties deviceProperties;
            vkGetPhysicalDeviceProperties(device, &deviceProperties);

            _logger->debug("| {:<41} |", deviceProperties.deviceName);
            _logger->debug("|    Type: {:>32} |", deviceTypeToString(deviceProperties.deviceType));
            _logger->debug("|    ID: {:>34} |", deviceProperties.deviceID);
            _logger->debug("|    API Version: {:>23}.{:1} |", VK_API_VERSION_MAJOR(deviceProperties.apiVersion),
                           VK_API_VERSION_MINOR(deviceProperties.apiVersion));
            _logger->debug("|    Driver Version: {:>22} |", deviceProperties.apiVersion);
        }
        _logger->debug("\\-------------------------------------------/");
    }

    void printSelectedDevice(const VkPhysicalDeviceProperties& deviceProperties) {
        _logger->info("/-------------------------------------------\\");
        _logger->info("| Selected Device ({:4})                    |", deviceProperties.deviceID);
        _logger->info("|-------------------------------------------|");
        _logger->info("| {:<41} |", deviceProperties.deviceName);
        _logger->info("|    Type: {:>32} |", deviceTypeToString(deviceProperties.deviceType));
        _logger->info("|    ID: {:>34} |", deviceProperties.deviceID);
        _logger->info("|    API Version: {:>23}.{:1} |", VK_API_VERSION_MAJOR(deviceProperties.apiVersion),
                      VK_API_VERSION_MINOR(deviceProperties.apiVersion));
        _logger->info("|    Driver Version: {:>22} |", deviceProperties.apiVersion);
        _logger->info("\\-------------------------------------------/");
    }

    void printDeviceLimits(const VkPhysicalDeviceProperties& deviceProperties) {
#define PRINT_LIMIT(name, value) _logger->debug("| {0}{1:>{2}} |", name, deviceProperties.limits.value, 51-sizeof(name));

        _logger->debug("/----------------------------------------------------\\");
        _logger->debug("| Device Limits ({:4})                               |", deviceProperties.deviceID);
        _logger->debug("| {:<50} |", deviceProperties.deviceName);
        _logger->debug("|----------------------------------------------------|");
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
        _logger->debug(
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
        _logger->debug(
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
        _logger->debug(
            "| {0}{1:>{2}} |",
            "maxViewportDimensions",
            fmt::format(
                "{} {}",
                deviceProperties.limits.maxViewportDimensions[0],
                deviceProperties.limits.maxViewportDimensions[1]
            ),
            51 - sizeof("maxViewportDimensions")
        );
        _logger->debug(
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
        _logger->debug(
            "| {0}{1:>{2}} |",
            "pointSizeRange",
            fmt::format(
                "[{},{}]",
                deviceProperties.limits.pointSizeRange[0],
                deviceProperties.limits.pointSizeRange[1]
            ),
            51 - sizeof("pointSizeRange")
        );
        _logger->debug(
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
        _logger->debug("\\----------------------------------------------------/");

#undef PRINT_LIMIT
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
