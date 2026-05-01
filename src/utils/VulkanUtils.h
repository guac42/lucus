#ifndef LUCUS_VULKANUTILS_HPP
#define LUCUS_VULKANUTILS_HPP

#include <vector>
#include <fstream>
#include <optional>
#include <functional>

#include <vulkan/vulkan_core.h>


namespace VulkanUtils {
    void printAvailableExtensions(const std::vector<VkExtensionProperties>& extensions);
    void printEnabledExtensions(const std::vector<const char*>& extensionNames);
    void printDevicesAndInfos(const std::vector<VkPhysicalDevice>& devices);
    void printSelectedDevice(const VkPhysicalDeviceProperties& deviceProperties);
    void printDeviceLimits(const VkPhysicalDeviceProperties& deviceProperties);
    void printMeshShaderLimits(const VkPhysicalDeviceMeshShaderPropertiesEXT& meshShaderProperties);

    template<std::integral T = char>
    std::optional<std::vector<T>> readFile(const std::string& filePath);

    // TODO: Think about batching single time commands together for unified submission
    void submitSingleTimeCommands(VkDevice device, VkCommandPool commandPool, VkQueue graphicsQueue, std::function<void(VkCommandBuffer cmd)>&& function);
};

template<std::integral T>
std::optional<std::vector<T>> VulkanUtils::readFile(const std::string& filePath) {
    std::ifstream file(filePath, std::ios::ate | std::ios::binary);

    if (!file.is_open()) {
        return std::nullopt;
    }

    const size_t fileSize = file.tellg();
    std::vector<T> buffer(fileSize / sizeof(T));

    file.seekg(0);
    file.read((char*)buffer.data(), fileSize);

    file.close();

    return buffer;
}

#endif //LUCUS_VULKANUTILS_HPP
