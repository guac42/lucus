#include "VulkanEngine.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>
#include <chrono>

#define VMA_IMPLEMENTATION
#include "vk_mem_alloc.h"

#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include "VulkanEngine.h"

#include <stb_image.h>

#include <fmt/base.h>

#include "../camera/ArcBallCamera.h"
#include "../rendering/PipelineBuilder.h"
#include "ShaderModule.h"
#include "../rendering/descriptors/DescriptorWriter.h"
#include "../utils/VulkanUtils.h"

// Layers required for validation
const std::vector validationLayers = {
    "VK_LAYER_KHRONOS_validation",
};

// Required device extensions
const std::vector deviceExtensions = {
    VK_KHR_SWAPCHAIN_EXTENSION_NAME,
#ifdef __APPLE__
    "VK_KHR_portability_subset"
#endif
};

#ifdef NDEBUG
constexpr bool enableValidationLayers = false;
#else
constexpr bool enableValidationLayers = true;
#endif


constexpr double NS_TO_MS = 1.0 / 1000000.0;

inline const char* SYSTEM_MAP[4] = {
    "Normal",
    "Deferred",
    "Oit",
    "Last"
};

static float randFloat(const float low, const float high) {
    return low + static_cast<float>(rand()) / (RAND_MAX / (high - low));
}

static constexpr spdlog::level::level_enum messageSeverityToLoggerLevel(
    const VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity) {
    switch (messageSeverity) {
    case VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT: return spdlog::level::trace;
    case VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT: return spdlog::level::info;
    case VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT: return spdlog::level::warn;
    case VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT: return spdlog::level::err;
    default: return spdlog::level::off;
    }
}

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
    VkDebugUtilsMessageTypeFlagsEXT messageType,
    const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
    void* pUserData) {
    VulkanUtils::validationLogger()->log(messageSeverityToLoggerLevel(messageSeverity), pCallbackData->pMessage);

    return VK_FALSE;
}

VkResult CreateDebugUtilsMessengerEXT(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT* pCreateInfo,
                                      const VkAllocationCallbacks* pAllocator,
                                      VkDebugUtilsMessengerEXT* pDebugMessenger) {
    auto func = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
    if (func != nullptr) {
        return func(instance, pCreateInfo, pAllocator, pDebugMessenger);
    }
    else {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
}

void DestroyDebugUtilsMessengerEXT(VkInstance instance, VkDebugUtilsMessengerEXT debugMessenger,
                                   const VkAllocationCallbacks* pAllocator) {
    auto func = (PFN_vkDestroyDebugUtilsMessengerEXT)
        vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
    if (func != nullptr) {
        func(instance, debugMessenger, pAllocator);
    }
}

VulkanEngine::VulkanEngine(const int width, const int height)
    : window(nullptr),
      windowWidth(width),
      windowHeight(height),
      instance(nullptr),
      debugMessenger(nullptr),
      surface(nullptr),
      allocator(nullptr),
      physicalDeviceProperties(),
      device(nullptr),
      graphicsQueue(nullptr),
      presentQueue(nullptr),
      swapChain(nullptr),
      swapChainImageFormat(),
      swapChainExtent(),
      globalDescriptorSetLayout(nullptr),
      forwardPipelineLayout(nullptr),
      forwardPipeline(nullptr),
      geometryPipelineLayout(nullptr),
      geometryPipeline(nullptr),
      commandPool(nullptr), queryPool(nullptr),
      frames(),
      planeMeshIndex(0),
      modelMeshIndex(0),
      linearSampler(nullptr),
      descriptorPool(nullptr),
      stats(),
      camera(nullptr),
      renderingSystem() {
    for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        frames[i].frameIndex = i;
    }
}

void VulkanEngine::run() {
    VulkanUtils::initLogger();

    setupScene();
    initWindow();
    initVulkan();
    mainLoop();
    cleanup();
}

bool VulkanEngine::QueueFamilyIndices::isComplete() const {
    return graphicsAndComputeFamily.has_value() && presentFamily.has_value();
}

void VulkanEngine::initWindow() {
    // For renderdoc to work
    // glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);
    glfwInit();

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

    window = glfwCreateWindow(windowWidth, windowHeight, "Lucus", nullptr, nullptr);
    if (window == nullptr) {
        const char* error;
        glfwGetError(&error);

        throw std::runtime_error(fmt::format("Error creating window: {}", error));
    }

    glfwSetWindowUserPointer(window, this);
    glfwSetFramebufferSizeCallback(window, framebufferResizeCallback);
    glfwSetKeyCallback(window, keyCallback);
    glfwSetCursorPosCallback(window, cursorCallback);
    glfwSetMouseButtonCallback(window, mouseButtonCallback);
    glfwSetScrollCallback(window, scrollCallback);
}

void VulkanEngine::initVulkan() {
    if (enableValidationLayers && !checkValidationLayerSupport()) {
        throw std::runtime_error("validation layers requested, but not available!");
    }

    createInstance();
    setupDebugMessenger();
    createSurface();
    pickPhysicalDevice();
    createLogicalDevice();
    createAllocator();
    createSwapChain();
    createImageViews();
    createDepthResources();
    createDeferredResources();
    createDescriptorSetLayout();
    createPipelines();
    onFramebufferResize();
    createCommandPool();
    createQueryPool();
    createTextureImages();
    createTextureSampler();

    // Initialize megabuffer system
    // primaryMesh = Mesh::loadObj(MODEL_PATH);
    primaryMesh = Mesh::trefoil();
    const Mesh planeMesh = Mesh::plane();

    // Calculate total buffer sizes needed
    const uint32_t totalVertexCount = primaryMesh.getVertices().size() + planeMesh.getVertices().size();
    const uint32_t totalIndexCount = primaryMesh.getIndices().size() + planeMesh.getIndices().size();
    const VkDeviceSize vertexBufferSize = totalVertexCount * sizeof(Mesh::Vertex) * 2; // 2x for headroom
    const VkDeviceSize indexBufferSize = totalIndexCount * sizeof(uint32_t) * 2; // uint32, not uint16

    meshRegistry.init(device, allocator, vertexBufferSize, indexBufferSize);

    // Upload mesh data to mega buffers
    // Convert uint16 indices to uint32
    std::vector<uint32_t> modelIndices32(primaryMesh.getIndices().size());
    for (size_t i = 0; i < primaryMesh.getIndices().size(); i++) {
        modelIndices32[i] = static_cast<uint32_t>(primaryMesh.getIndices()[i]);
    }

    std::vector<uint32_t> planeIndices32(planeMesh.getIndices().size());
    for (size_t i = 0; i < planeMesh.getIndices().size(); i++) {
        planeIndices32[i] = static_cast<uint32_t>(planeMesh.getIndices()[i]);
    }

    // Allocate mesh regions
    modelMeshIndex = meshRegistry.allocateMesh(
        primaryMesh.getVertices().data(),
        primaryMesh.getVertices().size(),
        sizeof(Mesh::Vertex),
        modelIndices32.data(),
        modelIndices32.size()
    );

    planeMeshIndex = meshRegistry.allocateMesh(
        planeMesh.getVertices().data(),
        planeMesh.getVertices().size(),
        sizeof(Mesh::Vertex),
        planeIndices32.data(),
        planeIndices32.size()
    );

    // Upload mesh data to GPU via VulkanBuffer
    {
        // Upload model vertices (offset 0)
        VkDeviceSize vertexSize = primaryMesh.getVertices().size() * sizeof(Mesh::Vertex);
        VulkanBuffer::uploadToBuffer(allocator, device, commandPool, graphicsQueue,
                                     meshRegistry.getMegaVertexBuffer(), VkDeviceSize{0},
                                     static_cast<const void*>(primaryMesh.getVertices().data()), vertexSize);

        // Upload model indices (offset 0)
        VkDeviceSize indexSize = modelIndices32.size() * sizeof(uint32_t);
        VulkanBuffer::uploadToBuffer(allocator, device, commandPool, graphicsQueue,
                                     meshRegistry.getMegaIndexBuffer(), VkDeviceSize{0},
                                     static_cast<const void*>(modelIndices32.data()), indexSize);

        // Upload plane vertices (at vertexOffset in the mega-buffer)
        vertexSize = planeMesh.getVertices().size() * sizeof(Mesh::Vertex);
        VkDeviceSize vertexOffset = meshRegistry.getMesh(planeMeshIndex).vertexOffset * sizeof(Mesh::Vertex);
        VulkanBuffer::uploadToBuffer(allocator, device, commandPool, graphicsQueue,
                                     meshRegistry.getMegaVertexBuffer(), vertexOffset,
                                     static_cast<const void*>(planeMesh.getVertices().data()), vertexSize);

        // Upload plane indices (at indexOffset in the mega-buffer)
        indexSize = planeIndices32.size() * sizeof(uint32_t);
        VkDeviceSize indexOffset = meshRegistry.getMesh(planeMeshIndex).firstIndex * sizeof(uint32_t);
        VulkanBuffer::uploadToBuffer(allocator, device, commandPool, graphicsQueue,
                                     meshRegistry.getMegaIndexBuffer(), indexOffset,
                                     static_cast<const void*>(planeIndices32.data()), indexSize);
    }

    fontRenderer.init({
        .device = device,
        .physicalDevice = physicalDevice,
        .allocator = allocator,
        .commandPool = commandPool,
        .graphicsQueue = graphicsQueue,
        .colorFormat = swapChainImageFormat,
        .depthFormat = findDepthFormat(),
        .textureSampler = linearSampler,
        .globalDescriptorSetLayout = globalDescriptorSetLayout,
        .fontPath = "assets/fonts/Gudea-Regular.ttf",
    });
    materialRegistry.init(allocator);
    drawList.init(&materialRegistry);
    createUniformBuffers();
    createOITResources();
    populateUniformBuffers();
    createDescriptorPool();
    initBindlessDescriptors();
    createCommandBuffers();
    createSyncObjects();
}

void VulkanEngine::createInstance() {
    // Set application info
    VkApplicationInfo appInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "Lucus",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .pEngineName = "Lucus Engine",
        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_3
    };

    // Set instance creation info
    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    // Enumerate extensions
    uint32_t extensionCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, nullptr);

    std::vector<VkExtensionProperties> availableExtensions(extensionCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, availableExtensions.data());

    // Print a list of all available extensions
    VulkanUtils::printAvailableExtensions(availableExtensions);

    // Get required extensions
    const auto extensions = getRequiredExtensions();
    createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    createInfo.ppEnabledExtensionNames = extensions.data();

    // Print a list of the enabled extensions
    VulkanUtils::printEnabledExtensions(extensions);

    VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{};
    if (enableValidationLayers) {
        createInfo.enabledLayerCount = static_cast<uint32_t>(validationLayers.size());
        createInfo.ppEnabledLayerNames = validationLayers.data();

        // Initialize the logger for validation layer
        VulkanUtils::initValidationLogger();

        populateDebugMessengerCreateInfo(debugCreateInfo);
        createInfo.pNext = (VkDebugUtilsMessengerCreateInfoEXT*)&debugCreateInfo;
    }
    else {
        createInfo.enabledLayerCount = 0;
    }

    // Create instance
    if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS) {
        throw std::runtime_error("failed to create instance!");
    }
}

bool VulkanEngine::checkValidationLayerSupport() {
    uint32_t layerCount;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);

    std::vector<VkLayerProperties> availableLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());

    for (const char* layerName : validationLayers) {
        bool layerFound = false;

        for (const auto& layerProperties : availableLayers) {
            if (strcmp(layerName, layerProperties.layerName) == 0) {
                layerFound = true;
                break;
            }
        }

        if (!layerFound) {
            return false;
        }
    }

    return true;
}

std::vector<const char*> VulkanEngine::getRequiredExtensions() {
    uint32_t glfwExtensionCount = 0;
    const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionCount);

    std::vector extensions(glfwExtensions, glfwExtensions + glfwExtensionCount);

#ifdef __APPLE__
    extensions.emplace_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
#endif
#ifdef __arm64__
    extensions.emplace_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
#endif

    if (enableValidationLayers) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    return extensions;
}

void VulkanEngine::populateDebugMessengerCreateInfo(VkDebugUtilsMessengerCreateInfoEXT& createInfo) {
    createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    createInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    createInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    createInfo.pfnUserCallback = debugCallback;
    createInfo.pUserData = nullptr; // Optional
}

void VulkanEngine::setupDebugMessenger() {
    if (!enableValidationLayers) return;

    VkDebugUtilsMessengerCreateInfoEXT createInfo{};
    populateDebugMessengerCreateInfo(createInfo);

    if (CreateDebugUtilsMessengerEXT(instance, &createInfo, nullptr, &debugMessenger) != VK_SUCCESS) {
        throw std::runtime_error("failed to set up debug messenger!");
    }
}

void VulkanEngine::createSurface() {
    if (glfwCreateWindowSurface(instance, window, nullptr, &surface) != VK_SUCCESS) {
        throw std::runtime_error("failed to create window surface!");
    }
}

void VulkanEngine::pickPhysicalDevice() {
    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);

    if (deviceCount == 0) {
        throw std::runtime_error("failed to find GPUs with Vulkan support!");
    }

    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());

    // Print a list of available devices with some info
    VulkanUtils::printDevicesAndInfos(devices);

    for (const auto& device : devices) {
        if (isDeviceSuitable(device)) {
            physicalDevice = device;
            break;
        }
    }

    if (physicalDevice == VK_NULL_HANDLE) {
        throw std::runtime_error("failed to find a suitable GPU!");
    }

    vkGetPhysicalDeviceProperties(physicalDevice, &physicalDeviceProperties);

    // Print selected device info
    VulkanUtils::printSelectedDevice(physicalDeviceProperties);
    // Print a complete list of limits for the selected device
    VulkanUtils::printDeviceLimits(physicalDeviceProperties);
}

void VulkanEngine::createLogicalDevice() {
    QueueFamilyIndices indices = findQueueFamilies(physicalDevice);

    std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
    std::set uniqueQueueFamilies = {indices.graphicsAndComputeFamily.value(), indices.presentFamily.value()};

    float queuePriority = 1.0f;
    for (uint32_t queueFamily : uniqueQueueFamilies) {
        VkDeviceQueueCreateInfo queueCreateInfo{};
        queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueCreateInfo.queueFamilyIndex = queueFamily;
        queueCreateInfo.queueCount = 1;
        queueCreateInfo.pQueuePriorities = &queuePriority;
        queueCreateInfos.push_back(queueCreateInfo);
    }

    VkPhysicalDeviceVulkan13Features deviceFeatures13{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = nullptr,
        .synchronization2 = VK_TRUE,
        .dynamicRendering = VK_TRUE,
    };

    VkPhysicalDeviceVulkan12Features deviceFeatures12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &deviceFeatures13,
        .shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
        .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
        .descriptorBindingPartiallyBound = VK_TRUE,
        .runtimeDescriptorArray = VK_TRUE,
        .hostQueryReset = VK_TRUE,
        .bufferDeviceAddress = VK_TRUE,
    };

    VkPhysicalDeviceFeatures deviceFeatures{
        .samplerAnisotropy = VK_TRUE,
        .fragmentStoresAndAtomics = VK_TRUE,
    };

    VkPhysicalDeviceFeatures2 deviceFeatures2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &deviceFeatures12,
        .features = deviceFeatures,
    };

    VkDeviceCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &deviceFeatures2,
        .queueCreateInfoCount = static_cast<uint32_t>(queueCreateInfos.size()),
        .pQueueCreateInfos = queueCreateInfos.data(),
        .enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size()),
        .ppEnabledExtensionNames = deviceExtensions.data(),
    };

#ifdef __APPLE__
    createInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#endif

    if (enableValidationLayers) {
        createInfo.enabledLayerCount = static_cast<uint32_t>(validationLayers.size());
        createInfo.ppEnabledLayerNames = validationLayers.data();
    }
    else {
        createInfo.enabledLayerCount = 0;
    }

    if (vkCreateDevice(physicalDevice, &createInfo, nullptr, &device) != VK_SUCCESS) {
        throw std::runtime_error("failed to create logical device!");
    }

    vkGetDeviceQueue(device, indices.graphicsAndComputeFamily.value(), 0, &graphicsQueue);
    vkGetDeviceQueue(device, indices.presentFamily.value(), 0, &presentQueue);
}

void VulkanEngine::createAllocator() {
    VmaAllocatorCreateInfo allocatorCreateInfo = {};
    allocatorCreateInfo.physicalDevice = physicalDevice;
    allocatorCreateInfo.device = device;
    allocatorCreateInfo.instance = instance;
    allocatorCreateInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;

    vmaCreateAllocator(&allocatorCreateInfo, &allocator);
}

void VulkanEngine::createSwapChain() {
    SwapChainSupportDetails swapChainSupport = querySwapChainSupport(physicalDevice);

    VkSurfaceFormatKHR surfaceFormat = chooseSwapSurfaceFormat(swapChainSupport.formats);
    // Disables Vsync
    // VkPresentModeKHR presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
    VkPresentModeKHR presentMode = chooseSwapPresentMode(swapChainSupport.presentModes);
    VkExtent2D extent = chooseSwapExtent(swapChainSupport.capabilities);

    uint32_t imageCount = swapChainSupport.capabilities.minImageCount + 1;
    if (swapChainSupport.capabilities.maxImageCount > 0 && imageCount > swapChainSupport.capabilities.maxImageCount) {
        imageCount = swapChainSupport.capabilities.maxImageCount;
    }

    VkSwapchainCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    createInfo.surface = surface;
    createInfo.minImageCount = imageCount;
    createInfo.imageFormat = surfaceFormat.format;
    createInfo.imageColorSpace = surfaceFormat.colorSpace;
    createInfo.imageExtent = extent;
    createInfo.imageArrayLayers = 1;
    createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

    QueueFamilyIndices indices = findQueueFamilies(physicalDevice);
    uint32_t queueFamilyIndices[] = {indices.graphicsAndComputeFamily.value(), indices.presentFamily.value()};

    if (indices.graphicsAndComputeFamily != indices.presentFamily) {
        createInfo.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        createInfo.queueFamilyIndexCount = 2;
        createInfo.pQueueFamilyIndices = queueFamilyIndices;
    }
    else {
        createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        createInfo.queueFamilyIndexCount = 0; // Optional
        createInfo.pQueueFamilyIndices = nullptr; // Optional
    }

    createInfo.preTransform = swapChainSupport.capabilities.currentTransform;
    createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    createInfo.presentMode = presentMode;
    createInfo.clipped = VK_TRUE;
    createInfo.oldSwapchain = VK_NULL_HANDLE;

    if (vkCreateSwapchainKHR(device, &createInfo, nullptr, &swapChain) != VK_SUCCESS) {
        throw std::runtime_error("failed to create swap chain!");
    }

    vkGetSwapchainImagesKHR(device, swapChain, &imageCount, nullptr);
    swapChainImages.resize(imageCount);
    vkGetSwapchainImagesKHR(device, swapChain, &imageCount, swapChainImages.data());

    swapChainImageFormat = surfaceFormat.format;
    swapChainExtent = extent;
}

void VulkanEngine::createImageViews() {
    swapChainImageViews.resize(swapChainImages.size());

    for (size_t i = 0; i < swapChainImages.size(); i++) {
        swapChainImageViews[i] = createImageView(swapChainImages[i], swapChainImageFormat, VK_IMAGE_ASPECT_COLOR_BIT);
    }
}

void VulkanEngine::createDepthResources() {
    VkFormat depthFormat = findDepthFormat();

    depthImage = VulkanImage::createGpuImage(allocator,
                                             swapChainExtent.width, swapChainExtent.height,
                                             depthFormat,
                                             VK_IMAGE_TILING_OPTIMAL,
                                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    VulkanImage::attachView(device, depthImage, VK_IMAGE_ASPECT_DEPTH_BIT);
}

void VulkanEngine::createDeferredResources() {
    // Currently:
    // Position, Normal, Albedo
    // Need:
    // Position, Normal, UV, Material data

    // The material index image would use VK_FORMAT_R32_UINT,
    // which, as far as I can tell, cannot be used as a color attachment.
    // This means it would need a descriptor to be written and read.

    // Plan 1:
    // Depth
    // Position + UV.x, Normal + UV.y, Material index

    // TODO: Compare benchmarks
    // Plan 2:
    // Depth
    // Normal.xy + UV.xy, Material index + Normal.z sign

    deferredPos = VulkanImage::createGpuImage(allocator, swapChainExtent.width, swapChainExtent.height,
                                              VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_TILING_OPTIMAL,
                                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    deferredNorm = VulkanImage::createGpuImage(allocator, swapChainExtent.width, swapChainExtent.height,
                                               VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_TILING_OPTIMAL,
                                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    deferredAlbedo = VulkanImage::createGpuImage(allocator, swapChainExtent.width, swapChainExtent.height,
                                                 VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
                                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    VulkanImage::attachView(device, deferredPos, VK_IMAGE_ASPECT_COLOR_BIT);
    VulkanImage::attachView(device, deferredNorm, VK_IMAGE_ASPECT_COLOR_BIT);
    VulkanImage::attachView(device, deferredAlbedo, VK_IMAGE_ASPECT_COLOR_BIT);
}

void VulkanEngine::createDescriptorSetLayout() {
    VulkanUtils::logger()->debug("Creating descriptor set layouts");

    std::array<VkDescriptorSetLayoutBinding, 3> computeUboLayoutBindings{
        {
            {
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers = nullptr // Optional
            },
            {
                .binding         = 1,
                .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1,
                .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
            },
            {
                .binding         = 2,
                .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1,
                .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
            }
        }
    };

    VkDescriptorSetLayoutCreateInfo computeLayoutBinding{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = static_cast<uint32_t>(computeUboLayoutBindings.size()),
        .pBindings = computeUboLayoutBindings.data()
    };

    if (vkCreateDescriptorSetLayout(device, &computeLayoutBinding, nullptr, &computeDescriptorSetLayout) != VK_SUCCESS) {
        throw std::runtime_error("failed to create descriptor set layout!");
    }

    VkDescriptorSetLayoutBinding globalUboLayoutBinding{
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .pImmutableSamplers = nullptr // Optional
    };

    VkDescriptorSetLayoutCreateInfo globalLayoutBinding{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &globalUboLayoutBinding
    };

    if (vkCreateDescriptorSetLayout(device, &globalLayoutBinding, nullptr, &globalDescriptorSetLayout) != VK_SUCCESS) {
        throw std::runtime_error("failed to create descriptor set layout!");
    }

    std::array<VkDescriptorSetLayoutBinding, 4> lightingLayoutBindings{
        {
            { // position
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .pImmutableSamplers = nullptr // Optional
            },
            { // normal
                .binding = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .pImmutableSamplers = nullptr // Optional
            },
            { // albedo
                .binding = 2,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .pImmutableSamplers = nullptr // Optional
            },
            { // depth
                .binding = 3,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .pImmutableSamplers = nullptr // Optional
            },
        }
    };

    VkDescriptorSetLayoutCreateInfo lightingLayoutBinding{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = static_cast<uint32_t>(lightingLayoutBindings.size()),
        .pBindings = lightingLayoutBindings.data()
    };

    if (vkCreateDescriptorSetLayout(device, &lightingLayoutBinding, nullptr, &lightingDescriptorSetLayout) != VK_SUCCESS) {
        throw std::runtime_error("failed to create descriptor set layout!");
    }

    std::array<VkDescriptorSetLayoutBinding, 3> depthLayoutBindings{
        {
            { // atomic sbo
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .pImmutableSamplers = nullptr // Optional
            },
            { // head index image
                .binding = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .pImmutableSamplers = nullptr // Optional
            },
            { // linked list node buffer
                .binding = 2,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .pImmutableSamplers = nullptr // Optional
            },
        }
    };

    VkDescriptorSetLayoutCreateInfo depthLayoutBinding{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = static_cast<uint32_t>(depthLayoutBindings.size()),
        .pBindings = depthLayoutBindings.data()
    };

    if (vkCreateDescriptorSetLayout(device, &depthLayoutBinding, nullptr, &depthDescriptorSetLayout) != VK_SUCCESS) {
        throw std::runtime_error("failed to create descriptor set layout!");
    }

    std::array<VkDescriptorSetLayoutBinding, 3> colorLayoutBindings{
        {
            { // head index image
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .pImmutableSamplers = nullptr // Optional
            },
            { // linked list node buffer
                .binding = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .pImmutableSamplers = nullptr // Optional
            },
            { // framebuffer color
                .binding = 2,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            }
        }
    };

    VkDescriptorSetLayoutCreateInfo colorLayoutBinding{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = static_cast<uint32_t>(colorLayoutBindings.size()),
        .pBindings = colorLayoutBindings.data()
    };

    if (vkCreateDescriptorSetLayout(device, &colorLayoutBinding, nullptr, &colorDescriptorSetLayout) != VK_SUCCESS) {
        throw std::runtime_error("failed to create descriptor set layout!");
    }

    // Initialize the bindless registry early so its layout is available for createPipelines.
    // Per-frame descriptor set writes happen later in initBindlessDescriptors.
    textureRegistry.init(device, MAX_FRAMES_IN_FLIGHT);
}

void VulkanEngine::createPipelines() {
    VulkanUtils::logger()->debug("Creating graphics pipelines");

    // The chosen depth format
    VkFormat depthFormat = findDepthFormat();

    // Common vertex input and render-pass settings shared by world-geometry pipelines.
    auto attributeDescriptions = Mesh::Vertex::getAttributeDescriptions();
    PipelineBuilder pipelineBuilder = PipelineBuilder()
                                      .addVertexBindingDescription(Mesh::Vertex::getBindingDescription())
                                      .addVertexAttributeDescription(attributeDescriptions[0])
                                      .addVertexAttributeDescription(attributeDescriptions[1])
                                      .addVertexAttributeDescription(attributeDescriptions[2])
                                      .enableDepthTest(true)
                                      .addColorAttachment(swapChainImageFormat)
                                      .setDepthAttachment(depthFormat);

    // Bindless world-geometry pipelines — set 0 = global bindless layout,
    // one push constant (uint32 drawIndex) covering both stages.
    ShaderModule bindlessVertModule = ShaderModule::fromFile("shaders/bindless.v.spv", device);

    const VkPushConstantRange drawIndexPush{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(uint32_t),
    };

    // Phong forward pipeline
    {
        ShaderModule fragModule = ShaderModule::fromFile("shaders/forward.f.spv", device);

        auto builder = pipelineBuilder
                       .addShaderStage(bindlessVertModule.getStageCreateInfo())
                       .addShaderStage(fragModule.getStageCreateInfo())
                       .addDescriptorSetLayout(textureRegistry.getLayout())
                       .addPushConstantRange(drawIndexPush)
                       .buildPipeline(device);

        forwardPipeline = builder.pipeline;
        forwardPipelineLayout = builder.layout;

        fragModule.destroy(device);
    }

    pipelineBuilder.clear();

    // Deferred geometry pipeline
    {
        ShaderModule fragModule = ShaderModule::fromFile("shaders/deferred_geom.f.spv", device);

        auto builder = pipelineBuilder
            .addVertexBindingDescription(Mesh::Vertex::getBindingDescription())
            .addVertexAttributeDescription(attributeDescriptions[0])
            .addVertexAttributeDescription(attributeDescriptions[1])
            .addVertexAttributeDescription(attributeDescriptions[2])
            .enableDepthTest(true)
            .addColorAttachment(deferredPos.format)
            .addColorAttachment(deferredNorm.format)
            .addColorAttachment(deferredAlbedo.format)
            .setDepthAttachment(depthFormat)
            .addShaderStage(bindlessVertModule.getStageCreateInfo())
            .addShaderStage(fragModule.getStageCreateInfo())
            .addDescriptorSetLayout(textureRegistry.getLayout())
            .addPushConstantRange(drawIndexPush)
            .buildPipeline(device);

        geometryPipeline = builder.pipeline;
        geometryPipelineLayout = builder.layout;

        fragModule.destroy(device);
    }

    pipelineBuilder.clear();

    // OIT depth pipeline
    {
        ShaderModule fragModule = ShaderModule::fromFile("shaders/oit_depth.f.spv", device);

        auto builder = pipelineBuilder
            .addVertexBindingDescription(Mesh::Vertex::getBindingDescription())
            .addVertexAttributeDescription(attributeDescriptions[0])
            .addVertexAttributeDescription(attributeDescriptions[1])
            .addVertexAttributeDescription(attributeDescriptions[2])
            .enableDepthTest(false)
            .setDepthAttachment(depthFormat)
            .addShaderStage(bindlessVertModule.getStageCreateInfo())
            .addShaderStage(fragModule.getStageCreateInfo())
            .addDescriptorSetLayout(textureRegistry.getLayout())
            .addDescriptorSetLayout(depthDescriptorSetLayout)
            .addPushConstantRange(drawIndexPush)
            .buildPipeline(device);

        depthPipeline = builder.pipeline;
        depthPipelineLayout = builder.layout;

        fragModule.destroy(device);
    }

    bindlessVertModule.destroy(device);
    pipelineBuilder.clear();

    // Deferred lighting pipeline
    {
        ShaderModule vertModule = ShaderModule::fromFile("shaders/fullscreen_quad.v.spv", device);
        ShaderModule fragModule = ShaderModule::fromFile("shaders/deferred_lighting.f.spv", device);

        auto builder = pipelineBuilder
            .setCullMode(VK_CULL_MODE_FRONT_BIT)
            .disableDepthTest()
            .addColorAttachment(swapChainImageFormat)
            .addShaderStage(vertModule.getStageCreateInfo())
            .addShaderStage(fragModule.getStageCreateInfo())
            .addDescriptorSetLayout(globalDescriptorSetLayout)
            .addDescriptorSetLayout(lightingDescriptorSetLayout)
            .buildPipeline(device);

        lightingPipeline = builder.pipeline;
        lightingPipelineLayout = builder.layout;

        vertModule.destroy(device);
        fragModule.destroy(device);
    }

    pipelineBuilder.clear();

    // OIT color pipeline
    {
        ShaderModule vertModule = ShaderModule::fromFile("shaders/fullscreen_quad.v.spv", device);
        ShaderModule fragModule = ShaderModule::fromFile("shaders/oit_color.f.spv", device);

        auto builder = pipelineBuilder
            .setCullMode(VK_CULL_MODE_FRONT_BIT)
            .disableDepthTest()
            .addColorAttachment(swapChainImageFormat)
            .addShaderStage(vertModule.getStageCreateInfo())
            .addShaderStage(fragModule.getStageCreateInfo())
            .addDescriptorSetLayout(colorDescriptorSetLayout)
            .buildPipeline(device);

        colorPipeline = builder.pipeline;
        colorPipelineLayout = builder.layout;

        vertModule.destroy(device);
        fragModule.destroy(device);
    }

    pipelineBuilder.clear();

    // Compute pipeline
    {
        ShaderModule computeModule = ShaderModule::fromFile("shaders/dance.c.spv", device);

        auto builder = pipelineBuilder
            .addShaderStage(computeModule.getStageCreateInfo())
            .addDescriptorSetLayout(computeDescriptorSetLayout)
            .buildComputePipeline(device);

        computePipeline = builder.pipeline;
        computePipelineLayout = builder.layout;

        computeModule.destroy(device);
    }
}

void VulkanEngine::createCommandPool() {
    QueueFamilyIndices queueFamilyIndices = findQueueFamilies(physicalDevice);

    VkCommandPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = queueFamilyIndices.graphicsAndComputeFamily.value()
    };

    if (vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool) != VK_SUCCESS) {
        throw std::runtime_error("failed to create command pool!");
    }
}

void VulkanEngine::createQueryPool() {
    VkQueryPoolCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .pNext = nullptr, // Optional
        .flags = 0, // Reserved for future use, must be 0!
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = MAX_FRAMES_IN_FLIGHT * 2,
    };

    if (vkCreateQueryPool(device, &createInfo, nullptr, &queryPool) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create time query pool!");
    }

    // Reset the query pool
    vkResetQueryPool(device, queryPool, 0, MAX_FRAMES_IN_FLIGHT * 2);
}

void VulkanEngine::createTextureImages() {
    textureAlbedo = createTextureImage("assets/materials/Rock_CliffVolcanic/albedo.png",
                                       VK_FORMAT_R8G8B8A8_SRGB);
    VulkanImage::attachView(device, textureAlbedo, VK_IMAGE_ASPECT_COLOR_BIT);

    textureNormal = createTextureImage("assets/materials/Rock_CliffVolcanic/normal.png",
                                       VK_FORMAT_R8G8B8A8_UNORM);
    VulkanImage::attachView(device, textureNormal, VK_IMAGE_ASPECT_COLOR_BIT);
}

void VulkanEngine::createTextureSampler() {
    VkSamplerCreateInfo linearInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .mipLodBias = 0.0f,
        .anisotropyEnable = VK_TRUE,
        .maxAnisotropy = physicalDeviceProperties.limits.maxSamplerAnisotropy,
        .compareEnable = VK_FALSE,
        .compareOp = VK_COMPARE_OP_ALWAYS,
        .minLod = 0.0f,
        .maxLod = 0.0f,
        .borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    };

    if (vkCreateSampler(device, &linearInfo, nullptr, &linearSampler) != VK_SUCCESS) {
        throw std::runtime_error("failed to create linear sampler!");
    }

    VkSamplerCreateInfo nearestInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .mipLodBias = 0.0f,
        .anisotropyEnable = VK_FALSE,
        .compareEnable = VK_FALSE,
        .compareOp = VK_COMPARE_OP_ALWAYS,
        .minLod = 0.0f,
        .maxLod = 0.0f,
        .borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    };

    if (vkCreateSampler(device, &nearestInfo, nullptr, &nearestSampler) != VK_SUCCESS) {
        throw std::runtime_error("failed to create nearest sampler!");
    }
}

void VulkanEngine::createUniformBuffers() {
    VkDeviceSize globalBufferSize = sizeof(GlobalBufferObject);

    for (auto& frame : frames) {
        frame.computeBuffer = VulkanBuffer::createMappedBuffer(allocator, sizeof(ComputeBufferObject), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        frame.globalBuffer = VulkanBuffer::createMappedBuffer(
            allocator, globalBufferSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

        // Create per-frame TransformData and DrawData storage buffers
        constexpr uint32_t MAX_DRAWS = MODEL_INSTANCES + 10;

        VkDeviceSize transformBufferSize = sizeof(TransformData) * MAX_DRAWS;
        frame.transformDataBuffer = VulkanBuffer::createMappedBuffer(allocator, transformBufferSize,
                                                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

        VkDeviceSize drawBufferSize = sizeof(DrawData) * MAX_DRAWS;
        frame.drawDataBuffer = VulkanBuffer::createMappedBuffer(allocator, drawBufferSize,
                                                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }
}

void VulkanEngine::createOITResources() {
    oitMaxNodeCount = OIT_NODE_COUNT * swapChainExtent.width * swapChainExtent.height;

    // Create buffers and head image
    oitBuffer = VulkanBuffer::createGpuBuffer(allocator, sizeof(OitBufferObject), VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    oitNodeBuffer = VulkanBuffer::createGpuBuffer(allocator, sizeof(OitNode) * oitMaxNodeCount, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    oitHeadImage = VulkanImage::createGpuImage(allocator, swapChainExtent.width, swapChainExtent.height, VK_FORMAT_R32_UINT, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
    oitOpaqueImage = VulkanImage::createGpuImage(allocator, swapChainExtent.width, swapChainExtent.height, swapChainImageFormat, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    VulkanImage::attachView(device, oitHeadImage, VK_IMAGE_ASPECT_COLOR_BIT);
    VulkanImage::attachView(device, oitOpaqueImage, VK_IMAGE_ASPECT_COLOR_BIT);

    // Upload max node count
    OitBufferObject oitBufferObject{
        .oitNodeCount = 0,
        .oitMaxNodeCount = oitMaxNodeCount,
    };
    VulkanBuffer::uploadToBuffer(allocator, device, commandPool, graphicsQueue, oitBuffer.buffer, &oitBufferObject, sizeof(oitBufferObject));

    // Transition head image layout from UNDEFINED to GENERAL
    VulkanUtils::submitSingleTimeCommands(device, commandPool, graphicsQueue, [&](VkCommandBuffer commandBuffer) {
        VkImageMemoryBarrier2 barrier{
            .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .pNext               = nullptr,
            .srcStageMask        = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            .srcAccessMask       = VK_ACCESS_2_NONE,
            .dstStageMask        = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .dstAccessMask       = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
            .image               = oitHeadImage.image,
            .subresourceRange    = {
                .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel   = 0,
                .levelCount     = 1,
                .baseArrayLayer = 0,
                .layerCount     = 1,
            },
        };
        VkDependencyInfo depInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &barrier,
        };
        vkCmdPipelineBarrier2(commandBuffer, &depInfo);
    });
}

void VulkanEngine::populateUniformBuffers() {
    VulkanUtils::logger()->debug("Populating uniform buffers");

    const glm::vec3 blueDiffuse  = glm::vec3(0.0f, 0.5f, 0.9f);
    const glm::vec3 blueSpecular = glm::vec3(1.0f, 1.0f, 1.0f);
    const glm::vec3 redDiffuse   = glm::vec3(1.0f, 0.149f, 0.149f);
    const glm::vec3 redSpecular  = glm::vec3(1.0f, 1.0f, 1.0f);

    // Material 0: Textured plane (texture indices patched later in initBindlessDescriptors)
    materialRegistry.registerMaterial(MaterialData{
        .albedoTint          = glm::vec4(1.0f),
        .phongDiffuse        = glm::vec4(0.0f),
        .phongSpecular       = glm::vec4(0.0f),
        .shininess           = 16.0f,
        .albedoTextureIndex  = UINT32_MAX,
        .normalTextureIndex  = UINT32_MAX,
        .materialFlags       = MaterialFlags::HAS_ALBEDO_TEXTURE | MaterialFlags::HAS_NORMAL_MAP,
    });

    // Material 1: Blue phong (opaque)
    materialRegistry.registerMaterial(MaterialData{
        .albedoTint          = glm::vec4(0.0f),
        .phongDiffuse        = glm::vec4(blueDiffuse, 1.0f),
        .phongSpecular       = glm::vec4(blueSpecular, 1.0f),
        .shininess           = 32.0f,
        .albedoTextureIndex  = UINT32_MAX,
        .normalTextureIndex  = UINT32_MAX,
        .materialFlags       = MaterialFlags::NONE,
    });

    // Material 2: Red phong (transparent — goes through OIT depth pass)
    materialRegistry.registerMaterial(MaterialData{
        .albedoTint          = glm::vec4(0.0f),
        .phongDiffuse        = glm::vec4(redDiffuse, 0.8f),
        .phongSpecular       = glm::vec4(redSpecular, 0.0f),
        .shininess           = 32.0f,
        .albedoTextureIndex  = UINT32_MAX,
        .normalTextureIndex  = UINT32_MAX,
        .materialFlags       = MaterialFlags::TRANSPARENT,
    });

    // Build scene draw commands
    constexpr float HALF_SPAN = 10.f;

    // Draw 0: textured plane (opaque)
    const glm::mat4 planeMat = glm::scale(
        glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.5f, 0.0f)),
        glm::vec3(5.0f));
    drawList.addCommand({ planeMeshIndex, 0, planeMat });

    // Draws 1 … MODEL_INSTANCES/2: blue models (opaque, material 1)
    for (int i = 0; i < MODEL_INSTANCES / 2; ++i) {
        const glm::mat4 m = glm::translate(glm::mat4(1.0f),
                                           glm::vec3(randFloat(-HALF_SPAN, HALF_SPAN),
                                                     randFloat(-HALF_SPAN, HALF_SPAN),
                                                     randFloat(-HALF_SPAN, HALF_SPAN)));
        drawList.addCommand({ modelMeshIndex, 1, m, DrawFlags::APPLY_DANCE });
    }

    // Draws MODEL_INSTANCES/2+1 … MODEL_INSTANCES: red models (transparent, material 2)
    for (int i = 0; i < MODEL_INSTANCES / 2; ++i) {
        const glm::mat4 m = glm::translate(glm::mat4(1.0f),
                                           glm::vec3(randFloat(-HALF_SPAN, HALF_SPAN),
                                                     randFloat(-HALF_SPAN, HALF_SPAN),
                                                     randFloat(-HALF_SPAN, HALF_SPAN)));
        drawList.addCommand({ modelMeshIndex, 2, m, DrawFlags::APPLY_DANCE });
    }
}

void VulkanEngine::createDescriptorPool() {
    // Pool for global UBO set + font sampler set (one each per frame)
    std::vector<VkDescriptorPoolSize> poolSizes = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT)},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT)},
    };

    VkDescriptorPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT) * 2,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data()
    };

    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
        throw std::runtime_error("failed to create descriptor pool!");
    }
}

void VulkanEngine::initBindlessDescriptors() {
    VulkanUtils::logger()->debug("Initializing bindless descriptors");

    // Register existing textures and patch material 0 with the actual texture indices.
    const uint32_t albedoIndex = textureRegistry.registerTexture(textureAlbedo.view, linearSampler);
    const uint32_t normalIndex = textureRegistry.registerTexture(textureNormal.view, linearSampler);
    materialRegistry.setTextureIndices(0, albedoIndex, normalIndex);

    // Write the per-frame buffer descriptors (bindings 0–3) for each frame set.
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        auto& frame = frames[i];
        TextureRegistry::FrameBuffers fb{
            .globalUniformBuffer = frame.globalBuffer.buffer,
            .materialBuffer      = materialRegistry.getBuffer(),
            .transformBuffer     = frame.transformDataBuffer.buffer,
            .drawBuffer          = frame.drawDataBuffer.buffer,
        };
        textureRegistry.writeFrameDescriptors(device, i, fb);

        // Cache the set handle on FrameData for quick access during recording.
        frame.globalBindlessSet = textureRegistry.getDescriptorSet(i);
    }

    // Flush the texture array writes to all frame sets (binding 4).
    textureRegistry.updateDescriptors(device);
}

void VulkanEngine::createCommandBuffers() {
    for (auto& frame : frames) {
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = commandPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;

        if (vkAllocateCommandBuffers(device, &allocInfo, &frame.commandBuffer) != VK_SUCCESS) {
            throw std::runtime_error("failed to allocate command buffers!");
        }
    }
}

void VulkanEngine::createSyncObjects() {
    renderFinishedSemaphores.resize(swapChainImages.size());

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (size_t i = 0; i < swapChainImages.size(); i++) {
        if (vkCreateSemaphore(device, &semaphoreInfo, nullptr, &renderFinishedSemaphores[i]) != VK_SUCCESS) {
            throw std::runtime_error("failed to create synchronization objects for a frame!");
        }
    }
    for (auto& frame : frames) {
        if (vkCreateSemaphore(device, &semaphoreInfo, nullptr, &frame.imageAvailableSemaphore) != VK_SUCCESS ||
            vkCreateFence(device, &fenceInfo, nullptr, &frame.inFlightFence) != VK_SUCCESS) {
            throw std::runtime_error("failed to create synchronization objects for a frame!");
        }

        // Initialize descriptor allocator with pool ratios for dynamic passes
        std::vector<DescriptorAllocator::PoolSizeRatio> poolRatios = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4.0f},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1.0f},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2.0f},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2.0f}
        };
        frame.descriptorAllocator.init(device, 1024, poolRatios);
    }
}

void VulkanEngine::cleanupSwapChain() {
    VulkanUtils::logger()->debug("Cleaning up Swap Chain...");

    depthImage.destroy(allocator, device);

    deferredPos.destroy(allocator, device);
    deferredNorm.destroy(allocator, device);
    deferredAlbedo.destroy(allocator, device);

    oitBuffer.destroy(allocator);
    oitNodeBuffer.destroy(allocator);
    oitHeadImage.destroy(allocator, device);
    oitOpaqueImage.destroy(allocator, device);

    for (const auto imageView : swapChainImageViews) {
        vkDestroyImageView(device, imageView, nullptr);
    }

    vkDestroySwapchainKHR(device, swapChain, nullptr);
}

void VulkanEngine::recreateSwapChain() {
    VulkanUtils::logger()->debug("Recreating Swap Chain...");

    windowWidth = 0;
    windowHeight = 0;
    glfwGetFramebufferSize(window, &windowWidth, &windowHeight);
    while (windowWidth == 0 || windowHeight == 0) {
        glfwGetFramebufferSize(window, &windowWidth, &windowHeight);
        glfwWaitEvents();
    }

    vkDeviceWaitIdle(device);

    cleanupSwapChain();

    createSwapChain();
    createImageViews();
    createDepthResources();
    createDeferredResources();
    createOITResources();

    onFramebufferResize();
}

bool VulkanEngine::isDeviceSuitable(VkPhysicalDevice device) const {
    QueueFamilyIndices indices = findQueueFamilies(device);

    bool extensionsSupported = checkDeviceExtensionSupport(device);

    bool swapChainAdequate = false;
    if (extensionsSupported) {
        SwapChainSupportDetails swapChainSupport = querySwapChainSupport(device);
        swapChainAdequate = !swapChainSupport.formats.empty() && !swapChainSupport.presentModes.empty();
    } else {
        VulkanUtils::logger()->error("Device does not support required extensions!");
    }

    VkPhysicalDeviceFeatures supportedFeatures;
    vkGetPhysicalDeviceFeatures(device, &supportedFeatures);

    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(device, &properties);
    if (properties.limits.maxPerStageDescriptorSampledImages < 1024) {
        VulkanUtils::logger()->error("Device does not support enough descriptor sampled images!");
        return false;
    }

    VkPhysicalDeviceDescriptorIndexingFeatures indexingFeatures{};
    indexingFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &indexingFeatures;
    vkGetPhysicalDeviceFeatures2(device, &features2);

    if (!indexingFeatures.descriptorBindingPartiallyBound ||
        !indexingFeatures.descriptorBindingSampledImageUpdateAfterBind ||
        !indexingFeatures.runtimeDescriptorArray) {
        VulkanUtils::logger()->error("Device does not support required descriptor features!");
        return false;
    }

    return indices.isComplete() && extensionsSupported && swapChainAdequate && supportedFeatures.samplerAnisotropy;
}

VulkanEngine::QueueFamilyIndices VulkanEngine::findQueueFamilies(VkPhysicalDevice device) const {
    QueueFamilyIndices indices{};

    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, nullptr);

    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, queueFamilies.data());

    int i = 0;
    for (const auto& queueFamily : queueFamilies) {
        if ((queueFamily.queueFlags & VK_QUEUE_GRAPHICS_BIT) && (queueFamily.queueFlags & VK_QUEUE_COMPUTE_BIT) && queueFamily.timestampValidBits > 0) {
            indices.graphicsAndComputeFamily = i;
        }

        VkBool32 presentSupport = false;
        vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface, &presentSupport);

        if (presentSupport) {
            indices.presentFamily = i;
        }

        if (indices.isComplete()) {
            break;
        }

        i++;
    }

    return indices;
}

VulkanEngine::SwapChainSupportDetails VulkanEngine::querySwapChainSupport(VkPhysicalDevice device) const {
    SwapChainSupportDetails details;

    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface, &details.capabilities);

    uint32_t formatCount;
    vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &formatCount, nullptr);

    if (formatCount != 0) {
        details.formats.resize(formatCount);
        vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &formatCount, details.formats.data());
    }

    uint32_t presentModeCount;
    vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &presentModeCount, nullptr);

    if (presentModeCount != 0) {
        details.presentModes.resize(presentModeCount);
        vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &presentModeCount, details.presentModes.data());
    }

    return details;
}

VkSurfaceFormatKHR VulkanEngine::chooseSwapSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& availableFormats) {
    for (const auto& availableFormat : availableFormats) {
        if (availableFormat.format == VK_FORMAT_B8G8R8A8_SRGB && availableFormat.colorSpace ==
            VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            return availableFormat;
        }
    }

    return availableFormats[0];
}

VkPresentModeKHR VulkanEngine::chooseSwapPresentMode(const std::vector<VkPresentModeKHR>& availablePresentModes) {
    // TODO See: https://vulkan-tutorial.com/Drawing_a_triangle/Presentation/Swap_chain#page_Presentation-mode
    /*for (const auto& availablePresentMode : availablePresentModes) {
        if (availablePresentMode == VK_PRESENT_MODE_MAILBOX_KHR) {
            return availablePresentMode;
        }
    }*/

    return VK_PRESENT_MODE_FIFO_KHR;
}

VkExtent2D VulkanEngine::chooseSwapExtent(const VkSurfaceCapabilitiesKHR& capabilities) const {
    if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
        return capabilities.currentExtent;
    }
    else {
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);

        VkExtent2D actualExtent = {
            static_cast<uint32_t>(width),
            static_cast<uint32_t>(height)
        };

        actualExtent.width = std::clamp(actualExtent.width, capabilities.minImageExtent.width,
                                        capabilities.maxImageExtent.width);
        actualExtent.height = std::clamp(actualExtent.height, capabilities.minImageExtent.height,
                                         capabilities.maxImageExtent.height);

        return actualExtent;
    }
}

VkFormat VulkanEngine::findSupportedFormat(const std::vector<VkFormat>& candidates, const VkImageTiling tiling,
                                           const VkFormatFeatureFlags features) const {
    for (const VkFormat format : candidates) {
        VkFormatProperties props;
        vkGetPhysicalDeviceFormatProperties(physicalDevice, format, &props);

        if (tiling == VK_IMAGE_TILING_LINEAR && (props.linearTilingFeatures & features) == features) {
            return format;
        }
        else if (tiling == VK_IMAGE_TILING_OPTIMAL && (props.optimalTilingFeatures & features) == features) {
            return format;
        }
    }

    throw std::runtime_error("failed to find supported format!");
}

VkFormat VulkanEngine::findDepthFormat() const {
    return findSupportedFormat(
        {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT},
        VK_IMAGE_TILING_OPTIMAL,
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
    );
}

bool VulkanEngine::hasStencilComponent(const VkFormat format) {
    return format == VK_FORMAT_D32_SFLOAT_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT;
}

AllocatedImage VulkanEngine::createTextureImage(const std::string& filename, VkFormat format) const {
    int texWidth, texHeight, texChannels;

    VulkanUtils::logger()->debug("Loading image at {}", filename);

    stbi_uc* pixels = stbi_load(filename.c_str(), &texWidth, &texHeight, &texChannels, STBI_rgb_alpha);
    VkDeviceSize imageSize = texWidth * texHeight * 4;

    if (!pixels) {
        throw std::runtime_error("failed to load texture image!");
    }

    VulkanUtils::logger()->debug("Loaded {}x{} image with {} channels", texWidth, texHeight, texChannels);

    AllocatedImage img = VulkanImage::createGpuImage(
        allocator,
        static_cast<uint32_t>(texWidth),
        static_cast<uint32_t>(texHeight),
        format,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    VulkanImage::uploadPixels(allocator, device, commandPool, graphicsQueue,
                              img.image, static_cast<uint32_t>(texWidth), static_cast<uint32_t>(texHeight),
                              pixels, imageSize);
    stbi_image_free(pixels);

    return img;
}

VkImageView VulkanEngine::createImageView(VkImage image, VkFormat format, VkImageAspectFlags aspectFlags) const {
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
    viewInfo.subresourceRange.aspectMask = aspectFlags;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    VkImageView imageView;
    if (vkCreateImageView(device, &viewInfo, nullptr, &imageView) != VK_SUCCESS) {
        throw std::runtime_error("failed to create image view!");
    }

    return imageView;
}

VulkanEngine::FrameData& VulkanEngine::getCurrentFrame() {
    return frames[frameNumber % MAX_FRAMES_IN_FLIGHT];
}

void VulkanEngine::recordCommandBuffer(const uint32_t imageIndex) {
    const auto& currentFrame = getCurrentFrame();

    VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr // Optional
    };
    if (vkBeginCommandBuffer(currentFrame.commandBuffer, &beginInfo) != VK_SUCCESS) {
        throw std::runtime_error("failed to begin recording command buffer!");
    }

    // Reset the query pool
    vkCmdResetQueryPool(currentFrame.commandBuffer, queryPool, currentFrame.frameIndex * 2, 2);

    // Write rendering start time
    vkCmdWriteTimestamp(currentFrame.commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool,
    currentFrame.frameIndex * 2);

    //***************************************************************************
    // Compute dance effect
    if (dancing) {
        //***************************************************************************
        // Compute commands

        vkCmdBindPipeline(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline);
        vkCmdBindDescriptorSets(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipelineLayout, 0, 1, &currentFrame.computeDescriptorSet, 0, nullptr);

        uint32_t drawCommandCount = drawList.getOpaqueCommands().size() + drawList.getTransparentCommands().size();
        uint32_t dispatchGroupCount = static_cast<uint32_t>(ceil(static_cast<float>(drawCommandCount) / 256));

        vkCmdDispatch(currentFrame.commandBuffer, dispatchGroupCount, 1, 1);

        //***************************************************************************
        // Compute-Draw barrier
        {
            VkMemoryBarrier2 memoryBarrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            };
            VkDependencyInfo depInfo{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .memoryBarrierCount = 1,
                .pMemoryBarriers = &memoryBarrier,
            };
            vkCmdPipelineBarrier2(currentFrame.commandBuffer, &depInfo);
        }
    }

    //***************************************************************************
    // Draw commands

    switch (renderingSystem) {
    case RenderingSystem::Normal:
        recordNormalDraw(imageIndex);
        break;
    case RenderingSystem::Deferred:
        recordDeferredDraw(imageIndex);
        break;
    case RenderingSystem::Oit:
        recordOITDraw(imageIndex);
        break;
    default:
        VulkanUtils::logger()->error("Unknown rendering system: {}", static_cast<int>(renderingSystem));
        break;
    }

    // TODO: Do we need a barrier
    recordUIDraw(imageIndex);

    //***************************************************************************
    // Render image attachment transition

    // Transition swapchain image: COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR
    VkImageMemoryBarrier2 presentBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask     = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .srcAccessMask    = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        .dstStageMask     = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
        .dstAccessMask    = VK_ACCESS_2_NONE,
        .oldLayout        = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .newLayout        = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        .image            = swapChainImages[imageIndex],
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    VkDependencyInfo depInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &presentBarrier,
    };
    vkCmdPipelineBarrier2(currentFrame.commandBuffer, &depInfo);

    // Write rendering end time
    vkCmdWriteTimestamp(currentFrame.commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool,
                        currentFrame.frameIndex * 2 + 1);

    if (vkEndCommandBuffer(currentFrame.commandBuffer) != VK_SUCCESS) {
        throw std::runtime_error("failed to record command buffer!");
    }
}

void VulkanEngine::issueDrawGroups(VkCommandBuffer cmd, VkPipelineLayout layout,
                                   const std::vector<DrawGroup>& groups) {
    VkBuffer megaVtxBuf = meshRegistry.getMegaVertexBuffer();
    for (const auto& group : groups) {
        const auto& alloc = meshRegistry.getMesh(group.meshIndex);
        VkDeviceSize byteOffset = alloc.vertexOffset * sizeof(Mesh::Vertex);
        vkCmdBindVertexBuffers(cmd, 0, 1, &megaVtxBuf, &byteOffset);
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(uint32_t), &group.drawDataOffset);
        vkCmdDrawIndexed(cmd, alloc.indexCount, group.count, alloc.firstIndex, 0, 0);
        stats.triangleCount += (alloc.indexCount / 3) * group.count;
        stats.drawCallCount++;
    }
}

void VulkanEngine::recordNormalDraw(const uint32_t imageIndex) {
    const auto& currentFrame = getCurrentFrame();

    //***************************************************************************
    // Render image attachment transition

    // Transition swapchain image:  UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL
    // Transition depth image:      UNDEFINED -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    std::array<VkImageMemoryBarrier2, 2> imageBarriers = {
        {
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .pNext = nullptr,
                .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .srcAccessMask = VK_ACCESS_2_NONE,
                .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .image = swapChainImages[imageIndex],
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .pNext = nullptr,
                .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .srcAccessMask = VK_ACCESS_2_NONE,
                .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
                .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                .image = depthImage.image,
                .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
            }
        }
    };
    VkDependencyInfo depInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = static_cast<uint32_t>(imageBarriers.size()),
        .pImageMemoryBarriers = imageBarriers.data()
    };
    vkCmdPipelineBarrier2(currentFrame.commandBuffer, &depInfo);

    //***************************************************************************
    // Render info - attachments, viewport, scissor, etc.

    VkRenderingAttachmentInfo colorAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = swapChainImageViews[imageIndex],
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.color = {{0.2f, 0.2f, 0.2f, 1.0f}}},
    };
    VkRenderingAttachmentInfo depthAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = depthImage.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .clearValue = {.depthStencil = {1.0f, 0}},
    };
    VkRenderingInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, swapChainExtent},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &colorAttachment,
        .pDepthAttachment = &depthAttachment,
    };
    vkCmdBeginRendering(currentFrame.commandBuffer, &renderingInfo);

    VkViewport viewport{
        .x = 0.0f,
        .y = 0.0f,
        .width = static_cast<float>(swapChainExtent.width),
        .height = static_cast<float>(swapChainExtent.height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f
    };
    vkCmdSetViewport(currentFrame.commandBuffer, 0, 1, &viewport);

    VkRect2D scissor{
        .offset = {0, 0},
        .extent = swapChainExtent
    };
    vkCmdSetScissor(currentFrame.commandBuffer, 0, 1, &scissor);

    // Bind the mega index buffer once; vertex buffers are bound per pipeline switch.
    VkBuffer megaIdxBuf = meshRegistry.getMegaIndexBuffer();
    vkCmdBindIndexBuffer(currentFrame.commandBuffer, megaIdxBuf, 0, VK_INDEX_TYPE_UINT32);

    vkCmdBindPipeline(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, forwardPipeline);
    vkCmdBindDescriptorSets(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, forwardPipelineLayout,
                            0, 1, &currentFrame.globalBindlessSet, 0, nullptr);

    issueDrawGroups(currentFrame.commandBuffer, forwardPipelineLayout, currentFrame.opaqueDrawGroups);
    issueDrawGroups(currentFrame.commandBuffer, forwardPipelineLayout, currentFrame.transparentDrawGroups);

    vkCmdEndRendering(currentFrame.commandBuffer);
}

void VulkanEngine::recordDeferredDraw(uint32_t imageIndex) {
    auto& currentFrame = getCurrentFrame();

    //***************************************************************************
    // Geometry buffer image attachment transition
    {
        // Transition position image: UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL
        // Transition normal image:   UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL
        // Transition albedo image:   UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL
        // Transition depth image:    UNDEFINED -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        std::array<VkImageMemoryBarrier2, 4> imageBarriers = {
            {
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    .srcAccessMask = VK_ACCESS_2_NONE,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                    .image = deferredPos.image,
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                },
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    .srcAccessMask = VK_ACCESS_2_NONE,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                    .image = deferredNorm.image,
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                },
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    .srcAccessMask = VK_ACCESS_2_NONE,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                    .image = deferredAlbedo.image,
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                },
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    .srcAccessMask = VK_ACCESS_2_NONE,
                    .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                    .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                    .image = depthImage.image,
                    .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
                }
            }
        };
        VkDependencyInfo depInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = static_cast<uint32_t>(imageBarriers.size()),
            .pImageMemoryBarriers = imageBarriers.data()
        };
        vkCmdPipelineBarrier2(currentFrame.commandBuffer, &depInfo);
    }

    //***************************************************************************
    // Geometry pass
    {
        std::array<VkRenderingAttachmentInfo, 3> colorAttachments = {
            {
                {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR,
                    .imageView = deferredPos.view,
                    .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .clearValue = {.color = {{0.0f, 0.0f, 0.0f, 0.0f}}},
                },
                {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR,
                    .imageView = deferredNorm.view,
                    .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .clearValue = {.color = {{0.0f, 0.0f, 0.0f, 0.0f}}},
                },
                {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR,
                    .imageView = deferredAlbedo.view,
                    .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .clearValue = {.color = {{0.2f, 0.2f, 0.2f, 0.0f}}},
                },
            }
        };

        VkRenderingAttachmentInfo depthAttachment{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR,
            .imageView = depthImage.view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            // We want to keep the depth after :)
            // So, don't use VK_ATTACHMENT_STORE_OP_DONT_CARE
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {.depthStencil = {1.0f, 0}},
        };

        VkRenderingInfo renderingInfo{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, swapChainExtent},
            .layerCount = 1,
            .colorAttachmentCount = static_cast<uint32_t>(colorAttachments.size()),
            .pColorAttachments = colorAttachments.data(),
            .pDepthAttachment = &depthAttachment,
        };
        vkCmdBeginRendering(currentFrame.commandBuffer, &renderingInfo);

        VkViewport viewport{
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(swapChainExtent.width),
            .height = static_cast<float>(swapChainExtent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f
        };
        vkCmdSetViewport(currentFrame.commandBuffer, 0, 1, &viewport);

        VkRect2D scissor{
            .offset = {0, 0},
            .extent = swapChainExtent
        };
        vkCmdSetScissor(currentFrame.commandBuffer, 0, 1, &scissor);

        // Bind the mega index buffer once; vertex buffers are bound per pipeline switch.
        VkBuffer megaIdxBuf = meshRegistry.getMegaIndexBuffer();
        vkCmdBindIndexBuffer(currentFrame.commandBuffer, megaIdxBuf, 0, VK_INDEX_TYPE_UINT32);

        vkCmdBindPipeline(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, geometryPipeline);
        vkCmdBindDescriptorSets(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, geometryPipelineLayout,
                                 0, 1, &currentFrame.globalBindlessSet, 0, nullptr);
        issueDrawGroups(currentFrame.commandBuffer, geometryPipelineLayout, currentFrame.opaqueDrawGroups);
        issueDrawGroups(currentFrame.commandBuffer, geometryPipelineLayout, currentFrame.transparentDrawGroups);

        vkCmdEndRendering(currentFrame.commandBuffer);
    }

    //***************************************************************************
    // Geometry buffer and swapchain image transition
    {
        // Transition swapchain image: UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL
        // Transition position image: COLOR_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL
        // Transition normal image:   COLOR_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL
        // Transition albedo image:   COLOR_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL
        // Transition depth image:    DEPTH_STENCIL_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL
        std::array<VkImageMemoryBarrier2, 5> imageBarriers = {
            {
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    .srcAccessMask = VK_ACCESS_2_NONE,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                    .image = swapChainImages[imageIndex],
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                },
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                    .newLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
                    .image = deferredPos.image,
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                },
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                    .newLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
                    .image = deferredNorm.image,
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                },
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                    .newLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
                    .image = deferredAlbedo.image,
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                },
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                    .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                    .newLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
                    .image = depthImage.image,
                    .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
                }
            }
        };
        VkDependencyInfo depInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = static_cast<uint32_t>(imageBarriers.size()),
            .pImageMemoryBarriers = imageBarriers.data()
        };
        vkCmdPipelineBarrier2(currentFrame.commandBuffer, &depInfo);
    }

    //***************************************************************************
    // Lighting pass
    {
        VkRenderingAttachmentInfo colorAttachment{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = swapChainImageViews[imageIndex],
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {.color = {{0.2f, 0.2f, 0.2f, 1.0f}}},
        };

        VkRenderingInfo renderingInfo{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, swapChainExtent},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &colorAttachment,
        };
        vkCmdBeginRendering(currentFrame.commandBuffer, &renderingInfo);

        VkViewport viewport{
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(swapChainExtent.width),
            .height = static_cast<float>(swapChainExtent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f
        };
        vkCmdSetViewport(currentFrame.commandBuffer, 0, 1, &viewport);

        VkRect2D scissor{
            .offset = {0, 0},
            .extent = swapChainExtent
        };
        vkCmdSetScissor(currentFrame.commandBuffer, 0, 1, &scissor);

        vkCmdBindPipeline(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, lightingPipeline);

        std::array<VkDescriptorSet, 2> sets = {
            currentFrame.globalDescriptorSet,
            currentFrame.lightingDescriptorSet,
        };
        vkCmdBindDescriptorSets(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, lightingPipelineLayout, 0, static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);

        vkCmdDraw(currentFrame.commandBuffer, 3, 1, 0, 0);

        vkCmdEndRendering(currentFrame.commandBuffer);
    }
}

void VulkanEngine::recordOITDraw(uint32_t imageIndex) {
    const auto& currentFrame = getCurrentFrame();

    //***************************************************************************
    // Render image attachment transition

    // Transition opaque image: UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL
    // Transition depth image:  UNDEFINED -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    std::array<VkImageMemoryBarrier2, 2> imageBarriers = {
        {
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .pNext = nullptr,
                .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .srcAccessMask = VK_ACCESS_2_NONE,
                .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .image = oitOpaqueImage.image,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .pNext = nullptr,
                .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .srcAccessMask = VK_ACCESS_2_NONE,
                .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
                .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                .image = depthImage.image,
                .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
            }
        }
    };
    VkDependencyInfo depInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = static_cast<uint32_t>(imageBarriers.size()),
        .pImageMemoryBarriers = imageBarriers.data()
    };
    vkCmdPipelineBarrier2(currentFrame.commandBuffer, &depInfo);

    //***************************************************************************
    // Forward opaque pass
    {
        VkRenderingAttachmentInfo colorAttachment{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = oitOpaqueImage.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {.color = {{0.2f, 0.2f, 0.2f, 1.0f}}},
        };
        VkRenderingAttachmentInfo depthAttachment{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = depthImage.view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {.depthStencil = {1.0f, 0}},
        };
        VkRenderingInfo renderingInfo{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, swapChainExtent},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &colorAttachment,
            .pDepthAttachment = &depthAttachment,
        };
        vkCmdBeginRendering(currentFrame.commandBuffer, &renderingInfo);

        VkViewport viewport{
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(swapChainExtent.width),
            .height = static_cast<float>(swapChainExtent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f
        };
        vkCmdSetViewport(currentFrame.commandBuffer, 0, 1, &viewport);

        VkRect2D scissor{
            .offset = {0, 0},
            .extent = swapChainExtent
        };
        vkCmdSetScissor(currentFrame.commandBuffer, 0, 1, &scissor);

        // Bind the mega index buffer once; vertex buffers are bound per-group inside issueDrawGroups.
        VkBuffer megaIdxBuf = meshRegistry.getMegaIndexBuffer();
        vkCmdBindIndexBuffer(currentFrame.commandBuffer, megaIdxBuf, 0, VK_INDEX_TYPE_UINT32);

        vkCmdBindPipeline(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, forwardPipeline);
        vkCmdBindDescriptorSets(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, forwardPipelineLayout,
                                0, 1, &currentFrame.globalBindlessSet, 0, nullptr);
        issueDrawGroups(currentFrame.commandBuffer, forwardPipelineLayout, currentFrame.opaqueDrawGroups);

        vkCmdEndRendering(currentFrame.commandBuffer);
    }

    //***************************************************************************
    // Prepare OIT buffer and head image

    vkCmdFillBuffer(currentFrame.commandBuffer, oitBuffer.buffer, 0, sizeof(uint32_t), 0);

    VkClearColorValue clearColor{
        .uint32 = {0xffffffff}
    };
    VkImageSubresourceRange subresourceRange{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1
    };
    vkCmdClearColorImage(currentFrame.commandBuffer, oitHeadImage.image, VK_IMAGE_LAYOUT_GENERAL, &clearColor, 1, &subresourceRange);

    //***************************************************************************
    // Transition depth image
    {
        // Transition depth image:  DEPTH_STENCIL_ATTACHMENT_OPTIMAL -> DEPTH_READ_ONLY_OPTIMAL
        VkImageMemoryBarrier2 imageBarrier {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .pNext = nullptr,
            .srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
            .image = depthImage.image,
            .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
        };
        VkDependencyInfo depInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &imageBarrier
        };
        vkCmdPipelineBarrier2(currentFrame.commandBuffer, &depInfo);
    }

    //***************************************************************************
    // Transparent depth pass
    {
        VkRenderingAttachmentInfo depthAttachment{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = depthImage.view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
        };
        VkRenderingInfo renderingInfo{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, swapChainExtent},
            .layerCount = 1,
            .colorAttachmentCount = 0,
            .pDepthAttachment = &depthAttachment,
        };
        vkCmdBeginRendering(currentFrame.commandBuffer, &renderingInfo);

        VkViewport viewport{
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(swapChainExtent.width),
            .height = static_cast<float>(swapChainExtent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f
        };
        vkCmdSetViewport(currentFrame.commandBuffer, 0, 1, &viewport);

        VkRect2D scissor{
            .offset = {0, 0},
            .extent = swapChainExtent
        };
        vkCmdSetScissor(currentFrame.commandBuffer, 0, 1, &scissor);

        VkBuffer megaIdxBuf = meshRegistry.getMegaIndexBuffer();
        vkCmdBindIndexBuffer(currentFrame.commandBuffer, megaIdxBuf, 0, VK_INDEX_TYPE_UINT32);

        vkCmdBindPipeline(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, depthPipeline);

        std::array<VkDescriptorSet, 2> sets = {
            currentFrame.globalBindlessSet,
            currentFrame.depthDescriptorSet,
        };
        vkCmdBindDescriptorSets(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, depthPipelineLayout, 0, sets.size(), sets.data(), 0, nullptr);

        issueDrawGroups(currentFrame.commandBuffer, depthPipelineLayout, currentFrame.transparentDrawGroups);

        vkCmdEndRendering(currentFrame.commandBuffer);
    }

    //***************************************************************************
    // Forward, Depth - Color Pass Barrier
    {
        // Transition swapchain image:  UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL
        // Transition opaque image:     COLOR_ATTACHMENT_OPTIMAL -> VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL
        std::array<VkImageMemoryBarrier2, 2> imageBarriers = {
            {
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    .srcAccessMask = VK_ACCESS_2_NONE,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    .image = swapChainImages[imageIndex],
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                },
                {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    .newLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
                    .image = oitOpaqueImage.image,
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                }
            }
        };
        VkDependencyInfo depInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = static_cast<uint32_t>(imageBarriers.size()),
            .pImageMemoryBarriers = imageBarriers.data()
        };
        vkCmdPipelineBarrier2(currentFrame.commandBuffer, &depInfo);
    }

    //***************************************************************************
    // Transparent color pass
    {
        VkRenderingAttachmentInfo colorAttachment{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = swapChainImageViews[imageIndex],
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        };
        VkRenderingInfo renderingInfo{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, swapChainExtent},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &colorAttachment,
        };
        vkCmdBeginRendering(currentFrame.commandBuffer, &renderingInfo);

        VkViewport viewport{
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(swapChainExtent.width),
            .height = static_cast<float>(swapChainExtent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f
        };
        vkCmdSetViewport(currentFrame.commandBuffer, 0, 1, &viewport);

        VkRect2D scissor{
            .offset = {0, 0},
            .extent = swapChainExtent
        };
        vkCmdSetScissor(currentFrame.commandBuffer, 0, 1, &scissor);

        vkCmdBindPipeline(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, colorPipeline);
        vkCmdBindDescriptorSets(currentFrame.commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, colorPipelineLayout, 0, 1, &currentFrame.colorDescriptorSet, 0, nullptr);

        vkCmdDraw(currentFrame.commandBuffer, 3, 1, 0, 0);

        vkCmdEndRendering(currentFrame.commandBuffer);
    }
}

void VulkanEngine::recordUIDraw(uint32_t imageIndex) {
    auto& currentFrame = getCurrentFrame();

    //***************************************************************************
    // Render info - attachments, viewport, scissor, etc.

    VkRenderingAttachmentInfo colorAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = swapChainImageViews[imageIndex],
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
    };

    VkRenderingInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, swapChainExtent},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &colorAttachment,
    };
    vkCmdBeginRendering(currentFrame.commandBuffer, &renderingInfo);

    VkViewport viewport{
        .x = 0.0f,
        .y = 0.0f,
        .width = static_cast<float>(swapChainExtent.width),
        .height = static_cast<float>(swapChainExtent.height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f
    };
    vkCmdSetViewport(currentFrame.commandBuffer, 0, 1, &viewport);

    VkRect2D scissor{
        .offset = {0, 0},
        .extent = swapChainExtent
    };
    vkCmdSetScissor(currentFrame.commandBuffer, 0, 1, &scissor);

    //***************************************************************************
    // Font Pipeline

    fontRenderer.recordDrawCommands(currentFrame.commandBuffer,
                                    currentFrame.globalDescriptorSet,
                                    currentFrame.fontDescriptorSet);

    vkCmdEndRendering(currentFrame.commandBuffer);
}

void VulkanEngine::fetchRenderTimeResult() {
    // The first set of frames won't have any previous results
    if (frameNumber < MAX_FRAMES_IN_FLIGHT) [[unlikely]] {
        return;
    }

    const auto& currentFrame = getCurrentFrame();
    uint64_t timestamps[2];

    VkResult result = vkGetQueryPoolResults(
        device,
        queryPool,
        currentFrame.frameIndex * 2,
        2,
        sizeof(uint64_t) * 2,
        timestamps,
        sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT
    );

    if (result == VK_NOT_READY) {
        VulkanUtils::logger()->debug("Query result not ready yet!");
        return;
    }
    if (result == VK_SUCCESS) {
        stats.frameTimeGPU.sample(
            (timestamps[1] - timestamps[0]) * physicalDeviceProperties.limits.timestampPeriod * NS_TO_MS);
    }
    else {
        throw std::runtime_error("Failed to receive query results!");
    }
}

void VulkanEngine::setupScene() {
    camera = new ArcBallCamera();
    camera->setRadius(25.0f);
    camera->setLookAtPoint(glm::vec3(0.0f));
    camera->setTheta(glm::pi<float>());
    camera->setPhi(glm::pi<float>() / 1.5f);
    camera->recomputeOrientation();
}

bool VulkanEngine::checkDeviceExtensionSupport(VkPhysicalDevice device) {
    uint32_t extensionCount;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, nullptr);

    std::vector<VkExtensionProperties> availableExtensions(extensionCount);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, availableExtensions.data());

    std::set<std::string> requiredExtensions(deviceExtensions.begin(), deviceExtensions.end());

    for (const auto& extension : availableExtensions) {
        requiredExtensions.erase(extension.extensionName);
    }

    return requiredExtensions.empty();
}

void VulkanEngine::mainLoop() {
    while (!glfwWindowShouldClose(window)) {
        const double start = glfwGetTime();

        glfwPollEvents();
        drawFrame();

        const double end = glfwGetTime();
        const double elapsed = (end - start) * 1000.0;

        stats.frameTimeCPU.sample(elapsed);
    }

    vkDeviceWaitIdle(device);
}

void VulkanEngine::drawFrame() {
    auto& currentFrame = getCurrentFrame();
    vkWaitForFences(device, 1, &currentFrame.inFlightFence, VK_TRUE, UINT64_MAX);

    // Clear descriptor allocator pools after fence signals (previous frame GPU work is done)
    currentFrame.descriptorAllocator.clearPools(device);

    uint32_t imageIndex;
    VkResult result = vkAcquireNextImageKHR(device, swapChain, UINT64_MAX, currentFrame.imageAvailableSemaphore,
                                            VK_NULL_HANDLE, &imageIndex);

    if (result == VK_ERROR_OUT_OF_DATE_KHR) {
        recreateSwapChain();
        return;
    }
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
        throw std::runtime_error("failed to acquire swap chain image!");
    }

    // Write descriptor sets for this frame
    currentFrame.computeDescriptorSet = currentFrame.descriptorAllocator.allocate(device, computeDescriptorSetLayout);
    currentFrame.globalDescriptorSet = currentFrame.descriptorAllocator.allocate(device, globalDescriptorSetLayout);
    currentFrame.fontDescriptorSet = currentFrame.descriptorAllocator.allocate(
        device, fontRenderer.getDescriptorSetLayout());
    currentFrame.lightingDescriptorSet = currentFrame.descriptorAllocator.allocate(device, lightingDescriptorSetLayout);
    currentFrame.depthDescriptorSet = currentFrame.descriptorAllocator.allocate(device, depthDescriptorSetLayout);
    currentFrame.colorDescriptorSet = currentFrame.descriptorAllocator.allocate(device, colorDescriptorSetLayout);

    DescriptorWriter writer{};

    writer
        .writeBuffer(0, currentFrame.computeBuffer, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
        .writeBuffer(1, currentFrame.transformDataBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .writeBuffer(2, currentFrame.drawDataBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .updateSet(device, currentFrame.computeDescriptorSet);

    writer.clear();

    writer
        .writeBuffer(0, currentFrame.globalBuffer, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
        .updateSet(device, currentFrame.globalDescriptorSet);

    writer.clear();

    writer
        .writeImage(0, fontRenderer.getAtlas(), linearSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
        .updateSet(device, currentFrame.fontDescriptorSet);

    writer.clear();

    writer
        .writeImage(0, deferredPos, nearestSampler, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
        .writeImage(1, deferredNorm, nearestSampler, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
        .writeImage(2, deferredAlbedo, nearestSampler, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
        .writeImage(3, depthImage, nearestSampler, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
        .updateSet(device, currentFrame.lightingDescriptorSet);

    writer.clear();

    writer
        .writeBuffer(0, oitBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .writeImage(1, oitHeadImage, nearestSampler, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
        .writeBuffer(2, oitNodeBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .updateSet(device, currentFrame.depthDescriptorSet);

    writer.clear();

    writer
        .writeImage(0, oitHeadImage, nearestSampler, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
        .writeBuffer(1, oitNodeBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        .writeImage(2, oitOpaqueImage, nearestSampler, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
        .updateSet(device, currentFrame.colorDescriptorSet);

    fetchRenderTimeResult();

    // Only reset the fence if we are submitting work
    vkResetFences(device, 1, &currentFrame.inFlightFence);

    stats.drawCallCount = 0;
    stats.triangleCount = 0;

    vkResetCommandBuffer(currentFrame.commandBuffer, /*VkCommandBufferResetFlagBits*/ 0);
    recordCommandBuffer(imageIndex);

    fontRenderer.clearText();
    fontRenderer.addText(fmt::format("Rendering System (dancing): {} ({})", SYSTEM_MAP[(int)renderingSystem], dancing ? "ON" : "OFF"), {0, 16},
                         {0.0f, 0.0f, 0.0f, 1.0f}, 0.5f);
    fontRenderer.addText(fmt::format("GPU time: {:.3g}ms", stats.frameTimeGPU.average()), {0, 32},
                         {0.0f, 0.0f, 0.0f, 1.0f}, 0.5f);
    fontRenderer.addText(fmt::format("CPU time: {:.3g}ms", stats.frameTimeCPU.average()), {0, 48},
                         {0.0f, 0.0f, 0.0f, 1.0f}, 0.5f);
    fontRenderer.addText(fmt::format("Triangles: {}", stats.triangleCount), {0, 64}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.5f);
    fontRenderer.addText(fmt::format("Draw calls: {}", stats.drawCallCount), {0, 80}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.5f);
    fontRenderer.uploadText();

    updateUniformBuffer();

    VkSemaphore waitSemaphores[] = {currentFrame.imageAvailableSemaphore};
    VkPipelineStageFlags waitStages[] = {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT};
    VkSemaphore signalSemaphores[] = {renderFinishedSemaphores[imageIndex]};

    VkSubmitInfo submitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = waitSemaphores,
        .pWaitDstStageMask = waitStages,
        .commandBufferCount = 1,
        .pCommandBuffers = &currentFrame.commandBuffer,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = signalSemaphores,
    };

    if (vkQueueSubmit(graphicsQueue, 1, &submitInfo, currentFrame.inFlightFence) != VK_SUCCESS) {
        throw std::runtime_error("failed to submit draw command buffer!");
    }

    VkSwapchainKHR swapChains[] = {swapChain};

    VkPresentInfoKHR presentInfo{
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = signalSemaphores,
        .swapchainCount = 1,
        .pSwapchains = swapChains,
        .pImageIndices = &imageIndex
    };

    result = vkQueuePresentKHR(presentQueue, &presentInfo);

    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR || framebufferResized) {
        framebufferResized = false;
        recreateSwapChain();
    }
    else if (result != VK_SUCCESS) {
        throw std::runtime_error("failed to present swap chain image!");
    }

    frameNumber++;
}

void VulkanEngine::updateUniformBuffer() {
    auto& currentFrame = getCurrentFrame();

    ComputeBufferObject computeUbo{
        .time = static_cast<float>(glfwGetTime()),
        .drawCount = static_cast<uint32_t>(drawList.getOpaqueCommands().size() + drawList.getTransparentCommands().size())
    };
    memcpy(currentFrame.computeBuffer.mapped, &computeUbo, sizeof(ComputeBufferObject));

    GlobalBufferObject globalUbo{
        .screenProj = glm::ortho(0.0f, static_cast<float>(windowWidth), 0.0f, static_cast<float>(windowHeight)),
        .view = camera->getViewMatrix(),
        .proj = camera->getProjectionMatrix(),
        .camera = camera->getPosition(),
        .lightDir = glm::vec3(-1.0f),
        .lightColor = glm::vec3(0.5f)
    };
    memcpy(currentFrame.globalBuffer.mapped, &globalUbo, sizeof(globalUbo));

    /* TODO:
     * This should not be rewritten every frame. Realistically this should
     * be uploaded on start and then modified by the compute shader. These
     * buffer should also be device local and not mapped.
     */
    const auto opaqueCmd      = drawList.getOpaqueCommands();
    const auto transparentCmd = drawList.getTransparentCommands();

    auto* transforms = static_cast<TransformData*>(currentFrame.transformDataBuffer.mapped);
    auto* draws      = static_cast<DrawData*>(currentFrame.drawDataBuffer.mapped);

    currentFrame.opaqueDrawGroups = DrawList::populate(
        opaqueCmd, meshRegistry, transforms, draws, 0);
    currentFrame.transparentDrawGroups = DrawList::populate(
        transparentCmd, meshRegistry, transforms, draws,
        static_cast<uint32_t>(opaqueCmd.size()));
}

void VulkanEngine::cleanup() {
    VulkanUtils::logger()->info("Cleaning up...");

    cleanupSwapChain();

    vkDestroyPipeline(device, colorPipeline, nullptr);
    vkDestroyPipelineLayout(device, colorPipelineLayout, nullptr);

    vkDestroyPipeline(device, depthPipeline, nullptr);
    vkDestroyPipelineLayout(device, depthPipelineLayout, nullptr);

    vkDestroyPipeline(device, lightingPipeline, nullptr);
    vkDestroyPipelineLayout(device, lightingPipelineLayout, nullptr);

    vkDestroyPipeline(device, geometryPipeline, nullptr);
    vkDestroyPipelineLayout(device, geometryPipelineLayout, nullptr);

    vkDestroyPipeline(device, forwardPipeline, nullptr);
    vkDestroyPipelineLayout(device, forwardPipelineLayout, nullptr);

    vkDestroyPipeline(device, computePipeline, nullptr);
    vkDestroyPipelineLayout(device, computePipelineLayout, nullptr);

    for (auto& frame : frames) {
        frame.computeBuffer.destroy(allocator);
        frame.globalBuffer.destroy(allocator);
        frame.transformDataBuffer.destroy(allocator);
        frame.drawDataBuffer.destroy(allocator);

        // Cleanup descriptor allocator pools
        frame.descriptorAllocator.destroyPools(device);
    }

    materialRegistry.destroy(allocator);

    // Destroy bindless registry (layout, pool, and per-frame sets)
    textureRegistry.destroy(device);

    vkDestroyDescriptorPool(device, descriptorPool, nullptr);

    vkDestroyDescriptorSetLayout(device, colorDescriptorSetLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, depthDescriptorSetLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, lightingDescriptorSetLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, globalDescriptorSetLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, computeDescriptorSetLayout, nullptr);

    // Destroy font renderer (pipeline, atlas, text buffers)
    fontRenderer.destroy();

    // Cleanup samplers
    vkDestroySampler(device, nearestSampler, nullptr);
    vkDestroySampler(device, linearSampler, nullptr);

    textureNormal.destroy(allocator, device);
    textureAlbedo.destroy(allocator, device);

    // Destroy megabuffers
    meshRegistry.destroy(device, allocator);

    for (size_t i = 0; i < swapChainImages.size(); i++) {
        vkDestroySemaphore(device, renderFinishedSemaphores[i], nullptr);
    }
    for (const auto& frame : frames) {
        vkDestroySemaphore(device, frame.imageAvailableSemaphore, nullptr);
        vkDestroyFence(device, frame.inFlightFence, nullptr);
    }

    vkDestroyQueryPool(device, queryPool, nullptr);

    vkDestroyCommandPool(device, commandPool, nullptr);

    vmaDestroyAllocator(allocator);

    vkDestroyDevice(device, nullptr);

    if (enableValidationLayers) {
        DestroyDebugUtilsMessengerEXT(instance, debugMessenger, nullptr);
    }

    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    glfwDestroyWindow(window);

    glfwTerminate();
}

void VulkanEngine::handleKeyEvent(const int key, const int action) {
    if (key != GLFW_KEY_UNKNOWN)
        keys[key] = action == GLFW_PRESS || action == GLFW_REPEAT;

    if (action == GLFW_PRESS) {
        switch (key) {
        case GLFW_KEY_Q:
        case GLFW_KEY_ESCAPE:
            glfwSetWindowShouldClose(window, GLFW_TRUE);
            break;

        case GLFW_KEY_1:
            renderingSystem = RenderingSystem::Normal;
            VulkanUtils::logger()->info("Rendering system set to: {}", SYSTEM_MAP[(int)renderingSystem]);
            break;
        case GLFW_KEY_2:
            renderingSystem = RenderingSystem::Deferred;
            VulkanUtils::logger()->info("Rendering system set to: {}", SYSTEM_MAP[(int)renderingSystem]);
            break;
        case GLFW_KEY_3:
            renderingSystem = RenderingSystem::Oit;
            VulkanUtils::logger()->info("Rendering system set to: {}", SYSTEM_MAP[(int)renderingSystem]);
            break;

        case GLFW_KEY_D:
            dancing = !dancing;
            VulkanUtils::logger()->info("Dancing set to: {}", dancing ? "ON" : "OFF");
            break;

        default: break;
        }
    }
}

void VulkanEngine::handleMouseButtonEvent(const int button, const int action) {
    mouseButtons[button] = action;
}

void VulkanEngine::handleCursorPositionEvent(const glm::vec2 newPosition) {
    if (mouseButtons[GLFW_MOUSE_BUTTON_LEFT] == GLFW_PRESS) {
        camera->rotate((newPosition.x - mousePosition.x) * MOUSE_SENSITIVITY,
                       (newPosition.y - mousePosition.y) * MOUSE_SENSITIVITY);
    }

    mousePosition = newPosition;
}

void VulkanEngine::handleScrollEvent(const glm::vec2 offset) {
    camera->moveForward(offset.y * ZOOM_SENSITIVITY);
}

void VulkanEngine::onFramebufferResize() const {
    camera->setAspectRatio(windowWidth / static_cast<float>(windowHeight));
}

void VulkanEngine::framebufferResizeCallback(GLFWwindow* window, int width, int height) {
    // ensure our engine is not null
    if (const auto engine = static_cast<VulkanEngine*>(glfwGetWindowUserPointer(window))) {
        // mark the framebuffer resized flag
        engine->framebufferResized = true;
    }
}

void VulkanEngine::keyCallback(GLFWwindow* window, const int key, const int scancode, const int action,
                               const int mods) {
    // ensure our engine is not null
    if (const auto engine = static_cast<VulkanEngine*>(glfwGetWindowUserPointer(window))) {
        // pass the key and action through to the engine
        engine->handleKeyEvent(key, action);
    }
}

void VulkanEngine::cursorCallback(GLFWwindow* window, double x, double y) {
    // ensure our engine is not null
    if (const auto engine = static_cast<VulkanEngine*>(glfwGetWindowUserPointer(window))) {
        // pass the new position through to the engine
        engine->handleCursorPositionEvent({x, y});
    }
}

void VulkanEngine::mouseButtonCallback(GLFWwindow* window, const int button, const int action, int mods) {
    // ensure our engine is not null
    if (const auto engine = static_cast<VulkanEngine*>(glfwGetWindowUserPointer(window))) {
        // pass the mouse button and action through to the engine
        engine->handleMouseButtonEvent(button, action);
    }
}

void VulkanEngine::scrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
    // ensure our engine is not null
    if (const auto engine = static_cast<VulkanEngine*>(glfwGetWindowUserPointer(window))) {
        // pass the offset through to the engine
        engine->handleScrollEvent({xoffset, yoffset});
    }
}
