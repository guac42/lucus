#ifndef LUCUS_VULKANENGINE_H
#define LUCUS_VULKANENGINE_H

#include <functional>
#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"
#include <GLFW/glfw3.h>

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

#include "../camera/ArcBallCamera.h"
#include "../camera/PerspectiveCamera.hpp"
#include "../rendering/Mesh.h"
#include "../rendering/descriptors/DescriptorAllocator.h"
#include "../rendering/descriptors/MeshRegistry.h"
#include "../rendering/descriptors/MaterialRegistry.h"
#include "../rendering/descriptors/BindlessStructs.h"
#include "../rendering/descriptors/TextureRegistry.h"
#include "../rendering/VulkanBuffer.h"
#include "../rendering/VulkanImage.h"
#include "../rendering/FontRenderer.h"
#include "../rendering/DrawList.h"
#include "../utils/AveragedValue.h"

constexpr uint32_t WIDTH = 800;
constexpr uint32_t HEIGHT = 600;

constexpr int MAX_FRAMES_IN_FLIGHT = 2;

constexpr uint32_t MODEL_INSTANCES = 1000;
const std::string MODEL_PATH = "assets/models/torus.obj";

constexpr uint32_t OIT_NODE_COUNT = 20;

struct alignas(64) GlobalBufferObject {
    alignas(16) glm::mat4 screenProj;
    // Camera Matrices - Per Camera
    alignas(16) glm::mat4 view;
    alignas(16) glm::mat4 proj;
    alignas(16) glm::vec3 camera;

    // Light Properties - Per shader? global?
    alignas(16) glm::vec3 lightDir;
    alignas(16) glm::vec3 lightColor;
};

struct alignas(64) ComputeBufferObject {
    alignas(16) float time;
    uint32_t drawCount;
};

struct OitNode {
    glm::vec4 color;
    float depth{};
    uint32_t next{};
};

struct OitBufferObject {
    uint32_t oitNodeCount{};
    uint32_t oitMaxNodeCount{};
};


class VulkanEngine {
public:
    explicit VulkanEngine(int width = WIDTH, int height = HEIGHT);

    void run();

private:
    struct QueueFamilyIndices {
        std::optional<uint32_t> graphicsAndComputeFamily;
        std::optional<uint32_t> presentFamily;

        [[nodiscard]] bool isComplete() const;
    };

    struct SwapChainSupportDetails {
        VkSurfaceCapabilitiesKHR capabilities;
        std::vector<VkSurfaceFormatKHR> formats;
        std::vector<VkPresentModeKHR> presentModes;
    };

    struct FrameData {
        size_t frameIndex;

        VkSemaphore imageAvailableSemaphore;
        VkFence inFlightFence;

        VkCommandBuffer commandBuffer;

        AllocatedBuffer computeBuffer;
        AllocatedBuffer globalBuffer;

        VkDescriptorSet computeDescriptorSet;
        VkDescriptorSet globalDescriptorSet;
        VkDescriptorSet fontDescriptorSet;
        VkDescriptorSet lightingDescriptorSet;
        VkDescriptorSet depthDescriptorSet;
        VkDescriptorSet colorDescriptorSet;

        DescriptorAllocator descriptorAllocator;

        // Global bindless descriptor set (set 0 for world geometry)
        VkDescriptorSet globalBindlessSet = VK_NULL_HANDLE;

        // Bindless storage buffers (per-frame, double-buffered)
        AllocatedBuffer transformDataBuffer;
        AllocatedBuffer drawDataBuffer;

        // Draw groups produced by DrawList::populate each frame
        std::vector<DrawGroup> opaqueDrawGroups;
        std::vector<DrawGroup> transparentDrawGroups;
    };

    struct EngineStats {
        /// The render time of the last frame in milliseconds
        AveragedValue<float, 20> frameTimeGPU;
        /// The time it took to record the last frame on the CPU
        AveragedValue<float, 20> frameTimeCPU;
        // These aren't averaged because they're fairly constant
        uint32_t triangleCount;
        uint32_t drawCallCount;
    };

    enum class RenderingSystem {
        Normal = 0,
        Deferred,
        Oit,
        Last
    };

    void initWindow();

    void initVulkan();

    void createInstance();

    void setupDebugMessenger();

    void createSurface();

    void pickPhysicalDevice();

    void createLogicalDevice();

    void createAllocator();

    void createSwapChain();

    void createImageViews();

    void createDepthResources();

    void createDeferredResources();

    void createDescriptorSetLayout();

    void createPipelines();

    void createCommandPool();

    void createQueryPool();

    void createTextureImages();

    void createTextureSampler();

    void createUniformBuffers();

    void createOITResources();

    void populateUniformBuffers();

    void createDescriptorPool();

    void initBindlessDescriptors();

    void createCommandBuffers();

    void createSyncObjects();

    void cleanupSwapChain();

    void recreateSwapChain();

    static bool checkValidationLayerSupport();

    static std::vector<const char*> getRequiredExtensions();

    static void populateDebugMessengerCreateInfo(VkDebugUtilsMessengerCreateInfoEXT& createInfo);

    bool isDeviceSuitable(VkPhysicalDevice device) const;

    static bool checkDeviceExtensionSupport(VkPhysicalDevice device);

    QueueFamilyIndices findQueueFamilies(VkPhysicalDevice device) const;

    SwapChainSupportDetails querySwapChainSupport(VkPhysicalDevice device) const;

    static VkSurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& availableFormats);

    static VkPresentModeKHR chooseSwapPresentMode(const std::vector<VkPresentModeKHR>& availablePresentModes);

    [[nodiscard]] VkExtent2D chooseSwapExtent(const VkSurfaceCapabilitiesKHR& capabilities) const;

    [[nodiscard]] VkFormat findSupportedFormat(const std::vector<VkFormat>& candidates, VkImageTiling tiling, VkFormatFeatureFlags features) const;

    [[nodiscard]] VkFormat findDepthFormat() const;

    static bool hasStencilComponent(VkFormat format);

    AllocatedImage createTextureImage(const std::string& filename, VkFormat format) const;

    VkImageView createImageView(VkImage image, VkFormat format, VkImageAspectFlags aspectFlags) const;

    [[nodiscard]] FrameData& getCurrentFrame();

    void recordCommandBuffer(uint32_t imageIndex);

    void recordNormalDraw(uint32_t imageIndex);

    void recordDeferredDraw(uint32_t imageIndex);

    void issueDrawGroups(VkCommandBuffer cmd, VkPipelineLayout layout,
                         const std::vector<DrawGroup>& groups);

    void recordOITDraw(uint32_t imageIndex);

    void recordUIDraw(uint32_t imageIndex);

    void fetchRenderTimeResult();

    void setupScene();

    void mainLoop();

    void drawFrame();

    void updateUniformBuffer();

    void cleanup();

    //***************************************************************************
    // Event Handlers

    /// \desc handle any key events inside the engine
    /// \param key key as represented by GLFW_KEY_ macros
    /// \param action key event action as represented by GLFW_ macros
    void handleKeyEvent(int key, int action);

    void handleMouseButtonEvent(int button, int action);

    void handleCursorPositionEvent(glm::vec2 newPosition);

    void handleScrollEvent(glm::vec2 offset);

    void onFramebufferResize() const;

    //***************************************************************************
    // GLFW Callback Functions

    static void framebufferResizeCallback(GLFWwindow* window, int width, int height);

    static void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods);

    static void cursorCallback(GLFWwindow *window, double x, double y);

    static void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods);

    static void scrollCallback(GLFWwindow* window, double xoffset, double yoffset);

    //***************************************************************************
    // Window Members

    GLFWwindow* window;

    int windowWidth, windowHeight;

    //***************************************************************************
    // Graphics Members

    VkInstance instance;
    VkDebugUtilsMessengerEXT debugMessenger;
    VkSurfaceKHR surface;

    VmaAllocator allocator;

    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties physicalDeviceProperties;
    VkDevice device;

    VkQueue graphicsQueue;
    VkQueue presentQueue;

    AllocatedImage depthImage;

    AllocatedImage deferredPos;
    AllocatedImage deferredNorm;
    AllocatedImage deferredAlbedo;

    uint32_t oitMaxNodeCount;
    AllocatedBuffer oitBuffer;
    AllocatedBuffer oitNodeBuffer;
    AllocatedImage oitHeadImage;
    AllocatedImage oitOpaqueImage;

    VkSwapchainKHR swapChain;
    std::vector<VkImage> swapChainImages;
    std::vector<VkImageView> swapChainImageViews;
    VkFormat swapChainImageFormat;
    VkExtent2D swapChainExtent;

    VkDescriptorSetLayout computeDescriptorSetLayout;
    VkDescriptorSetLayout globalDescriptorSetLayout;
    VkDescriptorSetLayout lightingDescriptorSetLayout;
    VkDescriptorSetLayout depthDescriptorSetLayout;
    VkDescriptorSetLayout colorDescriptorSetLayout;

    VkPipelineLayout computePipelineLayout;
    VkPipeline computePipeline;

    VkPipelineLayout forwardPipelineLayout;
    VkPipeline forwardPipeline;

    VkPipelineLayout geometryPipelineLayout;
    VkPipeline geometryPipeline;

    VkPipelineLayout lightingPipelineLayout;
    VkPipeline lightingPipeline;

    VkPipelineLayout depthPipelineLayout;
    VkPipeline depthPipeline;

    VkPipelineLayout colorPipelineLayout;
    VkPipeline colorPipeline;

    VkCommandPool commandPool;
    std::vector<VkCommandBuffer> commandBuffers;

    VkQueryPool queryPool;

    uint64_t frameNumber = 0;
    std::array<FrameData, MAX_FRAMES_IN_FLIGHT> frames;

    std::vector<VkSemaphore> renderFinishedSemaphores;

    bool framebufferResized = false;

    // Bindless texture registry — owns the global bindless layout, pool, and per-frame sets
    TextureRegistry textureRegistry;

    // Megabuffer system
    MeshRegistry meshRegistry;
    uint32_t planeMeshIndex = 0;
    uint32_t modelMeshIndex = 0;

    // Material registry — owns material GPU buffer and transparency metadata
    MaterialRegistry materialRegistry;

    // Scene draw list — holds all draw commands, sorted per-frame
    DrawList drawList;

    // Plane textures
    AllocatedImage textureAlbedo;
    AllocatedImage textureNormal;

    VkSampler linearSampler;
    VkSampler nearestSampler;

    VkDescriptorPool descriptorPool;

    // Font renderer subsystem
    FontRenderer fontRenderer;

    EngineStats stats;

    //***************************************************************************
    // Scene Members

    Mesh primaryMesh;

    //***************************************************************************
    // Camera Members

    PerspectiveCamera* camera;

    static constexpr float MOUSE_SENSITIVITY = 0.005f;
    static constexpr float ZOOM_SENSITIVITY = 1.0f;

    //***************************************************************************
    // Input State Members

    static constexpr uint NUM_KEYS = GLFW_KEY_LAST;
    bool keys[NUM_KEYS] = {false};

    static constexpr uint NUM_MOUSE_BUTTONS = GLFW_MOUSE_BUTTON_LAST;
    int mouseButtons[NUM_MOUSE_BUTTONS] = {0};

    glm::vec2 mousePosition;

    //***************************************************************************
    // Game State Members
    RenderingSystem renderingSystem;
    bool dancing = true;
};


#endif //LUCUS_VULKANENGINE_H