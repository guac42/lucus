#ifndef LUCUS_VULKANENGINE_H
#define LUCUS_VULKANENGINE_H

#include "vk_mem_alloc.h"
#include <GLFW/glfw3.h>

#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "../camera/PerspectiveCamera.hpp"
#include "../rendering/Mesh.h"
#include "../rendering/descriptors/DescriptorAllocator.h"
#include "../rendering/descriptors/MeshRegistry.h"
#include "../rendering/descriptors/MaterialRegistry.h"
#include "../rendering/descriptors/TextureRegistry.h"
#include "../rendering/VulkanBuffer.h"
#include "../rendering/VulkanImage.h"
#include "../rendering/FontRenderer.h"
#include "../rendering/ClusterHierarchy.h"
#include "../utils/AveragedValue.h"
#include "spdlog/fmt/bundled/base.h"

constexpr uint32_t WIDTH = 800;
constexpr uint32_t HEIGHT = 600;

constexpr int MAX_FRAMES_IN_FLIGHT = 2;

constexpr uint32_t MODEL_INSTANCES = 500;
const std::string MODEL_PATH = "assets/models/stanford_bunny.glb";

struct alignas(64) GlobalBufferObject {
    alignas(16) glm::mat4 screenProj;
    // Camera Matrices - Per Camera
    alignas(16) glm::mat4 view;
    alignas(16) glm::mat4 proj;
    alignas(16) glm::vec3 camera;
                float camCotFov;

    // Light Properties - Per shader? global?
    alignas(16) glm::vec3 lightDir;
    alignas(16) glm::vec3 lightColor;
};

class MeshletDebugMode {
public:
    enum Value : uint32_t {
        None = 0,
        Meshlets = 1,
        LOD = 2
    };

    MeshletDebugMode() = default;
    constexpr MeshletDebugMode(const Value mode) : value(mode) { }

    explicit constexpr operator Value() const { return value; }
    explicit constexpr operator bool() const { return value != None; };

    constexpr const char* name() const { return MeshletDebugModeNames[value]; }

private:
    static constexpr const char* MeshletDebugModeNames[] = {"None", "Meshlets", "LOD"};

    Value value;
};

class ViewMode {
public:
    enum Value : uint32_t {
        Normal = 0,
        FrozenDebug = 1,
        FrozenPrimary = 2,
    };

    ViewMode() = default;
    constexpr ViewMode(const Value mode) : value(mode) { }

    explicit constexpr operator Value() const { return value; }
    explicit constexpr operator bool() const { return value != Normal; }

    constexpr bool operator==(Value value) const { return this->value == value; }

    constexpr const char* name() const { return ViewModeNames[value]; }

private:
    static constexpr const char* ViewModeNames[] = {"Normal", "Frozen Debug (Primary)", "Frozen Primary (Debug)"};

    Value value;
};

struct alignas(64) MeshletUniformObject {
    MeshletDebugMode debugMode;
    float pixelErrorThreshold;
};


struct alignas(16) PushConstants {
    glm::mat4 viewProj;
    glm::vec3 viewPos;
    uint32_t drawIndex;
};

class VulkanEngine {
public:
    explicit VulkanEngine(int width = WIDTH, int height = HEIGHT);

    void run();

private:
    struct QueueFamilyIndices {
        std::optional<uint32_t> graphicsFamily;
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

        AllocatedBuffer globalBuffer;
        AllocatedBuffer vertexBuffer;
        AllocatedBuffer meshletBuffer;
        AllocatedBuffer meshletVertexBuffer;
        AllocatedBuffer meshletTriangleBuffer;
        AllocatedBuffer meshletGroupBuffer;
        AllocatedBuffer meshletUniformBuffer;

        VkDescriptorSet globalDescriptorSet;
        VkDescriptorSet fontDescriptorSet;
        VkDescriptorSet meshDescriptorSet;

        DescriptorAllocator descriptorAllocator;

        // Global bindless descriptor set (set 0 for world geometry)
        VkDescriptorSet globalBindlessSet = VK_NULL_HANDLE;

        // Bindless storage buffers (per-frame, double-buffered)
        AllocatedBuffer transformDataBuffer;
        AllocatedBuffer drawDataBuffer;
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

    void createDescriptorSetLayout();

    void createPipelines();

    void createCommandPool();

    void createQueryPool();

    void createTextureImages();

    void createTextureSampler();

    void createUniformBuffers();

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

    void recordDraw(uint32_t imageIndex);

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

    // Extension function pointers (crying emoji)
    PFN_vkCmdDrawMeshTasksEXT vkCmdDrawMeshTasksEXT{ VK_NULL_HANDLE };

    VmaAllocator allocator;

    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties2 physicalDeviceProperties2;
    VkPhysicalDeviceMeshShaderPropertiesEXT meshShaderProperties;
    VkDevice device;

    VkQueue graphicsQueue;
    VkQueue presentQueue;

    AllocatedImage depthImage;

    VkSwapchainKHR swapChain;
    std::vector<VkImage> swapChainImages;
    std::vector<VkImageView> swapChainImageViews;
    VkFormat swapChainImageFormat;
    VkExtent2D swapChainExtent;

    VkDescriptorSetLayout globalDescriptorSetLayout;
    VkDescriptorSetLayout meshDescriptorSetLayout;

    VkPipelineLayout forwardPipelineLayout;
    VkPipeline forwardPipeline;

    VkPipelineLayout meshPipelineLayout;
    VkPipeline meshPipeline;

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
    ClusterHierarchy clusterHierarchy;

    MeshletDebugMode debugMode = MeshletDebugMode::None;
    float pixelErrorThreshold = 1.f;
    ViewMode viewMode = ViewMode::Normal;

    //***************************************************************************
    // Camera Members

    PerspectiveCamera* camera;

    glm::mat4 frozenView;
    glm::mat4 frozenProjection;
    glm::vec3 frozenCameraPosition;

    static constexpr float MOUSE_SENSITIVITY = 0.005f;
    static constexpr float ZOOM_SENSITIVITY = 1.0f;

    //***************************************************************************
    // Input State Members

    static constexpr uint NUM_KEYS = GLFW_KEY_LAST;
    bool keys[NUM_KEYS] = {false};

    static constexpr uint NUM_MOUSE_BUTTONS = GLFW_MOUSE_BUTTON_LAST;
    int mouseButtons[NUM_MOUSE_BUTTONS] = {0};

    glm::vec2 mousePosition;
};


#endif //LUCUS_VULKANENGINE_H