#ifndef START_VULKANENGINE_H
#define START_VULKANENGINE_H

#include <vulkan/vulkan.h>
#include <GLFW/glfw3.h>

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

#include "ArcBallCamera.h"
#include "PerspectiveCamera.hpp"
#include "Mesh.h"

constexpr uint32_t WIDTH = 800;
constexpr uint32_t HEIGHT = 600;

constexpr int MAX_FRAMES_IN_FLIGHT = 2;

constexpr uint32_t MODEL_INSTANCES = 500;
const std::string MODEL_PATH = "assets/models/torus.obj";

template<typename T, std::size_t Samples = 5>
class AveragedValue {
    std::size_t index{};
    double sum{};
    std::array<T, Samples> list{};

public:
    void sample(T value);

    [[nodiscard]] double average() const;
};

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

struct alignas(64) PhongBufferObject {
    // Material Properties - Per object
    alignas(16) glm::vec3 ambientColor;
    alignas(16) glm::vec3 diffuseColor;
    alignas(16) glm::vec3 specularColor;    // 12 bytes
                float shininess;            // 4 bytes
};

struct alignas(64) ModelBufferObject {
    // Object Matrices - Per object
    alignas(16) glm::mat4 normalMatrix;
    alignas(16) glm::mat4 model;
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

    struct Character {
        glm::ivec2 size;
        glm::ivec2 bearing;
        uint32_t offset;
        uint32_t advance;
    };

    struct FontVertex {
        glm::vec2 pos;
        glm::vec2 texCoord;
        glm::vec4 color;

        static std::array<VkVertexInputBindingDescription, 1> getBindingDescriptions();

        static std::array<VkVertexInputAttributeDescription, 3> getAttributeDescriptions();
    };

    struct FrameData {
        size_t frameIndex;

        VkSemaphore imageAvailableSemaphore;
        VkFence inFlightFence;

        VkCommandBuffer commandBuffer;

        VkBuffer globalBuffer;
        VkDeviceMemory globalBufferMemory;
        void* globalBufferMapped;

        VkBuffer modelBuffer;
        VkDeviceMemory modelBufferMemory;
        void* modelBufferMapped;

        VkBuffer phongObjectBuffer;
        VkDeviceMemory phongObjectBufferMemory;
        void* phongObjectBufferMapped;

        VkDescriptorSet globalDescriptorSet;
        VkDescriptorSet modelDescriptorSet;
        VkDescriptorSet phongObjectDescriptorSet;
        VkDescriptorSet texturedObjectDescriptorSet;
        VkDescriptorSet fontDescriptorSet;
    };

    struct EngineStats {
        /// The render time of the last frame in milliseconds
        AveragedValue<float, 50> frameTimeGPU;
        /// The time it took to record the last frame on the CPU
        AveragedValue<float, 50> frameTimeCPU;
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

    void createSwapChain();

    void createImageViews();

    void createRenderPass();

    void createDescriptorSetLayout();

    void createPipelines();

    void createFramebuffers();

    void createCommandPool();

    void createQueryPool();

    void createTextureImages();

    void createTextureImageViews();

    void createTextureSampler();

    void createDepthResources();

    template<typename T>
    void createStagingBuffer(const std::vector<T>& data, VkBuffer& stagingBuffer, VkDeviceMemory& stagingBufferMemory) const;

    template<typename T>
    void createVertexBuffer(const std::vector<T>& vertices, VkBuffer& vertexBuffer, VkDeviceMemory& vertexBufferMemory) const;

    void createIndexBuffer(const std::vector<uint16_t>& indices, VkBuffer& indexBuffer, VkDeviceMemory& indexBufferMemory) const;

    void createUniformBuffers();

    void populateUniformBuffers() const;

    void createDescriptorPool();

    void createDescriptorSets();

    void createCommandBuffers();

    void createSyncObjects();

    void cleanupSwapChain() const;

    void recreateSwapChain();

    void loadFont(const std::string& fontPath);

    void addText(const std::string& text, glm::ivec2 pos, glm::vec4 color, float scale);

    void clearText();

    void uploadText() const;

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

    void createTextureImage(const std::string& filename, VkImage& image, VkDeviceMemory& imageMemory, VkFormat format) const;

    VkImageView createImageView(VkImage image, VkFormat format, VkImageAspectFlags aspectFlags) const;

    void createImage(uint32_t width, uint32_t height, VkFormat format, VkImageTiling tiling, VkImageUsageFlags usage, VkMemoryPropertyFlags properties, VkImage& image, VkDeviceMemory& imageMemory) const;

    void transitionImageLayout(VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout) const;

    [[nodiscard]] VkShaderModule createShaderModule(const std::vector<char>& code) const;

    [[nodiscard]] const FrameData& getCurrentFrame() const;

    void recordCommandBuffer(uint32_t imageIndex);

    void fetchRenderTimeResult();

    [[nodiscard]] uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) const;

    void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties, VkBuffer& buffer, VkDeviceMemory& bufferMemory) const;

    void copyBuffer(VkBuffer srcBuffer, VkBuffer dstBuffer, VkDeviceSize size) const;

    void copyBufferToImage(VkBuffer buffer, VkImage image, uint32_t width, uint32_t height) const;

    /**TODO: If we start submitting many single time commands per frame, it will become beneficial to pool command
      * buffers, then "flush" (QueueSubmit the buffers) before drawing the frame. Eventually we will want multiple
      * threads creating buffers and then do one submit of all the buffers on one thread. The same can be done for
      * draw command buffers.
      */
    [[nodiscard]] VkCommandBuffer beginSingleTimeCommands() const;

    void endSingleTimeCommands(VkCommandBuffer commandBuffer) const;

    void setupScene();

    void mainLoop();

    void drawFrame();

    void updateUniformBuffer() const;

    void cleanup() const;

    //***************************************************************************
    // Event Handlers

    /// \desc handle any key events inside the engine
    /// \param key key as represented by GLFW_KEY_ macros
    /// \param action key event action as represented by GLFW_ macros
    void handleKeyEvent(int key, int action);

    void handleMouseButtonEvent(int button, int action);

    void handleCursorPositionEvent(glm::vec2 newPosition);

    void handleScrollEvent(glm::vec2 offset);

    void handleFramebufferResize() const;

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

    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties physicalDeviceProperties;
    VkDevice device;

    VkQueue graphicsQueue;
    VkQueue presentQueue;

    VkImage depthImage;
    VkDeviceMemory depthImageMemory;
    VkImageView depthImageView;

    VkSwapchainKHR swapChain;
    std::vector<VkImage> swapChainImages;
    std::vector<VkImageView> swapChainImageViews;
    std::vector<VkFramebuffer> swapChainFramebuffers;
    VkFormat swapChainImageFormat;
    VkExtent2D swapChainExtent;

    VkRenderPass renderPass;
    VkDescriptorSetLayout globalDescriptorSetLayout;
    VkDescriptorSetLayout modelDescriptorSetLayout;

    VkDescriptorSetLayout phongObjectDescriptorSetLayout;
    VkPipelineLayout phongPipelineLayout;
    VkPipeline phongPipeline;

    VkDescriptorSetLayout texturedObjectDescriptorSetLayout;
    VkPipelineLayout texturedPipelineLayout;
    VkPipeline texturedPipeline;

    VkDescriptorSetLayout fontDescriptorSetLayout;
    VkPipelineLayout fontPipelineLayout;
    VkPipeline fontPipeline;

    VkCommandPool commandPool;
    std::vector<VkCommandBuffer> commandBuffers;

    VkQueryPool queryPool;

    uint64_t frameNumber = 0;
    std::array<FrameData, MAX_FRAMES_IN_FLIGHT> frames;

    std::vector<VkSemaphore> renderFinishedSemaphores;

    bool framebufferResized = false;

    // Model data buffers
    VkBuffer modelVertexBuffer;
    VkDeviceMemory modelVertexBufferMemory;
    VkBuffer modelIndexBuffer;
    VkDeviceMemory modelIndexBufferMemory;

    // Plane data buffers
    VkBuffer planeVertexBuffer;
    VkDeviceMemory planeVertexBufferMemory;
    VkBuffer planeIndexBuffer;
    VkDeviceMemory planeIndexBufferMemory;

    // Plane texture
    VkImage textureAlbedo;
    VkDeviceMemory textureAlbedoMemory;
    VkImageView textureAlbedoView;

    VkImage textureNormal;
    VkDeviceMemory textureNormalMemory;
    VkImageView textureNormalView;

    VkSampler textureSampler;

    VkDescriptorPool descriptorPool;

    std::unordered_map<char, Character> characters;
    // Font texture
    VkImage fontAtlas;
    VkDeviceMemory fontAtlasMemory;
    VkImageView fontAtlasView;
    glm::ivec2 fontAtlasSize;

    // Text data buffers
    std::vector<FontVertex> textVertices;
    size_t textVertexBufferCapacity;
    VkBuffer textVertexBuffer;
    VkDeviceMemory textVertexBufferMemory;

    std::vector<uint16_t> textIndices;
    size_t textIndexBufferCapacity;
    VkBuffer textIndexBuffer;
    VkDeviceMemory textIndexBufferMemory;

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
};


#endif //START_VULKANENGINE_H