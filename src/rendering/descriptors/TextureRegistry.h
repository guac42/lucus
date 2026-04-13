#ifndef VULKANENGINE_TEXTUREREGISTRY_H
#define VULKANENGINE_TEXTUREREGISTRY_H

#include <vulkan/vulkan.h>
#include <vector>
#include <cstdint>
#include <stdexcept>

// Manages the global bindless descriptor set used by all world geometry passes.
//
// Binding layout (set 0):
//   0 : uniform_buffer         — GlobalUniforms (camera, light)
//   1 : storage_buffer         — MaterialData[] (shared)
//   2 : storage_buffer         — TransformData[] (per-frame)
//   3 : storage_buffer         — DrawData[]      (per-frame)
//   4 : combined_image_sampler — materialTextures[MAX_TEXTURES]
//         VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT
//
// One VkDescriptorSet is allocated per frame (double-buffered) so that
// bindings 2 and 3 can point to that frame's transform/draw buffers.
// Binding 4 is written identically to all frame sets and supports
// UPDATE_AFTER_BIND so new textures can be registered at any time.
class TextureRegistry {
public:
    static constexpr uint32_t MAX_TEXTURES = 1024;

    // Per-frame buffer handles passed to writeFrameDescriptors.
    // All ranges are treated as VK_WHOLE_SIZE.
    struct FrameBuffers {
        VkBuffer globalUniformBuffer;   // binding 0
        VkBuffer materialBuffer;        // binding 1
        VkBuffer transformBuffer;       // binding 2
        VkBuffer drawBuffer;            // binding 3
    };

    // Creates the layout, dedicated pool, and one descriptor set per frame.
    void init(VkDevice device, uint32_t frameCount);

    // Register a texture; returns its zero-based index into materialTextures[].
    // Call updateDescriptors() afterwards to flush the write.
    uint32_t registerTexture(VkImageView view, VkSampler sampler);

    // Write all newly registered textures (binding 4) to every frame set.
    // Safe to call while GPU frames are in flight because binding 4 is
    // UPDATE_AFTER_BIND.
    void updateDescriptors(VkDevice device);

    // Write the per-frame buffer bindings (0–3) for a single frame set.
    // Call once per frame index after all per-frame buffers are created.
    void writeFrameDescriptors(VkDevice device, uint32_t frameIndex,
                               const FrameBuffers& buffers);

    void destroy(VkDevice device);

    VkDescriptorSetLayout getLayout() const { return bindlessLayout; }
    VkDescriptorSet getDescriptorSet(uint32_t frameIndex) const { return bindlessSets[frameIndex]; }
    uint32_t textureCount() const { return static_cast<uint32_t>(textures.size()); }

private:
    struct TextureEntry {
        VkImageView view;
        VkSampler   sampler;
    };

    VkDescriptorPool            bindlessPool   = VK_NULL_HANDLE;
    VkDescriptorSetLayout       bindlessLayout = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> bindlessSets;

    std::vector<TextureEntry> textures;
    uint32_t lastUpdatedCount = 0;
};

#endif //VULKANENGINE_TEXTUREREGISTRY_H
