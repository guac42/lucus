#include "FontRenderer.h"

#include <stdexcept>
#include <cstring>
#include <algorithm>

#include <ft2build.h>
#include FT_FREETYPE_H

#include <glm/gtc/matrix_transform.hpp>

#include "PipelineBuilder.h"
#include "../core/ShaderModule.h"

// ---------------------------------------------------------------------------
// FontVertex static methods
// ---------------------------------------------------------------------------

std::array<VkVertexInputBindingDescription, 1>
FontRenderer::FontVertex::getBindingDescriptions() {
    return {{
        {
            .binding   = 0,
            .stride    = sizeof(FontVertex),
            .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
        }
    }};
}

std::array<VkVertexInputAttributeDescription, 3>
FontRenderer::FontVertex::getAttributeDescriptions() {
    return {{
        {.location = 0, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,       .offset = offsetof(FontVertex, pos)},
        {.location = 1, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,       .offset = offsetof(FontVertex, texCoord)},
        {.location = 2, .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = offsetof(FontVertex, color)},
    }};
}

// ---------------------------------------------------------------------------
// FontRenderer::init
// ---------------------------------------------------------------------------

void FontRenderer::init(const InitInfo& info) {
    device         = info.device;
    physicalDevice = info.physicalDevice;
    allocator      = info.allocator;
    commandPool    = info.commandPool;
    graphicsQueue  = info.graphicsQueue;
    textureSampler = info.textureSampler;

    // Allocate initial text geometry buffers
    constexpr size_t INITIAL_TEXT_BUFFER_SIZE = 128;
    textVertexBufferCapacity = INITIAL_TEXT_BUFFER_SIZE * 4;
    textIndexBufferCapacity  = INITIAL_TEXT_BUFFER_SIZE * 6;

    textVertexBuffer = VulkanBuffer::createGpuBuffer(
        allocator,
        textVertexBufferCapacity * sizeof(FontVertex),
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);

    textIndexBuffer = VulkanBuffer::createGpuBuffer(
        allocator,
        textIndexBufferCapacity * sizeof(uint16_t),
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT);

    // Build font atlas and character metrics
    loadFont(info.fontPath);

    // Font descriptor set layout: binding 0 = combined image sampler (atlas)
    VkDescriptorSetLayoutBinding atlasBinding{
        .binding         = 0,
        .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1,
        .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
    VkDescriptorSetLayoutCreateInfo layoutInfo{
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings    = &atlasBinding,
    };
    if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &descriptorSetLayout) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create font descriptor set layout");
    }

    // Font pipeline
    ShaderModule vertModule = ShaderModule::fromFile("shaders/glyph.v.spv", device);
    ShaderModule fragModule = ShaderModule::fromFile("shaders/glyph.f.spv", device);

    auto bindingDescs    = FontVertex::getBindingDescriptions();
    auto attributeDescs  = FontVertex::getAttributeDescriptions();

    VulkanPipeline vkPipeline = PipelineBuilder()
        .setColorFormat(info.colorFormat)
        .setDepthFormat(info.depthFormat)
        .addVertexBindingDescription(bindingDescs[0])
        .addVertexAttributeDescription(attributeDescs[0])
        .addVertexAttributeDescription(attributeDescs[1])
        .addVertexAttributeDescription(attributeDescs[2])
        .addShaderStage(vertModule.getStageCreateInfo())
        .addShaderStage(fragModule.getStageCreateInfo())
        .enableAlphaBlend()
        .addDescriptorSetLayout(info.globalDescriptorSetLayout)
        .addDescriptorSetLayout(descriptorSetLayout)
        .buildPipeline(device);

    pipeline       = vkPipeline.pipeline;
    pipelineLayout = vkPipeline.layout;

    fragModule.destroy(device);
    vertModule.destroy(device);
}

// ---------------------------------------------------------------------------
// FontRenderer::loadFont
// ---------------------------------------------------------------------------

void FontRenderer::loadFont(const std::string& fontPath) {
    FT_Library ft;
    FT_Face    face;

    if (FT_Init_FreeType(&ft)) {
        throw std::runtime_error("Could not initialize FreeType");
    }
    if (FT_New_Face(ft, fontPath.c_str(), 0, &face)) {
        throw std::runtime_error("Could not load font: " + fontPath);
    }

    FT_Set_Pixel_Sizes(face, 0, 32);

    unsigned int bitmapHeight = 0, bitmapWidth = 0;
    std::unordered_map<char, std::vector<uint8_t>> glyphDataMap;

    for (unsigned char c = 32; c < 128; c++) {
        if (FT_Load_Char(face, c, FT_LOAD_RENDER)) {
            continue;
        }

        bitmapHeight = std::max(bitmapHeight, face->glyph->bitmap.rows);

        const unsigned int pitch = face->glyph->bitmap.pitch;
        Character character{
            {static_cast<int>(face->glyph->bitmap.width),
             static_cast<int>(face->glyph->bitmap.rows)},
            {face->glyph->bitmap_left, face->glyph->bitmap_top},
            bitmapWidth,
            static_cast<unsigned int>(face->glyph->advance.x),
        };
        characters.insert({c, character});

        if (face->glyph->bitmap.width < 1) {
            continue;
        }

        const int rows  = face->glyph->bitmap.rows;
        const int width = face->glyph->bitmap.width;
        std::vector<uint8_t> charData(static_cast<size_t>(rows * width));
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < width; ++j) {
                charData[i * width + j] = face->glyph->bitmap.buffer[i * pitch + j];
            }
        }
        glyphDataMap.insert({c, std::move(charData)});

        bitmapWidth += face->glyph->bitmap.width;
    }

    FT_Done_Face(face);
    FT_Done_FreeType(ft);

    fontAtlasSize = {static_cast<int>(bitmapWidth), static_cast<int>(bitmapHeight)};

    const size_t bufferSize = static_cast<size_t>(bitmapWidth) * bitmapHeight;
    auto* atlasData = new uint8_t[bufferSize]();

    uint32_t xpos = 0;
    for (unsigned char c = 32; c < 128; c++) {
        const auto it = characters.find(c);
        if (it == characters.end()) continue;
        const Character& ch = it->second;

        const auto dataIt = glyphDataMap.find(c);
        if (dataIt == glyphDataMap.end()) {
            xpos += ch.size.x;
            continue;
        }
        const std::vector<uint8_t>& charData = dataIt->second;
        const uint32_t w = ch.size.x;
        const uint32_t h = ch.size.y;
        for (uint32_t i = 0; i < h; ++i) {
            for (uint32_t j = 0; j < w; ++j) {
                atlasData[i * bitmapWidth + xpos + j] = charData[i * w + j];
            }
        }
        xpos += w;
    }

    fontAtlas = VulkanImage::createGpuImage(allocator,
                                             bitmapWidth, bitmapHeight,
                                             VK_FORMAT_R8_UNORM,
                                             VK_IMAGE_TILING_OPTIMAL,
                                             VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    VulkanImage::uploadPixels(allocator, device, commandPool, graphicsQueue,
                              fontAtlas.image, bitmapWidth, bitmapHeight,
                              atlasData, static_cast<VkDeviceSize>(bufferSize));
    delete[] atlasData;

    VulkanImage::attachView(device, fontAtlas, VK_IMAGE_ASPECT_COLOR_BIT);
}

// ---------------------------------------------------------------------------
// Text management
// ---------------------------------------------------------------------------

void FontRenderer::addText(const std::string& text, glm::ivec2 pos, glm::vec4 color, float scale) {
    float x            = static_cast<float>(pos.x);
    float y            = static_cast<float>(pos.y);
    float fbmpHeight   = static_cast<float>(fontAtlasSize.y);
    float invBmpWidth  = 1.0f / static_cast<float>(fontAtlasSize.x);
    size_t indexOffset = textVertices.size();

    for (const char c : text) {
        const Character& ch = characters[c];

        float xpos = x + ch.bearing.x * scale;
        float ypos = y + (ch.size.y - ch.bearing.y) * scale;
        float w    = static_cast<float>(ch.size.x) * scale;
        float hraw = static_cast<float>(ch.size.y);
        float h    = hraw * scale;
        float u0   = static_cast<float>(ch.offset) * invBmpWidth;
        float v    = hraw / fbmpHeight;
        float u1   = static_cast<float>(ch.offset + ch.size.x) * invBmpWidth;

        textVertices.push_back({{xpos,     ypos - h}, {u0, 0.f}, color});
        textVertices.push_back({{xpos + w, ypos - h}, {u1, 0.f}, color});
        textVertices.push_back({{xpos,     ypos},     {u0, v},   color});
        textVertices.push_back({{xpos + w, ypos},     {u1, v},   color});

        textIndices.push_back(static_cast<uint16_t>(indexOffset + 0));
        textIndices.push_back(static_cast<uint16_t>(indexOffset + 2));
        textIndices.push_back(static_cast<uint16_t>(indexOffset + 1));
        textIndices.push_back(static_cast<uint16_t>(indexOffset + 1));
        textIndices.push_back(static_cast<uint16_t>(indexOffset + 2));
        textIndices.push_back(static_cast<uint16_t>(indexOffset + 3));
        indexOffset += 4;

        x += (ch.advance >> 6) * scale;
    }
}

void FontRenderer::clearText() {
    textVertices.clear();
    textIndices.clear();
}

void FontRenderer::uploadText() {
    if (textVertices.empty() || textIndices.empty()) return;

    if (textVertices.size() > textVertexBufferCapacity) {
        // TODO: grow the GPU buffer instead of silently dropping
        return;
    }
    if (textIndices.size() > textIndexBufferCapacity) {
        return;
    }

    VulkanBuffer::uploadToBuffer(allocator, device, commandPool, graphicsQueue,
        textVertexBuffer.buffer,
        textVertices.data(), textVertices.size() * sizeof(FontVertex));

    VulkanBuffer::uploadToBuffer(allocator, device, commandPool, graphicsQueue,
        textIndexBuffer.buffer,
        textIndices.data(), textIndices.size() * sizeof(uint16_t));
}

void FontRenderer::recordDrawCommands(VkCommandBuffer cmd,
                                       VkDescriptorSet globalSet,
                                       VkDescriptorSet fontSet) const {
    if (textVertices.empty() || textIndices.empty()) return;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    VkDescriptorSet sets[] = {globalSet, fontSet};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                             pipelineLayout, 0, 2, sets, 0, nullptr);

    VkBuffer     vb[]      = {textVertexBuffer.buffer};
    VkDeviceSize offsets[] = {0};
    vkCmdBindVertexBuffers(cmd, 0, 1, vb, offsets);
    vkCmdBindIndexBuffer(cmd, textIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT16);

    vkCmdDrawIndexed(cmd, static_cast<uint32_t>(textIndices.size()), 1, 0, 0, 0);
}

// ---------------------------------------------------------------------------
// FontRenderer::destroy
// ---------------------------------------------------------------------------

void FontRenderer::destroy() {
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);

    textVertexBuffer.destroy(allocator);
    textIndexBuffer.destroy(allocator);

    fontAtlas.destroy(allocator, device);
}