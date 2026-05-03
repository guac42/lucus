#ifndef LUCUS_MESH_H
#define LUCUS_MESH_H

#include <array>
#include <filesystem>
#include <vector>
#include <string>

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <vulkan/vulkan_core.h>


class Mesh {
public:
    struct Vertex {
        alignas(16) glm::vec3 pos{};
        float texCoordX{};
        alignas(16) glm::vec3 normal{};
        float texCoordY{};

        Vertex(glm::vec3 pos, glm::vec3 normal, glm::vec2 texCoord);
        Vertex(glm::vec3 pos, glm::vec3 normal);
        Vertex() = default;

        static VkVertexInputBindingDescription getBindingDescription();

        static std::array<VkVertexInputAttributeDescription, 2> getAttributeDescriptions();

        bool operator==(const Vertex&) const = default;
    };

    struct Meshlet {
        // Best for NVIDIA hardware
        static constexpr size_t MAX_VERTICES = 64;
        static constexpr size_t MAX_TRIANGLES = 126;

        glm::vec4 boundingSphere;

        glm::vec3 coneApex;
        float coneCutoff;

        glm::vec3 coneAxis;
        uint32_t _pad0;

        uint32_t meshletVerticesOffset;
        uint32_t meshletTriangleOffset;
        uint32_t meshletVerticesCount;
        uint32_t meshletTriangleCount;
    };

    static Mesh trefoil();

    static Mesh plane();

    static Mesh loadObj(const std::string& modelPath);

    static Mesh loadGltf(const std::filesystem::path& modelPath);

    void buildMeshlets();

    [[nodiscard]] const std::vector<Vertex>& getVertices() const;

    [[nodiscard]] const std::vector<uint32_t>& getIndices() const;

    [[nodiscard]] const std::vector<uint32_t>& getMeshletVertices() const;
    [[nodiscard]] const std::vector<uint8_t>& getMeshletTriangles() const;
    [[nodiscard]] const std::vector<Meshlet>& getMeshlets() const;

private:
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;

    std::vector<uint32_t> meshletVertices;
    std::vector<uint8_t> meshletTriangles;
    std::vector<Meshlet> meshlets;

    glm::vec4 boundingSphere;

    static void buildMeshlets(
        const std::vector<Vertex>& vertices,
        const std::vector<uint32_t>& indices,
        std::vector<uint32_t>& meshletVertices,
        std::vector<uint8_t>& meshletTriangles,
        std::vector<Meshlet>& meshlets
    );

    static glm::vec4 getBoundingSphere(const std::vector<Vertex>& vertices);
};

template <>
struct std::hash<Mesh::Vertex> {
    std::size_t operator()(const Mesh::Vertex& vertex) const noexcept;
};

#endif //LUCUS_MESH_H
