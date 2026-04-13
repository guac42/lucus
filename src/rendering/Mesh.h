#ifndef LUCUS_MESH_H
#define LUCUS_MESH_H

#include <array>
#include <vector>
#include <string>

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <vulkan/vulkan_core.h>


class Mesh {
public:
    struct Vertex {
        glm::vec3 pos;
        glm::vec3 normal;
        glm::vec2 texCoord;

        static VkVertexInputBindingDescription getBindingDescription();

        static std::array<VkVertexInputAttributeDescription, 3> getAttributeDescriptions();

        bool operator==(const Vertex&) const = default;
    };

    static Mesh trefoil();

    static Mesh plane();

    static Mesh loadObj(const std::string& modelPath);

    const std::vector<Vertex>& getVertices() const;

    const std::vector<uint16_t>& getIndices() const;

private:
    std::vector<Vertex> vertices;
    std::vector<uint16_t> indices;
};

template<>
struct std::hash<Mesh::Vertex> {
    std::size_t operator()(const Mesh::Vertex& vertex) const noexcept;
};

#endif //LUCUS_MESH_H
