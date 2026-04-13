#include "Mesh.h"

#include <tiny_obj_loader.h>
#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>
#include <glm/gtc/constants.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/hash.hpp>

#include "../utils/VulkanUtils.h"

glm::vec3 evaluateTrefoil(const float s, const float t) {
    constexpr float a = 0.5f;
    constexpr float b = 0.3f;
    constexpr float c = 0.5f;
    constexpr float d = 0.1f;
    const float u = (1 - s) * 2 * glm::two_pi<float>();
    const float v = t * glm::two_pi<float>();
    const float r = a + b * glm::cos(1.5f * u);
    const float x = r * glm::cos(u);
    const float y = r * glm::sin(u);
    const float z = c * glm::sin(1.5f * u);

    glm::vec3 dv;
    dv.x = -1.5f * b * glm::sin(1.5f * u) * glm::cos(u) - (a + b * glm::cos(1.5f * u)) * glm::sin(u);
    dv.y = -1.5f * b * glm::sin(1.5f * u) * glm::sin(u) + (a + b * glm::cos(1.5f * u)) * glm::cos(u);
    dv.z = 1.5f * c * glm::cos(1.5f * u);

    const glm::vec3 q = glm::normalize( dv );
    const glm::vec3 qvn = glm::normalize( glm::vec3(q.y, -q.x, 0) );
    const glm::vec3 ww = glm::cross(q, qvn);

    glm::vec3 range;
    range.x = x + d * (qvn.x * glm::cos(v) + ww.x * glm::sin(v));
    range.y = y + d * (qvn.y * glm::cos(v) + ww.y * glm::sin(v));
    range.z = z + d * ww.z * glm::sin(v);
    return range;
}

VkVertexInputBindingDescription Mesh::Vertex::getBindingDescription() {
    VkVertexInputBindingDescription bindingDescription{
        .binding = 0,
        .stride = sizeof(Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX
    };

    return bindingDescription;
}

std::array<VkVertexInputAttributeDescription, 3> Mesh::Vertex::getAttributeDescriptions() {
    std::array<VkVertexInputAttributeDescription, 3> attributeDescriptions{
        {
            {
                .location = 0,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT,
                .offset = offsetof(Vertex, pos),
            },
            {
                .location = 1,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT,
                .offset = offsetof(Vertex, normal),
            },
            {
                .location = 2,
                .binding = 0,
                .format = VK_FORMAT_R32G32_SFLOAT,
                .offset = offsetof(Vertex, texCoord),
            }
        }
    };

    return attributeDescriptions;
}

Mesh Mesh::trefoil() {
    constexpr int SLICES = 128;
    constexpr int STACKS = 32;
    constexpr int VERTEX_COUNT = SLICES * STACKS;
    constexpr int INDEX_COUNT = VERTEX_COUNT * 6 + 1;

    Mesh mesh;
    mesh.vertices.reserve(VERTEX_COUNT);
    mesh.indices.reserve(INDEX_COUNT);

    constexpr float ds = 1.0f / SLICES;
    constexpr float dt = 1.0f / STACKS;

    // The upper bounds in these loops are tweaked to reduce the
    // chance of precision error causing an incorrect # of iterations.
    for (float s = 0; s < 1 - ds / 2; s += ds) {
        for (float t = 0; t < 1 - dt / 2; t += dt) {
            constexpr float E = 0.01f;
            const glm::vec3 p = evaluateTrefoil(s, t);
            const glm::vec3 u = evaluateTrefoil(s + E, t) - p;
            const glm::vec3 v = evaluateTrefoil(s, t + E) - p;
            const glm::vec3 n = glm::normalize( glm::cross(u, v) );

            mesh.vertices.push_back({
                .pos = p,
                .normal = n,
            });
        }
    }

    if (mesh.vertices.size() == VERTEX_COUNT*6)
        VulkanUtils::logger()->error( "Tessellation error vertex count == VERTEX_COUNT*6");

    uint16_t n = 0;
    for (uint16_t i = 0; i < SLICES; i++) {
        for (uint16_t j = 0; j < STACKS; j++) {
            // Index ordering has been reversed
            mesh.indices.push_back((n + j + STACKS) % VERTEX_COUNT);
            mesh.indices.push_back(n + (j + 1) % STACKS);
            mesh.indices.push_back(n + j);

            // Index ordering has been reversed
            mesh.indices.push_back((n + (j + 1) % STACKS + STACKS) % VERTEX_COUNT);
            mesh.indices.push_back((n + (j + 1) % STACKS) % VERTEX_COUNT);
            mesh.indices.push_back((n + j + STACKS) % VERTEX_COUNT);
        }
        n += STACKS;
    }

    if (n != VERTEX_COUNT)
        VulkanUtils::logger()->error( "Tessellation error n != VERTEX_COUNT ({} != {})", n, VERTEX_COUNT);
    if (mesh.indices.size() == INDEX_COUNT)
        VulkanUtils::logger()->error( "Tessellation error index count == INDEX_COUNT");

    return mesh;
}

Mesh Mesh::plane() {
    Mesh mesh;
    mesh.vertices = {
        {{0.5f, 0.0, 0.5f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f}},
        {{-0.5f, 0.0, 0.5f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f}},
        {{-0.5f, 0.0, -0.5f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f}},
        {{0.5f, 0.0, -0.5f}, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f}},
    };
    mesh.indices = {2, 1, 0, 3, 2, 0};
    return mesh;
}

Mesh Mesh::loadObj(const std::string& modelPath) {
    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    std::string warn;
    std::string err;

    if (!tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, modelPath.c_str())) {
        throw std::runtime_error(err);
    }

    Mesh mesh;
    std::unordered_map<Vertex, uint16_t> uniqueVertices{};

    for (const auto& shape : shapes) {
        for (const auto& index : shape.mesh.indices) {
            Vertex vertex{};

            vertex.pos = {
                attrib.vertices[3 * index.vertex_index + 0],
                attrib.vertices[3 * index.vertex_index + 1],
                attrib.vertices[3 * index.vertex_index + 2],
            };

            vertex.normal = {
                attrib.normals[3 * index.normal_index + 0],
                attrib.normals[3 * index.normal_index + 1],
                attrib.normals[3 * index.normal_index + 2],
            };

            if (!attrib.texcoords.empty()) {
                vertex.texCoord = {
                    attrib.texcoords[2 * index.texcoord_index + 0],
                    attrib.texcoords[2 * index.texcoord_index + 1]
                };
            }

            if (!uniqueVertices.contains(vertex)) {
                uniqueVertices[vertex] = static_cast<uint32_t>(mesh.vertices.size());
                mesh.vertices.push_back(vertex);
            }

            mesh.indices.push_back(uniqueVertices[vertex]);
        }
    }

    return mesh;
}

const std::vector<Mesh::Vertex>& Mesh::getVertices() const {
    return vertices;
}

const std::vector<uint16_t>& Mesh::getIndices() const {
    return indices;
}

std::size_t std::hash<Mesh::Vertex>::operator()(const Mesh::Vertex& vertex) const noexcept {
    const std::size_t h1 = std::hash<glm::vec3>{}(vertex.pos);
    const std::size_t h2 = std::hash<glm::vec3>{}(vertex.normal);
    const std::size_t h3 = std::hash<glm::vec2>{}(vertex.texCoord);
    return (h1 ^ h2 << 1) >> 1 ^ h3 << 1;
}
