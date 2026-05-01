#include "Mesh.h"

#include <meshoptimizer.h>
#include <fastgltf/core.hpp>
#include <fastgltf/types.hpp>
#include <fastgltf/tools.hpp>
#include <tiny_obj_loader.h>
#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>
#include <glm/gtc/constants.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/hash.hpp>

#include "../utils/Logger.h"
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

Mesh::Vertex::Vertex(const glm::vec3 pos, const glm::vec3 normal, const glm::vec2 texCoord) {
    this->pos = pos;
    this->normal = normal;
    texCoordX = texCoord.x;
    texCoordY = texCoord.y;
}

Mesh::Vertex::Vertex(const glm::vec3 pos, const glm::vec3 normal) : Vertex(pos, normal, glm::vec2(0.0f, 0.0f)) {}

VkVertexInputBindingDescription Mesh::Vertex::getBindingDescription() {
    VkVertexInputBindingDescription bindingDescription{
        .binding = 0,
        .stride = sizeof(Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX
    };

    return bindingDescription;
}

std::array<VkVertexInputAttributeDescription, 2> Mesh::Vertex::getAttributeDescriptions() {
    std::array<VkVertexInputAttributeDescription, 2> attributeDescriptions{
        {
            {
                .location = 0,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                .offset = offsetof(Vertex, pos),
            },
            {
                .location = 1,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                .offset = offsetof(Vertex, normal),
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

            mesh.vertices.push_back(Vertex(
                p,
                n
            ));
        }
    }

    if (mesh.vertices.size() == VERTEX_COUNT*6)
        LUCUS_ERROR( "Tessellation error vertex count == VERTEX_COUNT*6");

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
        LUCUS_ERROR( "Tessellation error n != VERTEX_COUNT ({} != {})", n, VERTEX_COUNT);
    if (mesh.indices.size() == INDEX_COUNT)
        LUCUS_ERROR( "Tessellation error index count == INDEX_COUNT");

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
                vertex.texCoordX = attrib.texcoords[2 * index.texcoord_index + 0];
                vertex.texCoordY = attrib.texcoords[2 * index.texcoord_index + 1];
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

Mesh Mesh::loadGltf(const std::filesystem::path& modelPath) {
    // Creates a Parser instance. Optimally, you should reuse this across loads, but don't use it
    // across threads. To enable extensions, you have to pass them into the parser's constructor.
    fastgltf::Parser parser;

    // The GltfDataBuffer class contains static factories which create a buffer for holding the
    // glTF data. These return Expected<GltfDataBuffer>, which can be checked if an error occurs.
    // The parser accepts any subtype of GltfDataGetter, which defines an interface for reading
    // chunks of the glTF file for the Parser to handle. fastgltf provides a few predefined classes
    // which inherit from GltfDataGetter, so choose whichever fits your usecase the best.
    auto data = fastgltf::GltfDataBuffer::FromPath(modelPath);
    if (data.error() != fastgltf::Error::None) {
        // The file couldn't be loaded, or the buffer could not be allocated.
        LUCUS_ERROR("Failed to open glTF file ({}): {}", modelPath.filename().string(), fastgltf::getErrorMessage(data.error()));
        throw std::runtime_error("Error opening glTF file.");
    }

    // This loads the glTF file into the gltf object and parses the JSON.
    // It automatically detects whether this is a JSON-based or binary glTF.
    // If you know the type, you can also use loadGltfJson or loadGltfBinary.
    auto asset = parser.loadGltf(data.get(), modelPath.parent_path(), fastgltf::Options::LoadExternalBuffers);
    if (const auto error = asset.error(); error != fastgltf::Error::None) {
        // Some error occurred while reading the buffer, parsing the JSON, or validating the data.
        LUCUS_ERROR("Failed to load glTF file: {}", fastgltf::getErrorMessage(error));
        throw std::runtime_error("Error loading glTF file.");
    }

    Mesh mesh;

    fastgltf::Asset gltf = std::move(asset.get());
    // TODO: Make this more adaptive
    assert(gltf.meshes.size() == 1);
    assert(gltf.meshes[0].primitives.size() == 1);
    assert(gltf.nodes.size() == 1);

    fastgltf::Primitive& modelPrimitive = gltf.meshes[0].primitives[0];

    std::vector<Vertex> primitiveVertices;
    std::vector<uint32_t> primitiveIndices;

    // INDICES
    const fastgltf::Accessor& indexAccessor = gltf.accessors[modelPrimitive.indicesAccessor.value()];
    primitiveIndices.reserve(indexAccessor.count);

    fastgltf::iterateAccessor<std::uint32_t>(gltf, indexAccessor, [&](const std::uint32_t idx) {
        primitiveIndices.push_back(idx);
    });

    // POSITION (REQUIRED)
    const fastgltf::Attribute* positionIt = modelPrimitive.findAttribute("POSITION");
    const fastgltf::Accessor& posAccessor = gltf.accessors[positionIt->accessorIndex];
    primitiveVertices.resize(posAccessor.count);

    fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(gltf, posAccessor, [&](fastgltf::math::fvec3 v, const size_t index) {
        primitiveVertices[index].pos = {v.x(), v.y(), v.z()};
    });

    // NORMAL (REQUIRED)
    const fastgltf::Attribute* normalIt = modelPrimitive.findAttribute("NORMAL");
    const fastgltf::Accessor& normalAccessor = gltf.accessors[normalIt->accessorIndex];
    if (primitiveVertices.size() != normalAccessor.count) {
        LUCUS_ERROR("Normal accessor count ({}) does not match position accessor count ({})", normalAccessor.count, primitiveVertices.size());
        throw std::runtime_error("Normal accessor count does not match position accessor count.");
    }

    fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(gltf, normalAccessor, [&](fastgltf::math::fvec3 v, const size_t index) {
        primitiveVertices[index].normal = {v.x(), v.y(), v.z()};
    });

    // TEXCOORD_0
    const fastgltf::Attribute* texcoordIt = modelPrimitive.findAttribute("TEXCOORD_0");
    if (texcoordIt != modelPrimitive.attributes.end()) {
        const fastgltf::Accessor& texcoordAccessor = gltf.accessors[texcoordIt->accessorIndex];
        if (primitiveVertices.size() != texcoordAccessor.count) {
            LUCUS_ERROR("Texcoord accessor count ({}) does not match position accessor count ({})", texcoordAccessor.count, primitiveVertices.size());
            throw std::runtime_error("Texcoord accessor count does not match position accessor count.");
        }

        fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec2>(gltf, texcoordAccessor, [&](fastgltf::math::fvec2 v, const size_t index) {
            primitiveVertices[index].texCoordX = v.x();
            primitiveVertices[index].texCoordY = v.y();
        });
    }

    // Best for Nvidia architectures
    const size_t maxVertices = 64;
    const size_t maxTriangles = 126;

    size_t maxMeshlets = meshopt_buildMeshletsBound(primitiveIndices.size(), maxVertices, maxTriangles);
    std::vector<meshopt_Meshlet> meshlets(maxMeshlets);
    std::vector<unsigned int> meshletVertices(primitiveIndices.size());
    std::vector<unsigned char> meshletTriangles(primitiveIndices.size());

    std::vector<uint32_t> primitiveVertexPositions;
    meshlets.resize(meshopt_buildMeshlets(&meshlets[0], &meshletVertices[0], &meshletTriangles[0],
                                          primitiveIndices.data(), primitiveIndices.size(),
                                          reinterpret_cast<const float*>(primitiveVertices.data()), primitiveVertices.size(), sizeof(Vertex),
                                          maxVertices, maxTriangles, 0.f));

    // Optimize each meshlet's micro index buffer/vertex layout individually
    for (auto& meshlet : meshlets) {
        // TODO: benchmark experimental optimization using meshopt_optimizeMeshletLevel (below is equivalent to level 0)
        meshopt_optimizeMeshlet(&meshletVertices[meshlet.vertex_offset], &meshletTriangles[meshlet.triangle_offset], meshlet.triangle_count, meshlet.vertex_count);
    }

    // Trim the meshlet data to minimize waste for meshletVertices/meshletTriangles
    {
        const meshopt_Meshlet& last = meshlets.back();
        meshletVertices.resize(last.vertex_offset + last.vertex_count);
        meshletTriangles.resize(last.triangle_offset + last.triangle_count * 3);
    }

    for (const meshopt_Meshlet& meshlet : meshlets) {
        meshopt_Bounds bounds = meshopt_computeMeshletBounds(
            &meshletVertices[meshlet.vertex_offset],
            &meshletTriangles[meshlet.triangle_offset],
            meshlet.triangle_count,
            reinterpret_cast<const float*>(primitiveVertices.data()),
            primitiveVertices.size(),
            sizeof(Vertex)
        );

        mesh.meshlets.push_back({
            .boundingSphere = {bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius},

            .coneApex = {bounds.cone_apex[0], bounds.cone_apex[1], bounds.cone_apex[2]},
            .coneCutoff = bounds.cone_cutoff,

            .coneAxis = {bounds.cone_axis[0], bounds.cone_axis[1], bounds.cone_axis[2]},

            .meshletVerticesOffset = meshlet.vertex_offset,
            .meshletTriangleOffset = meshlet.triangle_offset,
            .meshletVerticesCount = meshlet.vertex_count,
            .meshletTriangleCount = meshlet.triangle_count,
        });
    }

    mesh.vertices = std::move(primitiveVertices);
    mesh.indices = std::move(primitiveIndices);

    mesh.meshletVertices = std::move(meshletVertices);
    mesh.meshletTriangles = std::move(meshletTriangles);

    return mesh;
}

const std::vector<Mesh::Vertex>& Mesh::getVertices() const {
    return vertices;
}

const std::vector<uint32_t>& Mesh::getIndices() const {
    return indices;
}

const std::vector<uint32_t>& Mesh::getMeshletVertices() const {
    return meshletVertices;
}

const std::vector<uint8_t>& Mesh::getMeshletTriangles() const {
    return meshletTriangles;
}

const std::vector<Mesh::Meshlet>& Mesh::getMeshlets() const {
    return meshlets;
}

std::size_t std::hash<Mesh::Vertex>::operator()(const Mesh::Vertex& vertex) const noexcept {
    const std::size_t h1 = std::hash<glm::vec3>{}(vertex.pos);
    const std::size_t h2 = std::hash<glm::vec3>{}(vertex.normal);
    const std::size_t h3 = std::hash<glm::vec2>{}({vertex.texCoordX, vertex.texCoordY});
    return (h1 ^ h2 << 1) >> 1 ^ h3 << 1;
}
