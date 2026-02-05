#ifndef START_SHAPEUTILS_H
#define START_SHAPEUTILS_H


#include <tiny_obj_loader.h>

#include <array>
#include <stdexcept>
#include <vector>

#include <glm/common.hpp>
#include <glm/vec3.hpp>
#include <vulkan/vulkan_core.h>


namespace ShapeUtils {
    struct Vertex {
        glm::vec3 pos;
        glm::vec3 normal;
        glm::vec2 texCoord;

        static VkVertexInputBindingDescription getBindingDescription() {
            VkVertexInputBindingDescription bindingDescription{};
            bindingDescription.binding = 0;
            bindingDescription.stride = sizeof(Vertex);
            bindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

            return bindingDescription;
        }

        static std::array<VkVertexInputAttributeDescription, 3> getAttributeDescriptions() {
            std::array<VkVertexInputAttributeDescription, 3> attributeDescriptions{};

            attributeDescriptions[0].binding = 0;
            attributeDescriptions[0].location = 0;
            attributeDescriptions[0].format = VK_FORMAT_R32G32B32_SFLOAT;
            attributeDescriptions[0].offset = offsetof(Vertex, pos);

            attributeDescriptions[1].binding = 0;
            attributeDescriptions[1].location = 1;
            attributeDescriptions[1].format = VK_FORMAT_R32G32B32_SFLOAT;
            attributeDescriptions[1].offset = offsetof(Vertex, normal);

            attributeDescriptions[2].binding = 0;
            attributeDescriptions[2].location = 2;
            attributeDescriptions[2].format = VK_FORMAT_R32G32_SFLOAT;
            attributeDescriptions[2].offset = offsetof(Vertex, texCoord);

            return attributeDescriptions;
        }
    };

    struct ShapeData {
        std::vector<Vertex> vertices;
        std::vector<uint16_t> indices;
    };

    ShapeData generateSphere(float radius, int latitudes, int longitudes);

    ShapeData loadModel(const std::string& modelPath);
}

inline ShapeUtils::ShapeData ShapeUtils::generateSphere(const float radius, const int latitudes, const int longitudes) {
    assert( radius > 0.0f );
    assert( latitudes > 1 );    // Minimum 2
    assert( longitudes > 2 );   // Minimum 3

    ShapeData sphere;

    const float lengthInv = 1.0f / radius;
    const float deltaLatitude = M_PI / latitudes;
    const float deltaLongitude = 2 * M_PI / longitudes;
    float latitudeAngle;
    float longitudeAngle;

    // Compute all vertices first except normals
    for (int i = 0; i <= latitudes; ++i) {
        latitudeAngle = M_PI / 2 - i * deltaLatitude; /* Starting -pi/2 to pi/2 */
        const float xz = radius * sinf(latitudeAngle);    /* r * sin(phi) */
        const float y = radius * cosf(latitudeAngle);     /* r * cos(phi )*/

        /*
         * We add (latitudes + 1) vertices per longitude because of equator,
         * the North pole and South pole are not counted here, as they overlap.
         * The first and last vertices have same position and normal, but
         * different tex coords.
         */
        for (int j = 0; j <= longitudes; ++j) {
            longitudeAngle = j * deltaLongitude;

            Vertex vertex{};
            vertex.pos.x = xz * cosf(longitudeAngle);       /* x = r * cos(phi) * cos(theta)  */
            vertex.pos.y = y;                               /* y = r * sin(phi) */
            vertex.pos.z = xz * sinf(longitudeAngle);       /* z = r * cos(phi) * sin(theta) */

            // normalized vertex normal
            vertex.normal.x = vertex.pos.x * lengthInv;
            vertex.normal.y = vertex.pos.y * lengthInv;
            vertex.normal.z = vertex.pos.z * lengthInv;

            sphere.vertices.push_back(vertex);
        }
    }

    /*
     *  Indices
     *  k1--k1+1
     *  |  / |
     *  | /  |
     *  k2--k2+1
     */
    unsigned int k1, k2;
    for(int i = 0; i < latitudes; ++i) {
        k1 = i * (longitudes + 1);
        k2 = k1 + longitudes + 1;
        // 2 Triangles per latitude block excluding the first and last longitudes blocks
        for(int j = 0; j < longitudes; ++j, ++k1, ++k2) {
            if (i != 0) {               sphere.indices.push_back(k1);
                sphere.indices.push_back(k2);
                sphere.indices.push_back(k1 + 1);
            }

            if (i != (latitudes - 1)) {
                sphere.indices.push_back(k1 + 1);
                sphere.indices.push_back(k2);
                sphere.indices.push_back(k2 + 1);
            }
        }
    }

    return sphere;
}

inline ShapeUtils::ShapeData ShapeUtils::loadModel(const std::string& modelPath) {
    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    std::string warn;
    std::string err;

    if (!tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, modelPath.c_str())) {
        throw std::runtime_error(err);
    }

    ShapeData shapeData;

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

            shapeData.vertices.push_back(vertex);
            shapeData.indices.push_back(shapeData.indices.size());
        }
    }
    return shapeData;
}


#endif //START_SHAPEUTILS_H
