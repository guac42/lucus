#ifndef LUCUS_CLUSTERHIERARCHY_H
#define LUCUS_CLUSTERHIERARCHY_H

#include <cstdint>
#include <glm/vec3.hpp>

#include "Mesh.h"


class ClusterHierarchy {
public:
    //***************************************************************************
    // GPU Structs - uploaded to SSBOs

    struct GpuGroup {
        glm::vec3 boundsCenter;
        float boundsRadius;
        float simplifiedError;  // clodGroup::simplified.error
        // This technically shouldn't need to be larger than int8
        int32_t depth;          // clodGroup::depth
        uint32_t _pad[2];
    };

    struct GpuCluster {
        uint32_t vertexOffset;
        uint32_t triangleOffset;
        uint8_t vertexCount;
        uint8_t triangleCount;

        // TODO: Could be better optimized to use unsigned value with 0xFF...
        int16_t refined;             // index into GpuGroup[], or -1
        uint32_t _pad0;

        glm::vec3 boundsCenter;     // clodBounds::center
        float boundsRadius;         // clodBounds::radius

        glm::vec3 coneAxis;
        uint32_t group;             // the group the cluster belongs to

        glm::vec3 coneApex;
        float coneCutoff;
    };

    //***************************************************************************
    // Methods

    static ClusterHierarchy fromMesh(const Mesh& mesh);

    [[nodiscard]] const std::vector<GpuCluster>& getClusters() const;
    [[nodiscard]] const std::vector<GpuGroup>& getGroups() const;
    [[nodiscard]] const std::vector<uint32_t>& getMeshletVertices() const;
    [[nodiscard]] const std::vector<uint8_t>& getMeshletTriangles() const;

private:
    // Best for NVIDIA hardware
    static constexpr size_t MAX_MESHLET_VERTICES = 64;      // Limited to 255 by cluster structure
    static constexpr size_t MAX_MESHLET_TRIANGLES = 126;    // Limited to 255 by cluster structure

    static_assert(MAX_MESHLET_VERTICES < 256, "MAX_MESHLET_VERTICES must be less than 256");
    static_assert(MAX_MESHLET_TRIANGLES < 256, "MAX_MESHLET_TRIANGLES must be less than 256");

    std::vector<GpuCluster> clusters;
    std::vector<GpuGroup>   groups;

    std::vector<uint32_t> meshletVertices;
    std::vector<uint8_t> meshletTriangles;
};



#endif //LUCUS_CLUSTERHIERARCHY_H
