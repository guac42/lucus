#include "ClusterHierarchy.h"

#include <meshoptimizer.h>

#define CLUSTERLOD_IMPLEMENTATION
#include <clusterlod.h>

ClusterHierarchy ClusterHierarchy::fromMesh(const Mesh& mesh) {
    ClusterHierarchy hierarchy;

    const float nrm_weight = 0.5f;
    const float attr_weights[3] = {nrm_weight, nrm_weight, nrm_weight};

    const clodMesh meshDetails{
        .indices = mesh.getIndices().data(),
        .index_count = mesh.getIndices().size(),

        .vertex_count = mesh.getVertices().size(),

        .vertex_positions = reinterpret_cast<const float*>(mesh.getVertices().data()),
        .vertex_positions_stride = sizeof(Mesh::Vertex),

        .vertex_attributes = reinterpret_cast<const float*>(&mesh.getVertices().data()[0].normal),
        .vertex_attributes_stride = sizeof(Mesh::Vertex),

        .vertex_lock = nullptr,

        .attribute_weights = attr_weights,
        .attribute_count = 3,



        .attribute_protect_mask = 0,
    };

    clodConfig config = clodDefaultConfig(MAX_MESHLET_TRIANGLES);
    config.max_vertices = MAX_MESHLET_VERTICES;

    clodBuild(config, meshDetails, [&](clodGroup group, const clodCluster* clusters, size_t clusterCount) -> int {
        // Assign this group an id — just the current index into our groups array
        const int groupId = static_cast<int>(hierarchy.groups.size());

        GpuGroup g{
            .boundsCenter = {group.simplified.center[0], group.simplified.center[1], group.simplified.center[2]},
            .boundsRadius = group.simplified.radius,
            .simplifiedError = group.simplified.error,
            .depth = group.depth,
        };
        hierarchy.groups.push_back(g);

        for (size_t i = 0; i < clusterCount; i++) {
            const clodCluster& cluster = clusters[i];
            GpuCluster c;

            c.vertexOffset = static_cast<uint32_t>(hierarchy.meshletVertices.size());
            c.triangleOffset = static_cast<uint32_t>(hierarchy.meshletTriangles.size());
            c.vertexCount = static_cast<uint32_t>(cluster.vertex_count);
            c.triangleCount = static_cast<uint32_t>(cluster.index_count / 3);

            // Convert flat global indices into meshlet-local vertices[] + triangles[]
            std::vector<uint32_t> localVerts(cluster.vertex_count);
            std::vector<uint8_t>  localTris(cluster.index_count);
            clodLocalIndices(localVerts.data(), localTris.data(),
                             cluster.indices, cluster.index_count);

            hierarchy.meshletVertices.insert(hierarchy.meshletVertices.end(), localVerts.begin(), localVerts.end());
            hierarchy.meshletTriangles.insert(hierarchy.meshletTriangles.end(), localTris.begin(), localTris.end());

            // Bounds for spatial culling
            c.boundsCenter = {cluster.bounds.center[0], cluster.bounds.center[1], cluster.bounds.center[2]};
            c.boundsRadius = cluster.bounds.radius;
            c.group = groupId;

            // TODO: Better error handling
            assert(cluster.refined <= std::numeric_limits<int16_t>::max());
            c.refined       = cluster.refined;  // -1 for base geometry, group id for coarser clusters

            // Cone culling data — computed from the cluster's geometry
            meshopt_Bounds mb = meshopt_computeClusterBounds(
                cluster.indices, cluster.index_count,
                meshDetails.vertex_positions, meshDetails.vertex_count, meshDetails.vertex_positions_stride);

            c.coneAxis = {mb.cone_axis[0], mb.cone_axis[1], mb.cone_axis[2]};
            c.coneApex = {mb.cone_apex[0], mb.cone_apex[1], mb.cone_apex[2]};
            c.coneCutoff = mb.cone_cutoff;

            hierarchy.clusters.push_back(std::move(c));
        }

        return groupId; // returned value becomes clodCluster::refined for parent clusters
    });

    return hierarchy;
}

const std::vector<ClusterHierarchy::GpuCluster>& ClusterHierarchy::getClusters() const {
    return clusters;
}

const std::vector<ClusterHierarchy::GpuGroup>& ClusterHierarchy::getGroups() const {
    return groups;
}

const std::vector<uint32_t>& ClusterHierarchy::getMeshletVertices() const {
    return meshletVertices;
}

const std::vector<uint8_t>& ClusterHierarchy::getMeshletTriangles() const {
    return meshletTriangles;
}
