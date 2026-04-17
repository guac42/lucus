#ifndef LUCUS_DRAWLIST_H
#define LUCUS_DRAWLIST_H

#include "descriptors/BindlessStructs.h"
#include <glm/glm.hpp>
#include <vector>
#include <cstdint>

#include "descriptors/MaterialRegistry.h"

class MeshRegistry;

struct DrawCommand {
    uint32_t  meshIndex;
    uint32_t  materialIndex;
    glm::mat4 transform;
    uint32_t  flags{};
};

struct DrawGroup {
    uint32_t meshIndex;
    uint32_t materialIndex;   // representative material (first command in group)
    uint32_t drawDataOffset;  // index of first entry in the SSBO
    uint32_t count;
};

class DrawList {
public:
    void init(MaterialRegistry* materialRegistry);

    void clear();
    void addCommand(const DrawCommand& cmd);

    [[nodiscard]] std::vector<DrawCommand> getOpaqueCommands() const;
    [[nodiscard]] std::vector<DrawCommand> getTransparentCommands() const;

    static std::vector<DrawGroup> populate(
        const std::vector<DrawCommand>& commands,
        const MeshRegistry& meshRegistry,
        TransformData* transforms,
        DrawData* draws,
        uint32_t startOffset);

private:
    MaterialRegistry* materialRegistry = nullptr;
    std::vector<DrawCommand> opaqueCommands;
    std::vector<DrawCommand> transparentCommands;
};

#endif //LUCUS_DRAWLIST_H
