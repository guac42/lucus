#include "DrawList.h"
#include "descriptors/MeshRegistry.h"
#include <algorithm>

static TransformData packTransform(const glm::mat4& m) {
    TransformData td;
    td.transform[0] = glm::vec4(m[0][0], m[1][0], m[2][0], m[3][0]); // row 0
    td.transform[1] = glm::vec4(m[0][1], m[1][1], m[2][1], m[3][1]); // row 1
    td.transform[2] = glm::vec4(m[0][2], m[1][2], m[2][2], m[3][2]); // row 2
    return td;
}

void DrawList::init(MaterialRegistry* materialRegistry) {
    this->materialRegistry = materialRegistry;
}

void DrawList::clear() {
    opaqueCommands.clear();
    transparentCommands.clear();
}

void DrawList::addCommand(const DrawCommand& cmd) {
    if (materialRegistry->isTransparent(cmd.materialIndex)) {
        transparentCommands.push_back(cmd);
    } else {
        opaqueCommands.push_back(cmd);
    }
}

std::vector<DrawCommand> DrawList::getOpaqueCommands() const {
    auto sorted = opaqueCommands;
    std::ranges::sort(sorted, [&](const DrawCommand& a, const DrawCommand& b) {
        return a.meshIndex < b.meshIndex;
    });
    return sorted;
}

std::vector<DrawCommand> DrawList::getTransparentCommands() const {
    auto sorted = transparentCommands;
    std::ranges::sort(sorted, [&](const DrawCommand& a, const DrawCommand& b) {
        return a.meshIndex < b.meshIndex;
    });
    return sorted;
}

std::vector<DrawGroup> DrawList::populate(
    const std::vector<DrawCommand>& commands,
    const MeshRegistry& meshRegistry,
    TransformData* transforms,
    DrawData* draws,
    uint32_t startOffset)
{
    std::vector<DrawGroup> groups;
    if (commands.empty()) return groups;

    for (uint32_t i = 0; i < static_cast<uint32_t>(commands.size()); ++i) {
        const auto& cmd = commands[i];
        const uint32_t absIdx = startOffset + i;
        const auto& alloc = meshRegistry.getMesh(cmd.meshIndex);

        transforms[absIdx] = packTransform(cmd.transform);
        draws[absIdx] = { cmd.materialIndex, absIdx, alloc.vertexOffset, cmd.flags };

        if (groups.empty() || groups.back().meshIndex != cmd.meshIndex) {
            groups.push_back({ cmd.meshIndex, cmd.materialIndex, absIdx, 1 });
        } else {
            groups.back().count++;
        }
    }
    return groups;
}
