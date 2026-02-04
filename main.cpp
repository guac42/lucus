#include "VulkanEngine.h"

#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

#include <spdlog/spdlog.h>

int main() {
    spdlog::set_level(spdlog::level::trace);

    VulkanEngine engine;

    try {
        engine.run();
    } catch (const std::exception& e) {
        spdlog::critical(e.what());
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
