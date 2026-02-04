#include "VulkanEngine.h"

#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

#include <spdlog/spdlog.h>

int main() {
    VulkanEngine engine;

    spdlog::set_pattern("[%H:%M:%S.%e] [%n] [%^%l%$] %v");

    try {
        engine.run();
    } catch (const std::exception& e) {
        spdlog::critical(e.what());
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
