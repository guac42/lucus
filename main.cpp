#include "src/core/VulkanEngine.h"

#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

#include <spdlog/spdlog.h>

int main() {
    srand(1234);

    VulkanEngine engine;

    #ifndef NDEBUG
    spdlog::set_level(spdlog::level::debug);
    #endif

    spdlog::set_pattern("[%H:%M:%S.%e] [%n] [%^%l%$] %v");

    try {
        engine.run();
    } catch (const std::exception& e) {
        spdlog::critical(e.what());
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
