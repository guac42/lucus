#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

#include "src/utils/Logger.h"
#include "src/core/VulkanEngine.h"

int main() {
    srand(1234);

    LUCUS_LOGGER_INIT;

    VulkanEngine engine;

    try {
        engine.run();
    } catch (const std::exception& e) {
        spdlog::critical(e.what());
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
