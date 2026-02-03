#include <iostream>

#include "VulkanEngine.h"

#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

int main() {
    VulkanEngine engine;

    try {
        engine.run();
    } catch (const std::exception& e) {
        std::cerr << "[FATAL]: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
