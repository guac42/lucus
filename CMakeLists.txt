cmake_minimum_required(VERSION 3.22)
project(Lucus)

find_package(Vulkan REQUIRED)
# Remaining dependencies are added in "deps" subdirectory

set(CMAKE_CXX_STANDARD 20)
set(SOURCE_FILES main.cpp
        src/core/VulkanEngine.cpp
        src/core/VulkanEngine.h
        src/rendering/Mesh.h
        src/camera/Camera.hpp
        src/camera/PerspectiveCamera.hpp
        src/camera/ArcBallCamera.h
        src/utils/VulkanUtils.h
        src/utils/VulkanUtils.cpp
        src/rendering/PipelineBuilder.cpp
        src/rendering/PipelineBuilder.h
        src/core/ShaderModule.cpp
        src/core/ShaderModule.h
        src/rendering/Mesh.cpp
        src/rendering/VulkanBuffer.cpp
        src/rendering/VulkanBuffer.h
        src/rendering/VulkanImage.cpp
        src/rendering/VulkanImage.h
        src/rendering/FontRenderer.cpp
        src/rendering/FontRenderer.h
        src/rendering/descriptors/DescriptorAllocator.cpp
        src/rendering/descriptors/DescriptorAllocator.h
        src/rendering/descriptors/MeshRegistry.cpp
        src/rendering/descriptors/MeshRegistry.h
        src/rendering/descriptors/MaterialRegistry.cpp
        src/rendering/descriptors/MaterialRegistry.h
        src/rendering/descriptors/BindlessStructs.h
        src/rendering/descriptors/TextureRegistry.cpp
        src/rendering/descriptors/TextureRegistry.h
        src/rendering/descriptors/DescriptorWriter.cpp
        src/rendering/descriptors/DescriptorWriter.h
        src/utils/AveragedValue.h
        src/utils/Logger.cpp
        src/utils/Logger.h
        src/rendering/ClusterHierarchy.cpp
        src/rendering/ClusterHierarchy.h)

# Add other dependencies (glfw, glm, etc.)
add_subdirectory(deps)

file(GLOB SHADER_FILES "./shaders/*.glsl")
add_custom_command(
        OUTPUT shaders
        COMMAND ./shaders/compileShaders.sh
        DEPENDS ${SHADER_FILES}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

include_directories(${Vulkan_INCLUDE_DIRS})
include_directories("deps/meshoptimizer/demo")

add_executable(${PROJECT_NAME} ${SOURCE_FILES} shaders)

target_link_libraries(${PROJECT_NAME}
        PRIVATE
            glfw
            Vulkan::Vulkan
            glm
            fmt::fmt
            spdlog
            freetype
            GPUOpen::VulkanMemoryAllocator
            meshoptimizer
            fastgltf::fastgltf
)
