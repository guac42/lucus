cmake_minimum_required(VERSION 4.0)
project(VulkanEngine)

find_package(Vulkan REQUIRED)
# Remaining dependencies are added in "deps" subdirectory

set(CMAKE_CXX_STANDARD 20)
set(SOURCE_FILES main.cpp
        VulkanEngine.cpp
        VulkanEngine.h
        Mesh.h
        Camera.hpp
        PerspectiveCamera.hpp
        ArcBallCamera.h
        VulkanUtils.hpp
        PipelineBuilder.cpp
        PipelineBuilder.h
        ShaderModule.cpp
        ShaderModule.h
        Mesh.cpp)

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

add_executable(${PROJECT_NAME} ${SOURCE_FILES} shaders)

target_link_libraries(${PROJECT_NAME}
        PRIVATE
            glfw
            Vulkan::Vulkan
            glm
            fmt::fmt
            spdlog
            freetype
)
