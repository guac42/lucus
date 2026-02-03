cmake_minimum_required(VERSION 4.0)
project(start)

set(CMAKE_CXX_STANDARD 20)
set(SOURCE_FILES main.cpp VulkanEngine.cpp
        VulkanEngine.h
        ShapeUtils.hpp
        Camera.hpp
        PerspectiveCamera.hpp
        ArcBallCamera.h)

find_package(Vulkan REQUIRED)
find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)

file(GLOB SHADER_FILES "./shaders/*.glsl")

add_custom_command(
        OUTPUT shaders
        COMMAND ./shaders/compileShaders.sh
        DEPENDS ${SHADER_FILES}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

include_directories(${Vulkan_INCLUDE_DIRS})
include_directories("./deps")

add_executable(${PROJECT_NAME} ${SOURCE_FILES} shaders)

target_link_libraries(${PROJECT_NAME} PRIVATE glfw Vulkan::Vulkan glm::glm)
