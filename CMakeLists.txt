cmake_minimum_required(VERSION 4.0)
include(ExternalProject)
project(VulkanEngine)

set(CMAKE_CXX_STANDARD 20)
set(STAGING_DIR "${CMAKE_BINARY_DIR}/staging")
set(SOURCE_FILES main.cpp VulkanEngine.cpp
        VulkanEngine.h
        ShapeUtils.hpp
        Camera.hpp
        PerspectiveCamera.hpp
        ArcBallCamera.h
        VulkanEngineUtils.hpp)

find_package(Vulkan REQUIRED)
find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)

ExternalProject_Add(spdlog
        PREFIX spdlog
        SOURCE_DIR ${PROJECT_SOURCE_DIR}/deps/spdlog
        CMAKE_ARGS -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
        -DCMAKE_INSTALL_PREFIX=${STAGING_DIR}
        -DSPDLOG_BUILD_SHARED=OFF
)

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

add_dependencies(${PROJECT_NAME} spdlog)

target_include_directories(${PROJECT_NAME}
        PUBLIC ${STAGING_DIR}/include/
)

target_link_libraries(${PROJECT_NAME}
        PRIVATE glfw Vulkan::Vulkan glm::glm
)
