find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)

add_library(tiny_obj INTERFACE)

add_subdirectory(fmt EXCLUDE_FROM_ALL)
set(SPDLOG_FMT_EXTERNAL ON)
add_subdirectory(spdlog EXCLUDE_FROM_ALL)
add_subdirectory(freetype EXCLUDE_FROM_ALL)

set(MESHOPT_INSTALL OFF)
add_subdirectory(meshoptimizer EXCLUDE_FROM_ALL)

set(FASTGLTF_COMPILE_AS_CPP20 ON)
set(FASTGLTF_ENABLE_INSTALL OFF)
add_subdirectory(fastgltf EXCLUDE_FROM_ALL)

add_subdirectory(VulkanMemoryAllocator EXCLUDE_FROM_ALL)

target_include_directories(tiny_obj INTERFACE tiny_obj)