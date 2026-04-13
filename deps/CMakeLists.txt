find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)

add_library(tiny_obj INTERFACE)

add_subdirectory(fmt EXCLUDE_FROM_ALL)
set(SPDLOG_FMT_EXTERNAL ON)
add_subdirectory(spdlog EXCLUDE_FROM_ALL)
add_subdirectory(freetype EXCLUDE_FROM_ALL)

add_subdirectory(VulkanMemoryAllocator EXCLUDE_FROM_ALL)

target_include_directories(tiny_obj INTERFACE tiny_obj)