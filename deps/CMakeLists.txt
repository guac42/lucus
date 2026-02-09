find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)

add_library(tiny_obj INTERFACE)

add_subdirectory(spdlog EXCLUDE_FROM_ALL)

target_include_directories(tiny_obj INTERFACE tiny_obj)