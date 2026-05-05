# Final Project - Holy Meshlets

![bunny lods](BunnyLods.png "Bunny LODs")

## Author
- **Name:** Brian Luzar
- **Github:** [Github](https://github.com/guac42)
- **Email:** brianluzar05@gmail.com, brian_luzar@mines.edu

## Notes
- Running this project requires support for:
  - The `VK_EXT_mesh_shader` extension with task and mesh shaders
  - 16-bit integers in shader code
  - 8-bit integers in shader code
  - 16-bit storage buffer access in shader code
  - 8-bit storage buffer access in shader code
  - and some other descriptor features (all enabled features can be found in `src/core/VulkanEngine.cpp:452` `void createLogicalDevice()`)
- Running the project in debug mode outputs some useful hardware information.
- Performance details
  - This scene drawn with vertex shaders and instancing on my machine ran at 13.5ms a frame
  - Using mesh shaders with meshlet and cone culling the scene ran at 10.0ms a frame
  - Using task and mesh shaders with the above and dynamic-continuous LOD the scene ran at 0.7ms a frame (that's a ~20x speedup!)
- The number of triangles in the top-left corner notes the number of triangles when all objects are at the highest detail LOD
- The number of draw calls in the top-left corner notes the number of `vkCmdDraw*` calls
- Rather than using discrete LODs, meshlets are grouped and simplified to build a meshlet hierarchy. This means that LOD
level is not constant across a mesh and can vary to meet the required pixel error threshold. This can be seen using the `3` debug mode.
- This project implements frustum culling on a meshlet level. This means that rather than "not drawing" objects that are entirely outside the camera's frustum,
their meshlets are culled individually. This is technically not the most efficient way to do this. Ideally, we would do preliminary culling
in a compute shader and then dispatch mesh tasks using indirect dispatch from the compute shader, which then perform the meshlet culling.
- Because mesh shaders output raw primitives, we have to do backface culling ourselves. This comes in the form of [cluster cone culling](https://zeux.io/2023/04/28/triangle-backface-culling/).
- This project uses dynamic rendering rather than traditional vulkan render passes

## Build Instructions
- The project folder includes most dependencies, except for glfw3, glm, and the Vulkan SDK.
- To build the project open the project folder in CLion and run the `Lucus` target.
- Or...

Build the project with CMake:
```bash
cmake -DCMAKE_BUILD_TYPE=Debug -G Ninja -S . -B ./cmake-build-debug
cmake --build ./cmake-build-debug --target Lucus -j 18
```
Then, run the project:
```bash
./cmake-build-debug/Lucus
```

## Usage Instructions
- Click and drag to rotate the camera.
- Use the mouse wheel to zoom in and out.
- Use `1` through `3` to toggle debug modes
  1. `1` - Normal drawing (no debug)
  2. `2` - Meshlet drawing, gives each meshlet with in a mesh a unique color
  3. `3` - LOD drawing, colors the meshlets based on their LOD level (purple shades having the highest detail and red shades having the lowest detail)
- View modes use `F1` through `F3` to toggle. Primary window is the whole window, secondary window is the PIP window.
  1. `F1`
     - Primary window: Normal
     - Secondary window: Nothing (not visible)
  2. `F2`
      - Primary window: Secondary view of the culled scene (using the culling camera's view)
      - Secondary window: Frozen culling camera's view
  3. `F3`
      - Primary window: Frozen culling camera's view
      - Secondary window: Secondary view of the culled scene (using the culling camera's view)
- Use `n` and `m` to decrease and increase the pixel error respectively.
- Press `Esc` or `q` to exit the application.
