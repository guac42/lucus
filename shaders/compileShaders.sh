#!/bin/bash

# Compiles shader files in the same directory with file names in the form '<name>.<stage descriptor>.glsl'

spvTarget="spv1.5"
envTarget="vulkan1.3"

dir=${0%/*}
shaders=$(ls "${dir}"/*.glsl)

compileShader() {
  shaderPath="$1"
  shaderNoExt=${shaderPath%.glsl}
  shaderName=${shaderNoExt##*/}
  stageDescriptor=${shaderName##*.}
  shaderOut="${shaderNoExt}.spv"

  case "$stageDescriptor" in
    v)
      stage="vertex"
      ;;
    f)
      stage="fragment"
      ;;
    tc)
      stage="tesscontrol"
      ;;
    te)
      stage="tesseval"
      ;;
    g)
      stage="geometry"
      ;;
    comp)
      stage="compute"
      ;;
    mesh)
      stage="mesh"
      ;;
    task)
      stage="task"
      ;;
    *)
      echo "Unrecognized shader stage descriptor: $stageDescriptor"
      return 1
      ;;
  esac

  glslc -O -fshader-stage="$stage" "$shaderPath" -o "$shaderOut" --target-spv="$spvTarget" --target-env="$envTarget"
}

for shader in ${shaders}; do
  compileShader "$shader"
done
