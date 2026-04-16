#version 450

#include "include/global_set.glsl"

layout(early_fragment_tests) in;

layout(set = 1, binding = 0) uniform sampler2D samplerPosition;
layout(set = 1, binding = 1) uniform sampler2D samplerNormal;
layout(set = 1, binding = 2) uniform sampler2D samplerAlbedo;
layout(set = 1, binding = 3) uniform sampler2D samplerDepth;

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outColor;

void main() {
    vec4 posSample = texture(samplerPosition, inUV);

    // TODO: Is there a better way?
    if (posSample.z == 0.0) {
        discard;
    }

    vec4 normalSample = texture(samplerNormal, inUV); // normal.xyz + shininess
    vec4 fragAlbedo = texture(samplerAlbedo, inUV); // albedo.rgb + specular factor
    vec3 fragPos = posSample.xyz;
    vec3 fragNormal = normalSample.xyz;

    vec3 N = normalize(fragNormal);
    vec3 V = normalize(globals.camera - fragPos);
    vec3 L = normalize(-globals.lightDir);

    float diff = max(dot(N, L), 0.0);
    vec3  R    = reflect(-L, N);
    float spec = pow(max(dot(V, R), 0.0), normalSample.a);

    vec3 ambient  = 0.1 * fragAlbedo.rgb;
    vec3 diffuse  = globals.lightColor * diff * fragAlbedo.rgb;
    vec3 specular = globals.lightColor * spec * fragAlbedo.a;

    outColor = vec4(ambient + diffuse + specular, 1.0);
}
