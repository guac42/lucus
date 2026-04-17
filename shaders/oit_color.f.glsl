#version 450

#include "include/oit_structs.glsl"

layout(early_fragment_tests) in;

// binding 0: head index image
layout(set = 0, binding = 0, r32ui) uniform restrict coherent uimage2D headIndexImage;
// binding 1: node buffer
layout(set = 0, binding = 1) restrict buffer NodeBuffer {
    OitNode oitNodes[];
};
// binding 2: opaque color
layout(set = 0, binding = 2) uniform sampler2D colorImage;

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outColor;

#define MAX_FRAGMENTS 20

void main() {
    OitNode frags[MAX_FRAGMENTS];
    int count = 0;

    // Get the index of the head of the list
    uint headIndex = imageLoad(headIndexImage, ivec2(gl_FragCoord.xy)).r;

    // Copy the linked list for this fragment into an array
    while (headIndex != 0xffffffff && count < MAX_FRAGMENTS) {
        frags[count] = oitNodes[headIndex];
        headIndex = frags[count].next;
        count++;
    }

    // Sort the array by depth (largest to smallest)

    // merge sort
    int i, j1, j2, k;
    int a, b, c;
    int step = 1;
    OitNode leftArray[MAX_FRAGMENTS/2];

    while (step <= count) {
        i = 0;
        while (i < count - step) {
            a = i;
            b = i + step;
            c = (i + step + step) >= count ? count : (i + step + step);

            for (k = 0; k < step; k++) {
                leftArray[k] = frags[a + k];
            }

            j1 = 0;
            j2 = 0;
            for (k = a; k < c; k++) {
                if (b + j1 >= c || (j2 < step && leftArray[j2].depth > frags[b + j1].depth))
                frags[k] = leftArray[j2++];
                else
                frags[k] = frags[b + j1++];
            }
            i += 2 * step;
        }
        step *= 2;
    }

    // Traverse the array and blend the colors

    // Get the nearest opaque fragment
    vec4 color = vec4(texture(colorImage, inUV).rgb, 1.0);
    for (int i = 0; i < count; i++) {
        color = mix( color, frags[i].color, frags[i].color.a);
    }

    // Output the final color
    outColor = color;
}
