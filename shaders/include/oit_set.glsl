// Oit set (set 1) declarations

// binding 0: node count SBO
layout(set = 1, binding = 0) restrict buffer OitSBO {
    uint count;
    uint maxCount;
} oitSBO;

// binding 1: head index image
layout(set = 1, binding = 1, r32ui) uniform restrict coherent uimage2D headIndexImage;

// binding 2: node buffer
layout(set = 1, binding = 2) restrict buffer NodeBuffer {
    OitNode oitNodes[];
};
