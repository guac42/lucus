# A3 - The big one

## Notes
- All parts use a bindless descriptor set approach with dynamic rendering
- Some of the parts were tested on a warm GPU while others were tested on a cold GPU. I forgot to keep this consistent :/
- The intance count is hard coded :( at line 35 in src/core/VulkanEngine.h (default 1,000)
- The trefoils are split 50/50 between the two materials

## Usage Instructions
- Click and drag to rotate the camera.
- Use the mouse wheel to zoom in and out.
- Use `1` through `3` to switch drawing methods
- Press `d` to toggle the dancing effect
- Press `Esc` or `q` to exit the application.

## Part 1
### Stats
**Instances:** 12,000

**GPU time (stable):** 13.8ms

**CPU time (stable):** 15.5ms

**Triangles per frame:** 98,304,002

**Triangles per second:** $98{,}304{,}002\text{tris} / 0.0155\text{s} = 6{,}342{,}193{,}667\frac{\text{tris}}{\text{s}}$

## Part 2A
### Stats
**Instances:** 12,000

**GPU time (stable):** 17.4ms

**CPU time (stable):** 18.6ms

**Triangles per frame:** 98,304,002

**Triangles per second:** $98{,}304{,}002\text{tris} / 0.0186\text{s} = 5{,}285{,}161{,}397\frac{\text{tris}}{\text{s}}$

**How does this value compare to Part I?  Why?**

This value is noticeably lower than Part I. I'm honestly thrown off by this and spent a lot of time trying to figure out why. I have a few ideas: 
1. The cost of doing Blinn-Phong shading in forward shading is around the same as the overhead of reading and writing from the geometry buffers.
2. Perhaps I haven't set up some parts of the pipelines properly (color attachments, memory barriers, etc.), and am I missing out on some driver optimizations.
3. The bindless approach could be the bottleneck, with high instance counts. I haven't tested this yet, but it's next on my list. Each instance does have its own 4x3 transform matrix. Bindless also involves buffer indexing in both the vertex and fragment shaders of the geometry pipeline.

## Part 2B
Uses an opaque pass with forward shading and two OIT passes (depth and color) for transparent objects. The OIT depth pass performs a depth test using the opaque depth output from the forward pass. Everything else follows traditional OIT techniques. The OIT max fragments are set to 20.

### Stats
**Instances:** 10,000

**GPU time (stable):** 14.7ms

**CPU time (stable):** 16.5ms

**Triangles per frame:** 81,920,002

**Triangles per second:** $81{,}920{,}002\text{tris} / 0.0165\text{s} = 4{,}964{,}848{,}606\frac{\text{tris}}{\text{s}}$

**How does this value compare to Part I & Part II.A?  Why?**

This value is lower than Part I and Part II.A, which is expected. This is because this is a 3-pass method, performing forward shading on the opaque pass. The OIT depth pass also involves atomic swap operations which can be expensive. The OIT color pass does fragment sorting, which can be very expensive if the frame is full of layered transparent objects. This part could possibly be improved with deferred shading for the opaque pass. The 3 passes currently implemented run one after another, but with deferred shading the deferred lighting pass and OIT depth pass could be performed at the same time.

## Part 3
Measurements taken with OIT on and the dancing effect on.

**Instances:** 9,000

**GPU time (stable):** 15.1ms

**CPU time (stable):** 18.6ms

**Triangles per frame:** 73,728,002

**Triangles per second:** $73{,}728{,}002\text{tris} / 0.0186\text{s} = 3{,}963{,}871{,}075\frac{\text{tris}}{\text{s}}$

**How does this value compare to Part I and Part II?  Why?**

This value is lower than Part I and Part II, because there is another compute pass before the draw passes to update the instance transforms. This compute pass must finish completely before any draw passes can begin, therefore adding direct overhead to the frame time.
