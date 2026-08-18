# [Color Inversion](https://leetgpu.com/challenges/color-inversion)

> **NOTE**: We have covered the basics of GPU programming in [Vector Addition](../01_VectorAddition/README.md). That would be a good place to start before going through this solution.

I always recommend going through the problem description before diving into this document.

## Solving

The problem is a classic example of flattening a 3D matrix into a 1D vector.

The intuition behind calculating the index of an element in 3D matrix in its respective 1D vector is a bit tricky but is nothing more than an extension to how we would do it for a 2D matrix.

The length of a 1D vector would be `depth * height * width`. To revise: for an element `[i, j]` in 2D matrix: we would calculate the index in 1D as `i * width + j`. Extending this to 3D, an element `[i, j, k]` would be flattened as `i * height * width + j * width + k`.

For the color inversion kernel, we apply the same idea to a 2D image stored as a flat pixel array. Each thread computes a unique `pixel` index using `blockIdx.x * blockDim.x + threadIdx.x`, which means every thread handles one pixel. The `if (pixel < width * height)` check keeps extra threads from writing past the image boundary, and `4 * pixel + i` jumps to the pixel's RGBA bytes. The loop then inverts only the red, green and blue channels, while leaving alpha alone.

```C++
__global__ void invert_kernel(unsigned char* image, int width, int height) {
    int pixel = blockIdx.x * blockDim.x + threadIdx.x;

    if(pixel < width*height) {
        for(int i = 0; i < 3; i++)
            image[4 * pixel + i] = 255 - image[4 * pixel + i];
    }
}
```

Keep in mind that we have to save the image in the original vector `image`

## Putting all together

also found in [solution.cu](solution.cu) file.

```C++
#include <cuda_runtime.h>

__global__ void invert_kernel(unsigned char* image, int width, int height) {
    int pixel = blockIdx.x * blockDim.x + threadIdx.x;

    if(pixel < width*height) {
        for(int i = 0; i < 3; i++)
            image[4 * pixel + i] = 255 - image[4 * pixel + i];
    }
}
// image_input, image_output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(unsigned char* image, int width, int height) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (width * height + threadsPerBlock - 1) / threadsPerBlock;

    invert_kernel<<<blocksPerGrid, threadsPerBlock>>>(image, width, height);
    cudaDeviceSynchronize();
}
```