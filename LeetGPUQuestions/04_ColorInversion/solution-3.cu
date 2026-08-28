#include <cuda_runtime.h>
#include <stdint.h>

__global__ void invert_kernel(unsigned char* image, int width, int height) {
    int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= width * height)
        return;
    
    uint32_t* pixels = reinterpret_cast<uint32_t*>(image);
    uint32_t p = pixels[pixel];

    uint32_t r = 255u - ((p >> 0) & 0xFFu);
    uint32_t g = 255u - ((p >> 8) & 0xFFu);
    uint32_t b = 255u - ((p >> 16) & 0xFFu);
    uint32_t a = (p >> 24) & 0xFFu; // Preserve alpha channel

    pixels[pixel] = (a << 24) | (b << 16) | (g << 8) | r;

}
// image_input, image_output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(unsigned char* image, int width, int height) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (width * height + threadsPerBlock - 1) / threadsPerBlock;

    invert_kernel<<<blocksPerGrid, threadsPerBlock>>>(image, width, height);
    cudaDeviceSynchronize();
}
