#include <cuda_runtime.h>

__global__ void invert_kernel(unsigned char* image, int width, int height) {
    int pixel = blockIdx.x * blockDim.x + threadIdx.x;

    if(pixel >= width*height) return;
    
    uchar4* pixels = reinterpret_cast<uchar4*>(image);
    
    uchar4 p = pixels[pixel];
    p.x = 255 - p.x;
    p.y = 255 - p.y;
    p.z = 255 - p.z;
    // p.w is alpha pixel - not to be changed
    pixels[pixel] = p;
    
}
// image_input, image_output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(unsigned char* image, int width, int height) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (width * height + threadsPerBlock - 1) / threadsPerBlock;

    invert_kernel<<<blocksPerGrid, threadsPerBlock>>>(image, width, height);
    cudaDeviceSynchronize();
}