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

## Solution #2

Well, we began with the most basic and intuitive solution based on how we started learning CUDA. However, I learned and would like to share that there exists a new data type `uchar4` to solve this problem.

### New Concepts

`uchar4` is CUDA’s built-in type for a group of four unsigned char values; `reinterpret_cast` is a C++ cast that lets you view the same bytes through a different pointer type. Together, they are a convenient way to treat packed RGBA bytes as one pixel—but only when alignment is valid.

#### `uchar4`: one RGBA-sized value

CUDA defines vector types such as `uchar1`, `uchar2`, `uchar3`, and `uchar4`. A uchar4 contains four 8-bit unsigned fields:

```C++
uchar4 p;

p.x;  // first byte
p.y;  // second byte
p.z;  // third byte
p.w;  // fourth byte
```
For conventional RGBA `[R, G, B, A]` storage, you would interpret the members as:

```C++
p.x = R;
p.y = G;
p.z = B;
p.w = A;
```

So, this:
```C++
uchar4 p = make_uchar4(10, 20, 30, 255);
```
represents one pixel containing red 10, green 20, blue 30, alpha 255.

### `reinterpret_cast`

Suppose image points to this byte array:
```C++
unsigned char* image;

// Memory:
// image[0] = R0, image[1] = G0, image[2] = B0, image[3] = A0
// image[4] = R1, image[5] = G1, image[6] = B1, image[7] = A1
```
When you write:
```C++
uchar4* pixels = reinterpret_cast<uchar4*>(image);
```
you **do not** allocate a new array, convert the data, copy the image, or iterate through every byte.

You retain the same underlying GPU address, but change how indexing and dereferencing are interpreted:
```C++
pixels[0]  // bytes image[0] through image[3]
pixels[1]  // bytes image[4] through image[7]
pixels[k]  // bytes image[4*k] through image[4*k + 3]
```
It is therefore essentially a typed view over the existing buffer. A pointer-to-pointer `reinterpret_cast` does not itself change the represented address when alignment permits.

Therefore, the new way to write the kernel would look like:
```C++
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
```
You can also find this in [solution-2.cu](solution-2.cu).

### Questions I asked

I think I mentioned somewhere that I am in the process of learning. And that would include some of the concepts of C++ too. I am sure that some of you might already know the answers to the questions that I asked below

#### Does CUDA have uchar5, uchar6, etc.?

No. CUDA’s built-in vector types use component counts 1, 2, 3, and 4:

```C++
uchar1
uchar2
uchar3
uchar4
```
Apparently, the same pattern applies to other base types:

```C++
int1, int2, int3, int4
float1, float2, float3, float4
double1, double2, double3, double4
```
There is no built-in uchar5, uchar6, and so on. If you needed five or more values together, use:

- Separate variables,
- An array, such as unsigned char values[5], or
- Your own struct.

CUDA’s built-in vector-type definitions are supplied in CUDA headers, typically `vector_types.h`.

#### Is `unsigned char* image` a 1D vector representing an RGBA image?

Almost. It is more precise to call it a pointer, not a vector. It points to the first element of a one-dimensional contiguous array in GPU memory.

```C++
unsigned char* image;
```
means: `image` holds the GPU memory address of the first 8-bit unsigned value in the image buffer.

#### What does dereferencing mean?
A pointer stores an address, not the actual value. Dereferencing means following that address to read or write the value stored there. In C++, you normally use * to dereference a pointer.

```C++
int value = 42;
int* ptr = &value;  // ptr stores value's address

int copy = *ptr;    // dereference ptr: read 42
*ptr = 99;          // dereference ptr: write through the pointer
```
Afterward, value is 99.

In your CUDA code
This:
```C++
image[4 * pixel + i]
```
implicitly dereferences the pointer. Array indexing is effectively shorthand for:
```C++
*(image + 4 * pixel + i)
```
So:

```C++
image[4 * pixel + i] = 255 - image[4 * pixel + i];
```
means:

1. Start at the address stored in `image`.
2. Move forward `4 * pixel + i` bytes.
3. Dereference that address: read the color byte.
4. Subtract it from 255.
5. Dereference that same location again: write the inverted result.

Likewise, with the pixel view:

```C++
uchar4 p = pixels[pixel];
```
is conceptually:

```C++
uchar4 p = *(pixels + pixel);
```
It follows the pixels pointer to the address of pixel pixel, then reads those four bytes as one uchar4.

And in C/C++, indexing is a form of dereferencing combined with pointer arithmetic.:

```C++
unsigned char* image;
```
each element is one unsigned char, which is one byte. Therefore:

```C++
image[10]
```
means:

```C++
*(image + 10)
```
That is:

1. Take the base address stored in image.
2. Move forward 10 unsigned char elements—10 bytes in this case.
3. Dereference the resulting address: read or write the byte there.