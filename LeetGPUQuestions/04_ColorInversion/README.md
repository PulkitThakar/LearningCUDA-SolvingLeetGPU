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

We began with the most basic and intuitive solution based on the CUDA concepts we had learned so far. However, I later learned about CUDA's built-in `uchar4` type, which gives us another way to solve this problem.

`uchar4` is CUDA's built-in type for a group of four `unsigned char` values. `reinterpret_cast` is a C++ cast that lets us view the same memory through a different pointer type.

Together, they let us treat four packed RGBA bytes as one pixel—provided the memory is correctly aligned.

#### `uchar4`
CUDA provides vector types such as:

```cpp
uchar1
uchar2
uchar3
uchar4
```

A `uchar4` contains four 8-bit unsigned fields:

```cpp
uchar4 p;

p.x;  // first byte
p.y;  // second byte
p.z;  // third byte
p.w;  // fourth byte
```

For conventional RGBA storage, `[R, G, B, A]`, we can interpret the fields as:

```cpp
p.x = R;
p.y = G;
p.z = B;
p.w = A;
```

For example:

```cpp
uchar4 p = make_uchar4(10, 20, 30, 255);
```

represents one pixel with red 10, green 20, blue 30, and alpha 255.

#### `reinterpret_cast`

Suppose `image` points to a packed RGBA byte array:

```cpp
unsigned char* image;

// Memory:
// Pixel 0
// image[0] = R0, image[1] = G0, image[2] = B0, image[3] = A0
// Pixel 1
// image[4] = R1, image[5] = G1, image[6] = B1, image[7] = A1
```

Or, visually:

```text
Byte index:  0   1   2   3   4   5   6   7
Value:      R0  G0  B0  A0  R1  G1  B1  A1
Pixel:      ----pixel 0---  ---pixel 1----
```

When we write:

```cpp
uchar4* pixels = reinterpret_cast<uchar4*>(image);
```

we do **not** allocate a new array, copy the image, convert its data, or scan through every byte. Instead, we keep the same GPU memory address but change how the program views and indexes that memory:

```text
pixels[0]  // views image[0], image[1], image[2], image[3] as one uchar4
pixels[1]  // views image[4], image[5], image[6], image[7] as one uchar4
.
.
.
pixels[k]  // views image[4 * k] through image[4 * k + 3] as one uchar4
```
In other words, `pixels` is a typed view of the existing image buffer. The cast itself does not move or modify data.

> **Alignment note:** `uchar4` requires 4-byte alignment. This approach is appropriate when `image` points to a normally allocated, packed CUDA image buffer that is 4-byte aligned. Direct `unsigned char` indexing is more conservative when the function interface does not explicitly guarantee that alignment. “Conservative” here means choosing the approach with fewer hidden requirements.

### Final result

The kernel with the new solution can look as below. You can also find this in [solution-2.cu](solution-2.cu).

```cpp
__global__ void invert_kernel(unsigned char* image, int width, int height) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_pixels = width * height;

    if (pixel >= num_pixels) {
        return;
    }

    uchar4* pixels = reinterpret_cast<uchar4*>(image);

    uchar4 p = pixels[pixel];

    p.x = 255 - p.x;  // Invert red.
    p.y = 255 - p.y;  // Invert green.
    p.z = 255 - p.z;  // Invert blue.
    // p.w is alpha, so leave it unchanged.

    pixels[pixel] = p;
}
```

### Questions I asked

I am still learning CUDA, and that includes learning more C++ concepts along the way. Some readers may already know the answers to these questions, but I am including them because they helped me understand why this solution works.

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

## Solution #3:

Another way to invert the image is to treat every four-byte RGBA pixel as one 32-bit unsigned integer, extract its color channels with bitwise operations, invert red, green, and blue, preserve alpha, and pack the four channels back into a 32-bit value.

This is a useful exercise for learning packed data and bit manipulation. For this particular problem, direct `unsigned char` indexing is usually easier to read and has fewer assumptions, but the `uint32_t` approach is valid when the image memory is suitably aligned.

### What is `uint32_t`?

`uint32_t` is a fixed-width unsigned integer type:

- `u` means unsigned: it represents nonnegative integer values.
- `int` means integer.
- `32` means exactly 32 bits.
- 32 bits equals 4 bytes.
- `_t` is a common naming convention for “type.”

It comes from the C++ `<cstdint>` header. A `uint32_t` holds a value from 0 through \(2^{32} - 1\), or 0 through 4,294,967,295.

An RGBA pixel has four components:

```text
R, G, B, A
```

Each component is an 8-bit `unsigned char`, or one byte:

```text
1 byte R + 1 byte G + 1 byte B + 1 byte A = 4 bytes
```

Therefore, exactly one RGBA pixel fits into one `uint32_t`.

### RGBA in memory

The problem defines each pixel as four bytes stored in RGBA order:

```text
memory address:  +0  +1  +2  +3
byte role:        R   G   B   A
```

The bytes remain in this order in memory.

CUDA GPUs use little-endian representation. **Little-endian applies to the order of bytes in a multi-byte value; it does not reverse the order of bits inside each byte.**

For example, a red value of decimal 10 is one byte:

```text
00001010
```

That bit pattern remains `00001010` regardless of endianness. Endianness only matters when we combine multiple bytes into a value such as a 32-bit `uint32_t`.

The image buffer still stores its bytes in increasing memory-address order as:

```text
low memory address                                      high memory address
        R                    G                    B                    A
```

When CUDA reads those four bytes as a little-endian `uint32_t`, the byte at the lowest address (`R`) becomes the *least-significant byte* of that integer, and the byte at the highest address (`A`) becomes the *most-significant byte*.

If we write the `uint32_t` in the conventional numeric form—most-significant byte on the left and least-significant byte on the right—we see:

```text
0xAABBGGRR
```

Its bits are written as:

```text
AAAAAAAA BBBBBBBB GGGGGGGG RRRRRRRR
```

### Extracting a color channel

A channel occupies eight bits. We extract a channel in two steps:

1. Shift the desired byte into the lowest eight bit positions.
2. Apply a mask to keep only those eight bits.

The general pattern is:

```cpp
(p >> shift_amount) & 0xFFu
```

`0xFFu` is hexadecimal for unsigned decimal 255:

```text
0xFFu = 255u
```

As a 32-bit binary value, it is:

```text
00000000 00000000 00000000 11111111
```

The bitwise AND operator `&` retains only bits that are 1 in both operands. Therefore, AND-ing with `0xFFu` clears the upper 24 bits and retains only the lowest eight.

For example, green occupies bits 8–15:

```cpp
uint32_t green = (p >> 8) & 0xFFu;
```

Before shifting:

```text
AAAAAAAA BBBBBBBB GGGGGGGG RRRRRRRR
```

After shifting eight positions to the right:

```text
00000000 AAAAAAAA BBBBBBBB GGGGGGGG
```

After applying the mask:

```text
00000000 00000000 00000000 GGGGGGGG
```

The result is the numerical green value, from 0 through 255.

The four channel positions are:

```cpp
R = (p >>  0) & 0xFFu;
G = (p >>  8) & 0xFFu;
B = (p >> 16) & 0xFFu;
A = (p >> 24) & 0xFFu;
```

### Inverting RGB

Color inversion uses:

```cpp
inverted_channel = 255u - channel;
```

For example:

```text
0   becomes 255
10  becomes 245
128 becomes 127
255 becomes 0
```

We invert R, G, and B. We leave A unchanged.

### Why `255u` and `0xFFu`?

The suffix `u` means the literal is an `unsigned int`:

```cpp
255   // normally a signed int
255u  // an unsigned int

0xFF   // normally a signed int
0xFFu  // an unsigned int
```

The packed pixel `p` has type `uint32_t`, an unsigned integer type. Therefore, `255u` and `0xFFu` make the constants visibly match the unsigned type of the bitwise operations and packed-pixel arithmetic.

However, `255` is also completely correct in this particular problem:

```cpp
uint32_t r = 255 - ((p >> 0) & 0xFF);
```

The masked channel value is always in the range 0 through 255. Consequently, both forms always produce an answer in the range 0 through 255:

```text
255 - channel
255u - channel
```

There is no possible negative result and no unsigned underflow in this color-inversion operation. The `u` suffix is therefore a type-consistency and clarity choice here, not a correctness requirement.

Using `255u` is common in low-level bitwise code because it makes unsigned intent explicit. Using `255` is reasonable here if you prefer the simpler notation and understand that the channel has already been restricted to 0–255.


### Rebuilding the pixel

After extracting and inverting the channels, we combine the four 8-bit values back into one 32-bit pixel.

The **left-shift operator**, `<<`, moves a channel’s bits into the position it needs within the packed value. The **bitwise OR operator**, `|`, then combines the shifted channels. Because each channel occupies a different group of eight bits, they can be combined without overwriting one another.

I am intentionally leaving out the exact shifts and final bitwise expression so you can work through the reconstruction yourself.

### Final result
You can also find the below in (solution-3.cu)[solution-3.cu]
```cpp
#include <cstdint>

__global__ void invert_kernel(unsigned char* image, int width, int height) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_pixels = width * height;

    if (pixel >= num_pixels) {
        return;
    }

    // Treat the same buffer as an array of four-byte packed pixels.
    // This requires image to be 4-byte aligned.
    uint32_t* pixels = reinterpret_cast<uint32_t*>(image);

    const uint32_t p = pixels[pixel];

    // Extract and invert R, G, and B.
    const uint32_t r = 255u - ((p >>  0) & 0xFFu);
    const uint32_t g = 255u - ((p >>  8) & 0xFFu);
    const uint32_t b = 255u - ((p >> 16) & 0xFFu);

    // Extract alpha unchanged.
    const uint32_t a = (p >> 24) & 0xFFu;

    // Repack the inverted RGB channels and original alpha channel.
    pixels[pixel] = (a << 24) | (b << 16) | (g << 8) | r;
}
```

> **Note:** This uses `reinterpret_cast<uint32_t*>`, so `image` must be 4-byte aligned. Normal CUDA allocations are aligned, but direct byte-wise indexing remains the most conservative implementation when the interface only promises `unsigned char*`.