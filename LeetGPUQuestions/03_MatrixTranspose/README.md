# [Matrix Transpose](https://leetgpu.com/challenges/matrix-transpose)

> **NOTE**: We have covered the basics of GPU programming in [Vector Addition](../01_VectorAddition/README.md). That would be a good place to start before going through this solution.

Go through the problem description before diving into the solution.

## Solving

The challenge description includes the explanantion of what matrix transpose is. In simple terms, you have to convert the respective columns to rows and the rows to columns.

Based on this let us calculate the tids:

```C++
__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
}

```

The intuition behind this calculation is better explained in [Matrix Multiplication](../02_MatrixMultiplication/README.md).

Continuing to solve the challenge, the calculated row and column can be referred to as the input's row and column. Therefore, for the output, this would be flipped. The signature of the kernel also includes `rows` and `cols`. This will be used for validation that the calculated row and column are less that the total rows and columns of the input. If not, it would lead to out of index issues.

Such validations are mainly used to make a thread dead. I might have explained this in one of the earlier problems. If not, not all threads need to be put to work. It could be that more threads were assigned to work than required or that we simply chose to perform the calculation to only certain elements of the data. We make the thread not do any work and basically skip the work with such validations / if blocks.

```C++
__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if(row < rows and col < cols) {
        output[col * rows + row] = input[row * cols + col];
    }
}

```

`input` and `output` are float pointers and hence we require simple math to flatten the matrices. The explanation to this flattening can be found in  [Matrix Multiplication](../02_MatrixMultiplication/README.md).

## Putting all together

also found in [solution.cu](solution.cu) file.

```C++
#include <cuda_runtime.h>

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if(row < rows and col < cols) {
        output[col * rows + row] = input[row * cols + col];
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}

```