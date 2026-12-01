# PCA-EXP-6-MATRIX-TRANSPOSITION-USING-SHARED-MEMORY-AY-23-24
<h3>AIM: </h3>
<h3>ENTER YOUR NAME DHASHVANTH B</h3>
<h3>ENTER YOUR REGISTER NO 212224230064</h3>
<h3>EX. NO 6</h3>
<h3>DATE 2-12-2026</h3>
<h1> <align=center> MATRIX TRANSPOSITION USING SHARED MEMORY </h3>
  Implement Matrix transposition using GPU Shared memory.</h3>

## AIM:
To perform Matrix Multiplication using Transposition using shared memory.

## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler

## PROCEDURE:
 CUDA_SharedMemory_AccessPatterns:

1. Begin Device Setup
    1.1 Select the device to be used for computation
    1.2 Retrieve the properties of the selected device
2. End Device Setup

3. Begin Array Size Setup
    3.1 Set the size of the array to be used in the computation
    3.2 The array size is determined by the block dimensions (BDIMX and BDIMY)
4. End Array Size Setup

5. Begin Execution Configuration
    5.1 Set up the execution configuration with a grid and block dimensions
    5.2 In this case, a single block grid is used
6. End Execution Configuration

7. Begin Memory Allocation
    7.1 Allocate device memory for the output array d_C
    7.2 Allocate a corresponding array gpuRef in the host memory
8. End Memory Allocation

9. Begin Kernel Execution
    9.1 Launch several kernel functions with different shared memory access patterns (Use any two patterns)
        9.1.1 setRowReadRow: Each thread writes to and reads from its row in shared memory
        9.1.2 setColReadCol: Each thread writes to and reads from its column in shared memory
        9.1.3 setColReadCol2: Similar to setColReadCol, but with transposed coordinates
        9.1.4 setRowReadCol: Each thread writes to its row and reads from its column in shared memory
        9.1.5 setRowReadColDyn: Similar to setRowReadCol, but with dynamic shared memory allocation
        9.1.6 setRowReadColPad: Similar to setRowReadCol, but with padding to avoid bank conflicts
        9.1.7 setRowReadColDynPad: Similar to setRowReadColPad, but with dynamic shared memory allocation
10. End Kernel Execution

11. Begin Memory Copy
    11.1 After each kernel execution, copy the output array from device memory to host memory
12. End Memory Copy

13. Begin Memory Free
    13.1 Free the device memory and host memory
14. End Memory Free

15. Reset the device

16. End of Algorithm

## PROGRAM:
```
#include <stdio.h>
#include <cuda_runtime.h>

#define N 16
#define TILE 16

// Global memory transpose
__global__ void globalTranspose(int *a, int *b)
{
    int x = threadIdx.x;
    int y = threadIdx.y;

    b[x * N + y] = a[y * N + x];
}

// Shared memory transpose
__global__ void sharedTranspose(int *a, int *b)
{
    __shared__ int tile[TILE][TILE + 1];

    int x = threadIdx.x;
    int y = threadIdx.y;

    tile[y][x] = a[y * N + x];

    __syncthreads();

    b[x * N + y] = tile[x][y];
}

int main()
{
    int a[N * N], b[N * N];

    int *d_a, *d_b;

    // Initialize matrix
    for (int i = 0; i < N * N; i++)
        a[i] = i + 1;

    cudaMalloc(&d_a, N * N * sizeof(int));
    cudaMalloc(&d_b, N * N * sizeof(int));

    cudaMemcpy(d_a, a, N * N * sizeof(int),
               cudaMemcpyHostToDevice);

    dim3 block(TILE, TILE);
    dim3 grid(1, 1);

    // Global memory execution
    globalTranspose<<<grid, block>>>(d_a, d_b);
    cudaDeviceSynchronize();

    printf("GLOBAL MEMORY TRANSPOSE:\n");

    cudaMemcpy(b, d_b, N * N * sizeof(int),
               cudaMemcpyDeviceToHost);

    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 4; j++)
            printf("%d ", b[i * N + j]);
        printf("\n");
    }

    // Shared memory execution
    sharedTranspose<<<grid, block>>>(d_a, d_b);
    cudaDeviceSynchronize();

    printf("\nSHARED MEMORY TRANSPOSE:\n");

    cudaMemcpy(b, d_b, N * N * sizeof(int),
               cudaMemcpyDeviceToHost);

    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 4; j++)
            printf("%d ", b[i * N + j]);
        printf("\n");
    }

    printf("\nMatrix Transposition Successful!\n");

    cudaFree(d_a);
    cudaFree(d_b);

    return 0;
}
```

## OUTPUT:
<img width="460" height="542" alt="image" src="https://github.com/user-attachments/assets/79063c6b-39e6-4327-9da6-31e6d6a49e33" />


## RESULT:
Thus the program has been executed by using CUDA to transpose a matrix. It is observed that there are variations shared memory and global memory implementation. The elapsed times are recorded as _______1929 ms
________.
