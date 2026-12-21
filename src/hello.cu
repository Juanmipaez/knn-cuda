#include <stdio.h>

__global__ void hello(void) {
    printf("Hello from block %d, thread %d\n", blockIdx.x, threadIdx.x);
}

int main(void) {
    hello<<<2, 4>>>();
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
