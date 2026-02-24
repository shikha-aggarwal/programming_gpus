#include <stdio.h>
#include <assert.h>
#include <cuda_runtime.h>

__global__
void multiplication_kernel(float* a, float* b, float* c, unsigned int N) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        c[i] = a[i] * b[i];
    }
}

__global__
void addition_kernel(float* a, float* reduced_sum, unsigned int N) {
    unsigned int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i+1 < N) {
        reduced_sum[i/2] = a[i] + a[i+1];
    }
}

__host__
float dot_product(float *a, float* b, int n) {
    float *A_d, *B_d, *C_d;
    int size = n * sizeof(float);

    cudaMalloc((void **) &A_d, size);
    cudaMalloc((void **) &B_d, size);
    cudaMalloc((void **) &C_d, size);
    
    cudaMemcpy(A_d, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, b, size, cudaMemcpyHostToDevice);

    multiplication_kernel<<<ceil(n/256.0), 256>>>(A_d, B_d, C_d, n);

    cudaFree(A_d);
    cudaFree(B_d);

    float *reduced_d;
    cudaMalloc((void **) &reduced_d, ceil(n/2.0) * sizeof(float));

    while(n > 2) {
        addition_kernel<<<ceil(n/256.0), 256>>>(C_d, reduced_d, n);
        n = ceil(n/2.0);
        cudaMemcpy(C_d, reduced_d, n * sizeof(float), cudaMemcpyDeviceToDevice);
    }
    float *reduced_sum = (float *)malloc(sizeof(float) * n);
    cudaMemcpy(reduced_sum, reduced_d, n * sizeof(float), cudaMemcpyDeviceToHost);

    float total_d = 0.0;
    for (int i = 0; i < n; i ++) {
        total_d += reduced_sum[i];
    }

    return total_d;
}

int main() {
    int num_elems = 10;
    float *a, *b;
    a = (float *)malloc(sizeof(float) * num_elems);
    b = (float *)malloc(sizeof(float) * num_elems);
    for (int i = 0; i < num_elems; i ++) {
        a[i] = (float)(i + 1);
        b[i] = (float)(i + 1);
    }
    float dot_p = dot_product(a, b, num_elems);
    printf("dot product: %f", dot_p);
    printf("should be: %d", ((num_elems) * (num_elems + 1) * (2 * num_elems + 1))/6);
    //assert(dot_p == ((num_elems) * (num_elems + 1) * (2 * num_elems + 1))/6); 
    return 0;
}