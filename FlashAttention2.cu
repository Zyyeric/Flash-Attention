#include <iostream>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>

#ifndef B_r
#define B_r 32
#endif
#ifndef B_c
#define B_c 32
#endif
#ifndef MAX_D
#define MAX_D 64   // guard: d must be <= MAX_D
#endif

#define CUDA_OK(expr) do { \
  cudaError_t _err = (expr); \
  if (_err != cudaSuccess) { \
    std::cerr << "CUDA error " << cudaGetErrorString(_err) \
              << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
    std::exit(1); \
  } \
} while(0)

// D = rowsum(dO ⊙ O)
__global__ void compute_D_kernel(
    const float *O,
    const float *dO,
    float *D,
    int batch_size,
    int num_heads,
    int seq_len,
    int d
) {
    int bh = blockIdx.z;                      // batch*heads
    int batch_id = bh / num_heads;
    int head_id  = bh % num_heads;
    int qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= seq_len) return;

    size_t base = ((size_t)batch_id * num_heads + head_id) * seq_len * d;
    float sum = 0.f;
    for (int k = 0; k < d; ++k) {
        size_t idx = base + (size_t)qi * d + k;
        sum += dO[idx] * O[idx];
    }
    size_t d_idx = ((size_t)batch_id * num_heads + head_id) * seq_len + qi;
    D[d_idx] = sum;
}

__global__ void flash_attention_backward_kernel(
    const float *Q,
    const float *K, 
    const float *V,
    const float *O,
    const float *dO,
    const float *L, // [B, H, S]
    const float *D, // [B, H, S]
    float *dQ,
    float *dK,
    float *dV,
    int batch_size,
    int num_heads,
    int seq_len,
    int d
){
    int q_blk = blockIdx.x;
    int k_blk = blockIdx.y;
    int bh    = blockIdx.z;
    int batch_id = bh / num_heads;
    int head_id  = bh % num_heads;

    int r = threadIdx.x;     // row within query block
    int ty = threadIdx.y;    // feature lane within [0..d)

    int qi = q_blk * B_r + r;
    int ki = k_blk * B_c + r;    // we reuse r for column-major loads; guarded below

    size_t base = ((size_t)batch_id * num_heads + head_id) * seq_len * d;
    size_t lbase = ((size_t)batch_id * num_heads + head_id) * seq_len;

    __shared__ float Qs[B_r][MAX_D];
    __shared__ float Ks[B_c][MAX_D];
    __shared__ float Vs[B_c][MAX_D];
    __shared__ float dOs[B_r][MAX_D];
    __shared__ float Ls[B_r];
    __shared__ float Ds[B_r];

    // Scores/Probs/Intermediates per (row,col) in this block
    __shared__ float Sblk[B_r][B_c];
    __shared__ float Pblk[B_r][B_c];
    __shared__ float dPblk[B_r][B_c];

    // Load Q and dO tile for this query block
    if (qi < seq_len) {
        for (int k = ty; k < d; k += blockDim.y) {
            Qs[r][k]  = Q[base + (size_t)qi * d + k];
            dOs[r][k] = dO[base + (size_t)qi * d + k];
        }
        if (ty == 0) {
            Ls[r] = L[lbase + qi];
            Ds[r] = D[lbase + qi];
        }
    }
    __syncthreads();

    // Load K/V for this key block
    if (k_blk * B_c + r < seq_len) {
        int kj = k_blk * B_c + r;
        for (int k = ty; k < d; k += blockDim.y) {
            Ks[r][k] = K[base + (size_t)kj * d + k];
            Vs[r][k] = V[base + (size_t)kj * d + k];
        }
    }
    __syncthreads();

    // Compute S and P for block (parallel over rows; inner loop over cols)
    if (qi < seq_len && r < B_r) {
        for (int c = 0; c < B_c && k_blk * B_c + c < seq_len; ++c) {
            float s = 0.f;
            // simple inner-product over d
            for (int k = 0; k < d; ++k) s += Qs[r][k] * Ks[c][k];
            s *= rsqrtf((float)d);
            Sblk[r][c] = s;

            // P = exp(s - L_i)
            Pblk[r][c] = __expf(s - Ls[r]);
        }
    }
    __syncthreads();

    // dV += P^T dO
    if (k_blk * B_c + r < seq_len && ty < d) {
        float acc = 0.f;
        for (int rr = 0; rr < B_r && q_blk * B_r + rr < seq_len; ++rr) {
            acc += Pblk[rr][r] * dOs[rr][ty];
        }
        atomicAdd(&dV[base + (size_t)(k_blk * B_c + r) * d + ty], acc);
    }
    __syncthreads();

    // dP = dO V^T (per row/col in this block)
    if (qi < seq_len && r < B_r) {
        for (int c = 0; c < B_c && k_blk * B_c + c < seq_len; ++c) {
            float dp = 0.f;
            for (int k = 0; k < d; ++k) dp += dOs[r][k] * Vs[c][k];
            dPblk[r][c] = dp;
        }
    }
    __syncthreads();

    // dS = P ⊙ (dP − D_row)
    if (qi < seq_len && r < B_r) {
        for (int c = 0; c < B_c && k_blk * B_c + c < seq_len; ++c) {
            Sblk[r][c] = Pblk[r][c] * (dPblk[r][c] - Ds[r]);
        }
    }
    __syncthreads();

    // dQ += dS K / sqrt(d)
    if (qi < seq_len && ty < d) {
        float acc = 0.f;
        for (int c = 0; c < B_c && k_blk * B_c + c < seq_len; ++c) {
            acc += Sblk[r][c] * Ks[c][ty];
        }
        acc *= rsqrtf((float)d);
        atomicAdd(&dQ[base + (size_t)qi * d + ty], acc);
    }

    // dK += dS^T Q / sqrt(d)
    if (k_blk * B_c + r < seq_len && ty < d) {
        float acc = 0.f;
        for (int rr = 0; rr < B_r && q_blk * B_r + rr < seq_len; ++rr) {
            acc += Sblk[rr][r] * Qs[rr][ty];
        }
        acc *= rsqrtf((float)d);
        atomicAdd(&dK[base + (size_t)(k_blk * B_c + r) * d + ty], acc);
    }
}

// Streaming Softmax
__global__ void flash_attention_kernel(
    const float *Q,
    const float *K,
    const float *V,
    float *O,
    float *L,
    int batch_size,
    int num_heads,
    int seq_len,
    int d
){
    int batch_id = blockIdx.z;
    int head_id  = blockIdx.y;
    int q_blk    = blockIdx.x;

    int r  = threadIdx.x;            // row within query block
    int ty = threadIdx.y;            // feature lane

    int qi = q_blk * B_r + r;
    int Tc = (seq_len + B_c - 1) / B_c;

    size_t base = ((size_t)batch_id * num_heads + head_id) * seq_len * d;

    __shared__ float Qs[B_r][MAX_D];
    __shared__ float Ks[MAX_D][B_c];   // transposed for reuse in dot
    __shared__ float Vs[B_c][MAX_D];

    __shared__ float m_prev[B_r];
    __shared__ float l_prev[B_r];
    __shared__ float m_curr[B_r];
    __shared__ float l_curr[B_r];

    __shared__ float Os[B_r][MAX_D];

    // Load Q
    if (qi < seq_len) {
        for (int k = ty; k < d; k += blockDim.y) {
            Qs[r][k] = Q[base + (size_t)qi * d + k];
            Os[r][k] = 0.f;
        }
        if (ty == 0) {
            m_curr[r] = -CUDART_INF_F;
            l_curr[r] = 0.f;
        }
    }
    __syncthreads();

    for (int jb = 0; jb < Tc; ++jb) {
        if (ty == 0 && qi < seq_len) {
            m_prev[r] = m_curr[r];
            l_prev[r] = l_curr[r];
        }
        __syncthreads();

        int kj_base = jb * B_c;

        // Load K (transpose) and V for this block
        if (kj_base + r < seq_len) {
            int kj = kj_base + r;
            for (int k = ty; k < d; k += blockDim.y) {
                Ks[k][r] = K[base + (size_t)kj * d + k];
                Vs[r][k] = V[base + (size_t)kj * d + k];
            }
        }
        __syncthreads();

        // Let one lane per row compute scalars (simple but correct)
        if (ty == 0 && qi < seq_len) {
            float m_ij = m_prev[r];

            // pass 1: max over current block
            for (int kc = 0; kc < B_c && kj_base + kc < seq_len; ++kc) {
                float s = 0.f;
                for (int k = 0; k < d; ++k) s += Qs[r][k] * Ks[k][kc];
                s *= rsqrtf((float)d);
                if (s > m_ij) m_ij = s;
            }

            // pass 2: accumulate l_ij and P_sums
            float l_ij = (l_prev[r] > 0.f) ? __expf(m_prev[r] - m_ij) * l_prev[r] : 0.f;

            float p_local[B_c]; // bounded by B_c
            int valid = 0;

            for (int kc = 0; kc < B_c && kj_base + kc < seq_len; ++kc) {
                float s = 0.f;
                for (int k = 0; k < d; ++k) s += Qs[r][k] * Ks[k][kc];
                s *= rsqrtf((float)d);
                float p = __expf(s - m_ij);
                p_local[kc] = p;
                ++valid;
                l_ij += p;
            }

            // update O
            for (int k = 0; k < d; ++k) {
                float out = (l_prev[r] > 0.f) ? __expf(m_prev[r] - m_ij) * Os[r][k] : 0.f;
                for (int kc = 0; kc < valid; ++kc) {
                    out += (p_local[kc] / l_ij) * Vs[kc][k];
                }
                Os[r][k] = out;
            }

            m_curr[r] = m_ij;
            l_curr[r] = l_ij;
        }
        __syncthreads();
    }

    // write back
    if (qi < seq_len) {
        for (int k = ty; k < d; k += blockDim.y) {
            O[base + (size_t)qi * d + k] = Os[r][k];
        }
        if (ty == 0) {
            size_t lidx = ((size_t)batch_id * num_heads + head_id) * seq_len + qi;
            L[lidx] = m_curr[r] + logf(l_curr[r]);
        }
    }
}

// Host wrappers
void flash_attention_forward(
    const float *h_Q,
    const float *h_K,
    const float *h_V,
    float *h_O,
    float *h_L,
    int batch_size,
    int num_heads,
    int seq_len,
    int d
){
    if (d > MAX_D) { std::cerr << "d > MAX_D\n"; std::exit(1); }

    float *d_Q, *d_K, *d_V, *d_O, *d_L;
    size_t qkv_bytes = (size_t)batch_size * num_heads * seq_len * d * sizeof(float);
    size_t l_bytes   = (size_t)batch_size * num_heads * seq_len * sizeof(float);

    CUDA_OK(cudaMalloc(&d_Q, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_K, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_V, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_O, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_L, l_bytes));

    CUDA_OK(cudaMemcpy(d_Q, h_Q, qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_K, h_K, qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_V, h_V, qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_O, 0, qkv_bytes));

    int Tr = (seq_len + B_r - 1) / B_r;
    dim3 grid(Tr, num_heads, batch_size);
    dim3 block(B_r, 16);

    flash_attention_kernel<<<grid, block>>>(d_Q, d_K, d_V, d_O, d_L,
                                            batch_size, num_heads, seq_len, d);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());

    CUDA_OK(cudaMemcpy(h_O, d_O, qkv_bytes, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_L, d_L, l_bytes,   cudaMemcpyDeviceToHost));

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O); cudaFree(d_L);
}

void flash_attention_backward(
    const float *h_Q,
    const float *h_K,
    const float *h_V,
    const float *h_O,
    const float *h_L,
    const float *h_dO,
    float *h_dQ,
    float *h_dK,
    float *h_dV,
    int batch_size,
    int num_heads,
    int seq_len,
    int d
){
    if (d > MAX_D) { std::cerr << "d > MAX_D\n"; std::exit(1); }

    float *d_Q,*d_K,*d_V,*d_O,*d_L,*d_dO,*d_dQ,*d_dK,*d_dV,*d_D;

    size_t qkv_bytes = (size_t)batch_size * num_heads * seq_len * d * sizeof(float);
    size_t l_bytes   = (size_t)batch_size * num_heads * seq_len * sizeof(float);

    CUDA_OK(cudaMalloc(&d_Q, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_K, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_V, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_O, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_L, l_bytes));
    CUDA_OK(cudaMalloc(&d_dO, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_dQ, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_dK, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_dV, qkv_bytes));
    CUDA_OK(cudaMalloc(&d_D,  l_bytes));

    CUDA_OK(cudaMemcpy(d_Q,   h_Q,   qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_K,   h_K,   qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_V,   h_V,   qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_O,   h_O,   qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_L,   h_L,   l_bytes,   cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_dO,  h_dO,  qkv_bytes, cudaMemcpyHostToDevice));

    CUDA_OK(cudaMemset(d_dQ, 0, qkv_bytes));
    CUDA_OK(cudaMemset(d_dK, 0, qkv_bytes));
    CUDA_OK(cudaMemset(d_dV, 0, qkv_bytes));

    // D = rowsum(dO ⊙ O)
    dim3 gD((seq_len + 255)/256, 1, batch_size * num_heads);
    dim3 bD(256, 1, 1);
    compute_D_kernel<<<gD, bD>>>(d_O, d_dO, d_D, batch_size, num_heads, seq_len, d);
    CUDA_OK(cudaGetLastError());

    // Backward attention
    dim3 grid((seq_len + B_r - 1)/B_r, (seq_len + B_c - 1)/B_c, batch_size * num_heads);
    dim3 block(B_r, 16);
    flash_attention_backward_kernel<<<grid, block>>>(
        d_Q, d_K, d_V, d_O, d_dO, d_L, d_D,
        d_dQ, d_dK, d_dV,
        batch_size, num_heads, seq_len, d
    );
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());

    CUDA_OK(cudaMemcpy(h_dQ, d_dQ, qkv_bytes, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_dK, d_dK, qkv_bytes, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_dV, d_dV, qkv_bytes, cudaMemcpyDeviceToHost));

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    cudaFree(d_L); cudaFree(d_dO); cudaFree(d_dQ); cudaFree(d_dK);
    cudaFree(d_dV); cudaFree(d_D);
}

int main() {
    int batch_size = 1, num_heads = 8, seq_len = 128, d = 32;
    if (d > MAX_D) { std::cerr << "Increase MAX_D\n"; return 1; }

    size_t N = (size_t)batch_size * num_heads * seq_len * d;
    size_t NL = (size_t)batch_size * num_heads * seq_len;

    float *h_Q = new float[N], *h_K = new float[N], *h_V = new float[N];
    float *h_O = new float[N], *h_L = new float[NL];
    float *h_dO = new float[N], *h_dQ = new float[N], *h_dK = new float[N], *h_dV = new float[N];

    for (size_t i = 0; i < N; ++i) {
        h_Q[i] = rand() / (float)RAND_MAX;
        h_K[i] = rand() / (float)RAND_MAX;
        h_V[i] = rand() / (float)RAND_MAX;
        h_dO[i]= rand() / (float)RAND_MAX;
    }

    std::cout << "Forward...\n";
    flash_attention_forward(h_Q, h_K, h_V, h_O, h_L, batch_size, num_heads, seq_len, d);

    std::cout << "Backward...\n";
    flash_attention_backward(h_Q, h_K, h_V, h_O, h_L, h_dO, h_dQ, h_dK, h_dV,
                             batch_size, num_heads, seq_len, d);

    std::cout << "dQ[0..9]: ";
    for (int i = 0; i < 10; ++i) std::cout << h_dQ[i] << " ";
    std::cout << "\n";

    delete[] h_Q; delete[] h_K; delete[] h_V; delete[] h_O; delete[] h_L;
    delete[] h_dO; delete[] h_dQ; delete[] h_dK; delete[] h_dV;
    return 0;
}
