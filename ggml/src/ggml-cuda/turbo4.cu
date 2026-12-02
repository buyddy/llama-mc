// intel-mac-cuda: GGML_OP_TURBO_WHT on CUDA (ToshLLM's TurboQuant rotation), see turbo4.cuh.
// One CUDA block per group of G values (G = 32, 64 or 128), one thread per value, butterflies in shared memory.
// Mirrors ggml_compute_forward_turbo_wht_f32: direction 0 = s1 -> H -> s2/sqrt(G) (optional InnerQ scale_inv first),
// direction 1 = s2 -> H -> s1/sqrt(G) (optional scale_inv last).
#include "turbo4.cuh"

template <int G>
static __global__ void turbo_wht_kernel(const float * __restrict__ src, float * __restrict__ dst,
                                        const float * __restrict__ scale_inv, const int direction,
                                        const int64_t head_dim, const int64_t groups_per_head) {
    __shared__ float sh[G];
    const int64_t g    = blockIdx.x;
    const int     t    = threadIdx.x;
    const int64_t base = (g / groups_per_head) * head_dim + (g % groups_per_head) * G;

    float x = src[base + t];
    if (direction == 0 && scale_inv) {
        x *= scale_inv[t];
    }
    x *= turbo_sign(direction == 0 ? 1 : 2, t);
    sh[t] = x;
    __syncthreads();

#pragma unroll
    for (int h = 1; h < G; h *= 2) {
        const float val = (t & h) ? sh[t - h] - sh[t] : sh[t] + sh[t + h];
        __syncthreads();
        sh[t] = val;
        __syncthreads();
    }

    float out = sh[t] * rsqrtf((float) G) * turbo_sign(direction == 0 ? 2 : 1, t);
    if (direction == 1 && scale_inv) {
        out *= scale_inv[t];
    }
    dst[base + t] = out;
}

void ggml_cuda_op_turbo_wht(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src   = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(dst));

    int direction, group_size;
    memcpy(&direction,  dst->op_params + 0, sizeof(int));
    memcpy(&group_size, dst->op_params + sizeof(int), sizeof(int));   // op_params[4], as ggml_turbo_wht stores it

    const int64_t head_dim = src->ne[0];
    GGML_ASSERT(head_dim % group_size == 0);   // ggml_turbo_wht guarantees it, so there is never a tail
    const int64_t n_heads         = ggml_nelements(src) / head_dim;
    const int64_t groups_per_head = head_dim / group_size;
    const int64_t n_groups        = groups_per_head * n_heads;
    GGML_ASSERT(n_groups <= INT_MAX);

    const float * s  = (const float *) src->data;
    float       * d  = (float *) dst->data;
    const float * si = scale ? (const float *) scale->data : nullptr;
    cudaStream_t stream = ctx.stream();

    switch (group_size) {
        case 32:  turbo_wht_kernel< 32><<<n_groups,  32, 0, stream>>>(s, d, si, direction, head_dim, groups_per_head); break;
        case 64:  turbo_wht_kernel< 64><<<n_groups,  64, 0, stream>>>(s, d, si, direction, head_dim, groups_per_head); break;
        case 128: turbo_wht_kernel<128><<<n_groups, 128, 0, stream>>>(s, d, si, direction, head_dim, groups_per_head); break;
        default:  GGML_ABORT("turbo_wht: unsupported group size %d", group_size);
    }
    CUDA_CHECK(cudaGetLastError());
}
