// intel-mac-cuda: ToshLLM's TurboQuant turbo4_0 KV-cache type on CUDA.
//
// Format (ggml-common.h, TURBO4_USE_4BIT): blocks of 128 values, 68 bytes:
//   norm (fp16, corrected so the reconstruction keeps the original L2 norm), rnorm (fp16, unused = 0),
//   qs[64]: 4-bit indices, element i in qs[i/2] >> ((i%2)*4).
// A value is stored in the ROTATED domain: x_rot = D(s2) * H/sqrt(128) * D(s1) * (x / |x|), and decodes as
//   centroid[idx] * norm (still rotated). The graph rotates Q with GGML_OP_TURBO_WHT (direction 0) so <Q_rot, K_rot>
//   equals <Q, K>, and un-rotates the attention output (direction 1) when V is turbo.
// Everything below mirrors ggml-turbo-quant.c (quantize_row_turbo4_0_ref / dequantize_row_turbo4_0) and
// ggml-cpu/ops.cpp (ggml_compute_forward_turbo_wht_f32) bit for bit in its tables.
#pragma once

#include "common.cuh"

static const __device__ float turbo4_centroids[16] = {
    -0.173926f, -0.117195f, -0.089527f, -0.068756f,
    -0.051262f, -0.035597f, -0.020989f, -0.006938f,
     0.006938f,  0.020989f,  0.035597f,  0.051262f,
     0.068756f,  0.089527f,  0.117195f,  0.173926f,
};

// sign arrays turbo_cpu_s1 / turbo_cpu_s2 as bitmasks: bit i set = -1
#define TURBO_S1_W0 0xe46a0359u
#define TURBO_S1_W1 0x42f85949u
#define TURBO_S1_W2 0xa4c63bbbu
#define TURBO_S1_W3 0x49f250a9u
#define TURBO_S2_W0 0x16acee90u
#define TURBO_S2_W1 0x3f628fdcu
#define TURBO_S2_W2 0xb7a5357au
#define TURBO_S2_W3 0xbea56562u

static __device__ __forceinline__ float turbo_sign(const int which, const int i) {
    uint32_t w;
    const int q = i >> 5;
    if (which == 1) {
        w = q == 0 ? TURBO_S1_W0 : q == 1 ? TURBO_S1_W1 : q == 2 ? TURBO_S1_W2 : TURBO_S1_W3;
    } else {
        w = q == 0 ? TURBO_S2_W0 : q == 1 ? TURBO_S2_W1 : q == 2 ? TURBO_S2_W2 : TURBO_S2_W3;
    }
    return ((w >> (i & 31)) & 1u) ? -1.0f : 1.0f;
}

// nearest of the 16 centroids, by the same midpoints as nearest_centroid_4bit()
static __device__ __forceinline__ int turbo4_nearest(const float v) {
    if (v < 0.0f) {
        if (v < -0.060009f) { return v < -0.103361f ? (v < -0.145560f ? 0 : 1) : (v < -0.079142f ? 2 : 3); }
        return v < -0.028293f ? (v < -0.043430f ? 4 : 5) : (v < -0.013963f ? 6 : 7);
    }
    if (v < 0.060009f) { return v < 0.028293f ? (v < 0.013963f ? 8 : 9) : (v < 0.043430f ? 10 : 11); }
    return v < 0.103361f ? (v < 0.079142f ? 12 : 13) : (v < 0.145560f ? 14 : 15);
}

// one 128-value block, one thread (used by set_rows; KV writes are small)
static __device__ void quantize_f32_turbo4_0_block(const float * __restrict__ x, block_turbo4_0 * __restrict__ y) {
    float v[QK_TURBO4];
    float norm_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < QK_TURBO4; ++i) {
        v[i] = x[i];
        norm_sq += v[i]*v[i];
    }
    const float norm = sqrtf(norm_sq);
    const float inv  = norm > 1e-10f ? 1.0f/norm : 0.0f;
#pragma unroll
    for (int i = 0; i < QK_TURBO4; ++i) {
        v[i] *= inv * turbo_sign(1, i);
    }
#pragma unroll
    for (int h = 1; h < QK_TURBO4; h *= 2) {
#pragma unroll
        for (int i = 0; i < QK_TURBO4; i += 2*h) {
#pragma unroll
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    float recon_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < QK_TURBO4; i += 2) {
        const float a = v[i + 0] * (0.08838834764831845f * turbo_sign(2, i + 0));
        const float b = v[i + 1] * (0.08838834764831845f * turbo_sign(2, i + 1));
        const int ia = turbo4_nearest(a);
        const int ib = turbo4_nearest(b);
        recon_sq += turbo4_centroids[ia]*turbo4_centroids[ia] + turbo4_centroids[ib]*turbo4_centroids[ib];
        y->qs[i/2] = (uint8_t)(ia | (ib << 4));
    }
    const float recon = sqrtf(recon_sq);
    y->norm  = __float2half(recon > 1e-10f ? norm/recon : norm);
    y->rnorm = __float2half(0.0f);
}

// value i (0..127) of a block, rotated domain
static __device__ __forceinline__ float turbo4_value(const block_turbo4_0 * __restrict__ b, const int i) {
    const int q = (b->qs[i/2] >> ((i & 1)*4)) & 0xF;
    return turbo4_centroids[q] * __half2float(b->norm);
}

// for convert.cu's generic dequantize_block<qk=128, qr=2>: v.x = element iqs, v.y = element iqs + 64
static __device__ __forceinline__ void dequantize_turbo4_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_turbo4_0 * x = (const block_turbo4_0 *) vx + ib;
    const float d = __half2float(x->norm);
    const int sh = (iqs & 1)*4;
    v.x = turbo4_centroids[(x->qs[(iqs     )/2] >> sh) & 0xF] * d;
    v.y = turbo4_centroids[(x->qs[(iqs + 64)/2] >> sh) & 0xF] * d;
}

void ggml_cuda_op_turbo_wht(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
