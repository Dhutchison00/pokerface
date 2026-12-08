// CUDA C++ kernels for `solver_v2` GPU-accelerated `TurnValueNet` inference
// and exact 48-river Flop checkdown sweeps.
//
// Compiled once to portable PTX (`--gpu-architecture=compute_75`) via `compile_ptx.py`
// and embedded into `solver_v2` (`include_bytes!`). At runtime, `nvcuda.dll` / `libcuda.so.1`
// JIT-compiles this PTX natively to the host NVIDIA GPU (Turing / Ampere / Ada / Hopper /
// Blackwell sm_120) with zero build-time or runtime CUDA toolkit dependencies.

extern "C" {

// ============================================================================
// 1. Register-tiled FP32 GEMM: C[M, N] = A[M, K] * B[N, K]^T + bias[N]
//    with fused epilogue:
//      mode == 0: C[m, n] = acc + bias[n]
//      mode == 1: v = acc + bias[n]; C[m, n] = v / (1.0f + expf(-v))   (SiLU)
//      mode == 2: C[m, n] += acc + bias[n]                             (Residual add)
//
//    Block: (16, 16) = 256 threads, tile BM=64, BN=64, BK=16, thread tile 4x4.
//    Both A[M, K] and B[N, K] are contiguous along K -> coalesced 64B loads.
// ============================================================================
__global__ void gemm_nt_bias_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M,
    int N,
    int K,
    int mode
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;

    // +1 padding eliminates shared-memory bank conflicts when indexing [row][kk].
    __shared__ float As[BM][BK + 1];
    __shared__ float Bs[BN][BK + 1];

    const int tx = threadIdx.x; // 0..15 (K lane during loads, N-tile lane during compute)
    const int ty = threadIdx.y; // 0..15 (row lane during loads, M-tile lane during compute)
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int gk = k0 + tx;
        // Load 4 rows of A tile [BM x BK] and 4 rows of B tile [BN x BK] per thread.
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int rm = ty + s * 16;
            const int gm = block_m + rm;
            As[rm][tx] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;

            const int rn = ty + s * 16;
            const int gn = block_n + rn;
            Bs[rn][tx] = (gn < N && gk < K) ? B[(size_t)gn * K + gk] : 0.0f;
        }
        __syncthreads();

        const int m_off = ty * 4;
        const int n_off = tx * 4;
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a0 = As[m_off + 0][kk];
            float a1 = As[m_off + 1][kk];
            float a2 = As[m_off + 2][kk];
            float a3 = As[m_off + 3][kk];

            float b0 = Bs[n_off + 0][kk];
            float b1 = Bs[n_off + 1][kk];
            float b2 = Bs[n_off + 2][kk];
            float b3 = Bs[n_off + 3][kk];

            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }
        __syncthreads();
    }

    const int m_base = block_m + ty * 4;
    const int n_base = block_n + tx * 4;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m_base + i;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = n_base + j;
                if (gn < N) {
                    float v = acc[i][j] + bias[gn];
                    size_t out_idx = (size_t)gm * N + gn;
                    if (mode == 1) {
                        float sig = (v >= 0.0f)
                            ? (1.0f / (1.0f + expf(-v)))
                            : (expf(v) / (1.0f + expf(v)));
                        C[out_idx] = v * sig;
                    } else if (mode == 2) {
                        C[out_idx] += v;
                    } else {
                        C[out_idx] = v;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Row-wise LayerNorm (+ optional fused SiLU)
//    Grid: (M, 1, 1), Block: (128, 1, 1).
//    Matches CPU `layernorm_forward` (`eps = 1e-5f`) to FP32 precision.
// ============================================================================
__global__ void layernorm_kernel(
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    int M,
    int D,
    int apply_silu
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* xr = X + (size_t)m * D;
    float* yr = Y + (size_t)m * D;

    __shared__ float sdata[128];

    float sum = 0.0f;
    for (int j = tid; j < D; j += 128) {
        sum += xr[j];
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    const float mean = sdata[0] / (float)D;
    __syncthreads();

    float vsum = 0.0f;
    for (int j = tid; j < D; j += 128) {
        float d = xr[j] - mean;
        vsum += d * d;
    }
    sdata[tid] = vsum;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    const float inv_std = rsqrtf(sdata[0] / (float)D + 1e-5f);

    for (int j = tid; j < D; j += 128) {
        float v = ((xr[j] - mean) * inv_std) * gamma[j] + beta[j];
        if (apply_silu) {
            float sig = (v >= 0.0f)
                ? (1.0f / (1.0f + expf(-v)))
                : (expf(v) / (1.0f + expf(v)));
            v = v * sig;
        }
        yr[j] = v;
    }
}

// ============================================================================
// 3. Exact SPR scaling + Analytical Zero-Sum / Rake Conservation Projection
//    Grid: (M, 1, 1), Block: (128, 1, 1).
//    Uses exact `double` reduction matching CPU `forward_batch_with_ws`.
// ============================================================================
__global__ void zero_sum_project_kernel(
    const float* __restrict__ X,
    const float* __restrict__ raw,
    float* __restrict__ out_dv,
    float* __restrict__ out_rake,
    int M,
    int B,
    int D_in,
    int O_dim
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;

    const float* xm = X + (size_t)m * D_in;
    const float* p0 = xm;
    const float* p1 = xm + 3 * B;
    const float spr_scale = xm[6 * B + 2];
    const float max_extra_rake = xm[6 * B + 7];
    const float* rm = raw + (size_t)m * O_dim;

    const float r_logit = rm[2 * B];
    const float sig = (r_logit >= 0.0f)
        ? (1.0f / (1.0f + expf(-r_logit)))
        : (expf(r_logit) / (1.0f + expf(r_logit)));
    const float extra_rake = spr_scale * max_extra_rake * sig;
    if (tid == 0) {
        out_rake[m] = extra_rake;
    }

    __shared__ double sdata[128];
    double s = 0.0;
    for (int bi = tid; bi < B; bi += 128) {
        s += (double)p0[bi] * (double)(spr_scale * rm[bi]);
        s += (double)p1[bi] * (double)(spr_scale * rm[B + bi]);
    }
    sdata[tid] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    const float shift = (float)(0.5 * (sdata[0] + (double)extra_rake));

    float* om = out_dv + (size_t)m * (2 * B);
    const int n2b = 2 * B;
    for (int k = tid; k < n2b; k += 128) {
        om[k] = spr_scale * rm[k] - shift;
    }
}

// ============================================================================
// 4. Exact 48-River Flop Checkdown Sweep across all active PairTables & leaves
//
//    Each PairTable represents an unordered live pair (ti, ri) with ti < ri.
//    Because PairTable already excludes BOTH turn and river cards, sweeping a
//    PairTable ONCE yields the exact equity contribution for BOTH canonical
//    turn groups g_a (if >= 0) and g_b (if >= 0), halving total sweep work!
//
//    Layout:
//      - `entries0 / entries1`: packed `uint3` = (score, idx | (same << 16), c1 | (c2 << 8))
//      - `r0_pack[i * n_act + ai]`, `r1_pack[j * n_act + ai]` (coalesced across leaves!)
//      - `acc0_out[(g * n0 + i) * n_act + ai]`, `acc1_out[(g * n1 + j) * n_act + ai]` (u64 * 2^25)
//    Grid: (num_active_pairs, (n_act + 15) / 16, 1), Block: (16, 1, 1).
//    Shared memory: 4 * 52 * 16 u64s = 26,624 bytes. Exact 43-bit fixed-point integer
//    arithmetic (~1e-13 precision matching f64, zero FP rounding drift, 100% order-independent
//    across ties and 48 rivers, hardware-native u64 atomicAdd with zero f64 CAS spin!).
// ============================================================================
// Exact zero-FP64 conversion of non-negative f32 `x` in (0, 4.0) to fixed-point u64 scaled by 2^43.
// Eliminates 1/64-rate FP64 instructions on consumer GeForce GPUs while preserving exact 43-bit
// (~1e-13) precision down to x = 2^-20 (matching CPU f64 bit-for-bit on tie/river sums!).
__device__ __forceinline__ unsigned long long f32_to_u64_q43(float x) {
    unsigned int bits = __float_as_uint(x);
    int exp = (int)((bits >> 23) & 0xFFu) - 127;
    if (exp < -43 || exp > 4) return 0ull;
    unsigned long long mant = (unsigned long long)((bits & 0x7FFFFFu) | 0x800000u);
    int shift = exp + 20;
    if (shift >= 0) {
        return mant << shift;
    } else {
        int rsh = -shift;
        return (rsh < 24) ? ((mant + (1ull << (rsh - 1))) >> rsh) : 0ull;
    }
}

__global__ void flop_checkdown_kernel(
    const unsigned int* __restrict__ entries0, // 3 u32 per entry
    const unsigned int* __restrict__ entries1, // 3 u32 per entry
    const unsigned int* __restrict__ off0,     // [num_pairs + 1]
    const unsigned int* __restrict__ off1,     // [num_pairs + 1]
    const int* __restrict__ pair_ga,           // [num_pairs] (-1 or 0..ng-1)
    const int* __restrict__ pair_gb,           // [num_pairs] (-1 or 0..ng-1)
    const float* __restrict__ r0_pack,         // [n0 * n_act]
    const float* __restrict__ r1_pack,         // [n1 * n_act]
    unsigned long long* __restrict__ acc0_out, // [ng * n0 * n_act] (scaled by 2 * 2^43 = 2^44)
    unsigned long long* __restrict__ acc1_out, // [ng * n1 * n_act] (scaled by 2 * 2^43 = 2^44)
    int num_pairs,
    int n0_combos,
    int n1_combos,
    int n_act
) {
    const int pidx = blockIdx.x;
    if (pidx >= num_pairs) return;

    const int ga = pair_ga[pidx];
    const int gb = pair_gb[pidx];
    if (ga < 0 && gb < 0) return;

    const unsigned int s0_off = off0[pidx];
    const unsigned int e0_end = off0[pidx + 1];
    const unsigned int s1_off = off1[pidx];
    const unsigned int e1_end = off1[pidx + 1];
    if (s0_off == e0_end || s1_off == e1_end) return;

    const int t = threadIdx.x; // 0..15
    const int ai = blockIdx.y * 16 + t;
    const bool valid = (ai < n_act);

    __shared__ unsigned long long win0_card[52][16];
    __shared__ unsigned long long win1_card[52][16];
    __shared__ unsigned long long tie0_card[52][16];
    __shared__ unsigned long long tie1_card[52][16];

    for (int c = 0; c < 52; ++c) {
        win0_card[c][t] = 0ull;
        win1_card[c][t] = 0ull;
        tie0_card[c][t] = 0ull;
        tie1_card[c][t] = 0ull;
    }

    unsigned long long win0_sum = 0ull;
    unsigned long long win1_sum = 0ull;

    const size_t ga_base0 = (ga >= 0) ? ((size_t)ga * n0_combos * n_act) : 0;
    const size_t gb_base0 = (gb >= 0) ? ((size_t)gb * n0_combos * n_act) : 0;
    const size_t ga_base1 = (ga >= 0) ? ((size_t)ga * n1_combos * n_act) : 0;
    const size_t gb_base1 = (gb >= 0) ? ((size_t)gb * n1_combos * n_act) : 0;

    unsigned int i0 = s0_off;
    unsigned int i1 = s1_off;

    while (i0 < e0_end || i1 < e1_end) {
        const unsigned int sc0 = (i0 < e0_end) ? entries0[(size_t)i0 * 3] : 0xFFFFFFFFu;
        const unsigned int sc1 = (i1 < e1_end) ? entries1[(size_t)i1 * 3] : 0xFFFFFFFFu;
        const unsigned int rk = (sc0 < sc1) ? sc0 : sc1;

        unsigned int g0 = i0;
        while (g0 < e0_end && entries0[(size_t)g0 * 3] == rk) ++g0;
        unsigned int g1 = i1;
        while (g1 < e1_end && entries1[(size_t)g1 * 3] == rk) ++g1;

        if (g1 == i1) {
            // Strictly OOP combos at rank `rk`.
            for (unsigned int p = i0; p < g0; ++p) {
                const unsigned int idx_same = entries0[(size_t)p * 3 + 1];
                const unsigned int cards = entries0[(size_t)p * 3 + 2];
                const unsigned int mi = idx_same & 0xFFFFu;
                const unsigned int c1 = cards & 0xFFu;
                const unsigned int c2 = (cards >> 8) & 0xFFu;
                if (valid) {
                    const unsigned long long beaten =
                        win1_sum - win1_card[c1][t] - win1_card[c2][t];
                    if (beaten != 0ull) {
                        const unsigned long long q = beaten << 1;
                        const size_t slot = (size_t)mi * n_act + ai;
                        if (ga >= 0) atomicAdd(&acc0_out[ga_base0 + slot], q);
                        if (gb >= 0) atomicAdd(&acc0_out[gb_base0 + slot], q);
                    }
                    const float rf = r0_pack[(size_t)mi * n_act + ai];
                    if (rf > 0.0f) {
                        const unsigned long long rq = f32_to_u64_q43(rf);
                        win0_sum += rq;
                        win0_card[c1][t] += rq;
                        win0_card[c2][t] += rq;
                    }
                }
            }
        } else if (g0 == i0) {
            // Strictly IP combos at rank `rk`.
            for (unsigned int p = i1; p < g1; ++p) {
                const unsigned int idx_same = entries1[(size_t)p * 3 + 1];
                const unsigned int cards = entries1[(size_t)p * 3 + 2];
                const unsigned int mi = idx_same & 0xFFFFu;
                const unsigned int c1 = cards & 0xFFu;
                const unsigned int c2 = (cards >> 8) & 0xFFu;
                if (valid) {
                    const unsigned long long beaten =
                        win0_sum - win0_card[c1][t] - win0_card[c2][t];
                    if (beaten != 0ull) {
                        const unsigned long long q = beaten << 1;
                        const size_t slot = (size_t)mi * n_act + ai;
                        if (ga >= 0) atomicAdd(&acc1_out[ga_base1 + slot], q);
                        if (gb >= 0) atomicAdd(&acc1_out[gb_base1 + slot], q);
                    }
                    const float rf = r1_pack[(size_t)mi * n_act + ai];
                    if (rf > 0.0f) {
                        const unsigned long long rq = f32_to_u64_q43(rf);
                        win1_sum += rq;
                        win1_card[c1][t] += rq;
                        win1_card[c2][t] += rq;
                    }
                }
            }
        } else {
            // Tie group: both OOP and IP have combos at rank `rk`.
            unsigned long long tie0_sum = 0ull;
            unsigned long long tie1_sum = 0ull;
            for (unsigned int p = i0; p < g0; ++p) {
                const unsigned int mi = entries0[(size_t)p * 3 + 1] & 0xFFFFu;
                const unsigned int cards = entries0[(size_t)p * 3 + 2];
                const unsigned int c1 = cards & 0xFFu;
                const unsigned int c2 = (cards >> 8) & 0xFFu;
                if (valid) {
                    const float rf = r0_pack[(size_t)mi * n_act + ai];
                    if (rf > 0.0f) {
                        const unsigned long long rq = f32_to_u64_q43(rf);
                        tie0_sum += rq;
                        tie0_card[c1][t] += rq;
                        tie0_card[c2][t] += rq;
                    }
                }
            }
            for (unsigned int p = i1; p < g1; ++p) {
                const unsigned int mi = entries1[(size_t)p * 3 + 1] & 0xFFFFu;
                const unsigned int cards = entries1[(size_t)p * 3 + 2];
                const unsigned int c1 = cards & 0xFFu;
                const unsigned int c2 = (cards >> 8) & 0xFFu;
                if (valid) {
                    const float rf = r1_pack[(size_t)mi * n_act + ai];
                    if (rf > 0.0f) {
                        const unsigned long long rq = f32_to_u64_q43(rf);
                        tie1_sum += rq;
                        tie1_card[c1][t] += rq;
                        tie1_card[c2][t] += rq;
                    }
                }
            }

            for (unsigned int p = i0; p < g0; ++p) {
                const unsigned int idx_same = entries0[(size_t)p * 3 + 1];
                const unsigned int cards = entries0[(size_t)p * 3 + 2];
                const unsigned int mi = idx_same & 0xFFFFu;
                const unsigned int same = (idx_same >> 16) & 0xFFFFu;
                const unsigned int c1 = cards & 0xFFu;
                const unsigned int c2 = (cards >> 8) & 0xFFu;
                if (valid) {
                    unsigned long long same_q = 0ull;
                    if (same != 0xFFFFu) {
                        const float sf = r1_pack[(size_t)same * n_act + ai];
                        if (sf > 0.0f) same_q = f32_to_u64_q43(sf);
                    }
                    const unsigned long long beaten =
                        win1_sum - win1_card[c1][t] - win1_card[c2][t];
                    const unsigned long long tied =
                        tie1_sum - tie1_card[c1][t] - tie1_card[c2][t] + same_q;
                    const unsigned long long q = (beaten << 1) + tied;
                    if (q != 0ull) {
                        const size_t slot = (size_t)mi * n_act + ai;
                        if (ga >= 0) atomicAdd(&acc0_out[ga_base0 + slot], q);
                        if (gb >= 0) atomicAdd(&acc0_out[gb_base0 + slot], q);
                    }
                }
            }
            for (unsigned int p = i1; p < g1; ++p) {
                const unsigned int idx_same = entries1[(size_t)p * 3 + 1];
                const unsigned int cards = entries1[(size_t)p * 3 + 2];
                const unsigned int mi = idx_same & 0xFFFFu;
                const unsigned int same = (idx_same >> 16) & 0xFFFFu;
                const unsigned int c1 = cards & 0xFFu;
                const unsigned int c2 = (cards >> 8) & 0xFFu;
                if (valid) {
                    unsigned long long same_q = 0ull;
                    if (same != 0xFFFFu) {
                        const float sf = r0_pack[(size_t)same * n_act + ai];
                        if (sf > 0.0f) same_q = f32_to_u64_q43(sf);
                    }
                    const unsigned long long beaten =
                        win0_sum - win0_card[c1][t] - win0_card[c2][t];
                    const unsigned long long tied =
                        tie0_sum - tie0_card[c1][t] - tie0_card[c2][t] + same_q;
                    const unsigned long long q = (beaten << 1) + tied;
                    if (q != 0ull) {
                        const size_t slot = (size_t)mi * n_act + ai;
                        if (ga >= 0) atomicAdd(&acc1_out[ga_base1 + slot], q);
                        if (gb >= 0) atomicAdd(&acc1_out[gb_base1 + slot], q);
                    }
                }
            }

            for (unsigned int p = i0; p < g0; ++p) {
                const unsigned int mi = entries0[(size_t)p * 3 + 1] & 0xFFFFu;
                const unsigned int cards = entries0[(size_t)p * 3 + 2];
                const unsigned int c1 = cards & 0xFFu;
                const unsigned int c2 = (cards >> 8) & 0xFFu;
                if (valid) {
                    const float rf = r0_pack[(size_t)mi * n_act + ai];
                    if (rf > 0.0f) {
                        const unsigned long long rq = f32_to_u64_q43(rf);
                        win0_sum += rq;
                        win0_card[c1][t] += rq;
                        win0_card[c2][t] += rq;
                        tie0_card[c1][t] = 0ull;
                        tie0_card[c2][t] = 0ull;
                    }
                }
            }
            for (unsigned int p = i1; p < g1; ++p) {
                const unsigned int mi = entries1[(size_t)p * 3 + 1] & 0xFFFFu;
                const unsigned int cards = entries1[(size_t)p * 3 + 2];
                const unsigned int c1 = cards & 0xFFu;
                const unsigned int c2 = (cards >> 8) & 0xFFu;
                if (valid) {
                    const float rf = r1_pack[(size_t)mi * n_act + ai];
                    if (rf > 0.0f) {
                        const unsigned long long rq = f32_to_u64_q43(rf);
                        win1_sum += rq;
                        win1_card[c1][t] += rq;
                        win1_card[c2][t] += rq;
                        tie1_card[c1][t] = 0ull;
                        tie1_card[c2][t] = 0ull;
                    }
                }
            }
        }

        i0 = g0;
        i1 = g1;
    }
}

} // extern "C"
