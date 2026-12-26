#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint BT [[function_constant(0)]]; // compile-time batch tile size (1, 2, 3, 4, or 8)

constant int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// All GGML blocks used here are at least 2-byte aligned (Q8_0=34B, Q6_K=210B, IQ4_XS=136B, Q4_K=144B, Q5_K=176B).
inline float read_f16_aligned(device const uchar* p) {
    return float(*(device const half*)p);
}

inline float read_bf16_aligned(device const uchar* p) {
    uint bits = uint(*(device const ushort*)p) << 16;
    return as_type<float>(bits);
}

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f(float x) {
    return x > 20.0f ? x : log(1.0f + exp(x));
}

// Zero-branch register unpack of Q4_K / Q5_K 12-byte scales from 3 aligned uint32s
inline void unpack_k4_scales(device const uchar* sc_ptr, thread uchar d_out[8], thread uchar m_out[8]) {
    uint s0 = *(device const uint*)(sc_ptr + 0);
    uint s1 = *(device const uint*)(sc_ptr + 4);
    uint s2 = *(device const uint*)(sc_ptr + 8);
    d_out[0] = (s0 >>  0) & 63u; m_out[0] = (s1 >>  0) & 63u;
    d_out[1] = (s0 >>  8) & 63u; m_out[1] = (s1 >>  8) & 63u;
    d_out[2] = (s0 >> 16) & 63u; m_out[2] = (s1 >> 16) & 63u;
    d_out[3] = (s0 >> 24) & 63u; m_out[3] = (s1 >> 24) & 63u;
    d_out[4] = ((s2 >>  0) & 15u) | (((s0 >>  6) & 3u) << 4);
    m_out[4] = ((s2 >>  4) & 15u) | (((s1 >>  6) & 3u) << 4);
    d_out[5] = ((s2 >>  8) & 15u) | (((s0 >> 14) & 3u) << 4);
    m_out[5] = ((s2 >> 12) & 15u) | (((s1 >> 14) & 3u) << 4);
    d_out[6] = ((s2 >> 16) & 15u) | (((s0 >> 22) & 3u) << 4);
    m_out[6] = ((s2 >> 20) & 15u) | (((s1 >> 22) & 3u) << 4);
    d_out[7] = ((s2 >> 24) & 15u) | (((s0 >> 30) & 3u) << 4);
    m_out[7] = ((s2 >> 28) & 15u) | (((s1 >> 30) & 3u) << 4);
}

// Four int8s from a 2-byte-aligned address via direct char2 -> float2 conversion.
inline float4 load_i8x4(device const uchar* p) {
    ushort lo = *(device const ushort*)p;
    ushort hi = *(device const ushort*)(p + 2);
    return float4(float2(as_type<char2>(lo)), float2(as_type<char2>(hi)));
}

// Direct int8 -> half4 from a 2-byte-aligned address (zero float4 round-trip).
inline half4 load_i8x4_h(device const uchar* p) {
    ushort lo = *(device const ushort*)p;
    ushort hi = *(device const ushort*)(p + 2);
    return half4(half2(as_type<char2>(lo)), half2(as_type<char2>(hi)));
}

struct MatMulParams {
    uint K;
    uint N;
    uint B;
    float scale;
};

// ============================================================================
// FAST B==1 VECTORIZED MATVEC KERNELS (Apple M3 Max, aligned vector loads)
// ============================================================================

// --- Q8_0 B==1: 2 rows/SIMD, 4 blocks/iter, aligned half + ushort2 loads ---
kernel void matvec_q8_0(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    uint row0 = (tg_x * n_sg + sg_id) * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;

    uint n_blocks = p.K >> 5;
    ulong row_bytes = ulong(n_blocks) * 34ul;
    device const uchar* rp0 = W + ulong(row0) * row_bytes;
    device const uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    uint b_off = lane >> 3;
    uint e_off = (lane & 7u) << 2;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint ib = b_off; ib < n_blocks; ib += 4u) {
        float4 xv = *(device const float4*)(X + (ib << 5) + e_off);
        device const uchar* b0 = rp0 + ib * 34u;
        acc0 += read_f16_aligned(b0) * dot(load_i8x4(b0 + 2u + e_off), xv);
        if (has_r1) {
            device const uchar* b1 = rp1 + ib * 34u;
            acc1 += read_f16_aligned(b1) * dot(load_i8x4(b1 + 2u + e_off), xv);
        }
    }
    acc0 = simd_sum(acc0);
    if (has_r1) acc1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[row0] = acc0 * p.scale;
        if (has_r1) Y[row0 + 1u] = acc1 * p.scale;
    }
}

// --- Q4_K B==1 (16-byte aligned blocks: half2 dm + zero-branch uint3 scales!) ---
kernel void matvec_q4_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    uint row = tg_x * n_sg + sg_id;
    if (row >= p.N) return;

    uint n_blocks = p.K >> 8;
    device const uchar* row_ptr = W + ulong(row) * ulong(n_blocks) * 144ul;

    float acc = 0.0f;
    for (uint ib = 0; ib < n_blocks; ++ib) {
        device const uchar* blk = row_ptr + ib * 144u;
        half2 dm = *(device const half2*)blk;
        float d = float(dm.x), dmin = float(dm.y);
        uchar sc[8], mn[8];
        unpack_k4_scales(blk + 4, sc, mn);
        device const uchar* qs = blk + 16;
        uint base = ib << 8;

        #pragma unroll
        for (uint c = 0; c < 4u; ++c) {
            uchar q = qs[c * 32u + lane];
            uint col = base + c * 64u + lane;
            acc += (d * float(sc[c * 2u])     * float(q & 0x0Fu) - dmin * float(mn[c * 2u]))     * X[col]
                 + (d * float(sc[c * 2u + 1]) * float(q >> 4)    - dmin * float(mn[c * 2u + 1])) * X[col + 32u];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc * p.scale;
}

// --- Q5_K B==1 (16-byte aligned blocks: half2 dm + zero-branch uint3 scales!) ---
kernel void matvec_q5_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    uint row = tg_x * n_sg + sg_id;
    if (row >= p.N) return;

    uint n_blocks = p.K >> 8;
    device const uchar* row_ptr = W + ulong(row) * ulong(n_blocks) * 176ul;

    float acc = 0.0f;
    for (uint ib = 0; ib < n_blocks; ++ib) {
        device const uchar* blk = row_ptr + ib * 176u;
        half2 dm = *(device const half2*)blk;
        float d = float(dm.x), dmin = float(dm.y);
        uchar sc[8], mn[8];
        unpack_k4_scales(blk + 4, sc, mn);
        uchar qh = blk[16 + lane];
        device const uchar* qs = blk + 48;
        uint base = ib << 8;

        #pragma unroll
        for (uint c = 0; c < 4u; ++c) {
            uchar q = qs[c * 32u + lane];
            uint b1 = (qh & (1u << (2u * c)))      ? 16u : 0u;
            uint b2 = (qh & (1u << (2u * c + 1u))) ? 16u : 0u;
            uint col = base + c * 64u + lane;
            acc += (d * float(sc[c * 2u])     * float((q & 0x0Fu) + b1) - dmin * float(mn[c * 2u]))     * X[col]
                 + (d * float(sc[c * 2u + 1]) * float((q >> 4)    + b2) - dmin * float(mn[c * 2u + 1])) * X[col + 32u];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc * p.scale;
}

// --- Q6_K B==1: 2 rows/SIMD (367+ GB/s on LM Head!) ---
template<bool Indexed>
inline void matvec_q6_k_impl(
    device const uchar* W,
    device const float* X,
    device float* Y,
    constant MatMulParams& p,
    device const uint* row_ids,
    uint tg_x, uint lane, uint sg_id, uint n_sg)
{
    uint row0 = (tg_x * n_sg + sg_id) * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;

    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 210ul;
    uint src0 = Indexed ? row_ids[row0] : row0;
    uint src1 = (Indexed && has_r1) ? row_ids[row0 + 1u] : (row0 + 1u);
    device const uchar* rp0 = W + ulong(src0) * row_bytes;
    device const uchar* rp1 = has_r1 ? (W + ulong(src1) * row_bytes) : rp0;
    uint is = lane >> 4;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint ib = 0; ib < n_blocks; ++ib) {
        device const uchar* b0 = rp0 + ib * 210u;
        device const uchar* b1 = rp1 + ib * 210u;
        float d0 = read_f16_aligned(b0 + 208);
        float d1 = has_r1 ? read_f16_aligned(b1 + 208) : 0.0f;
        uint base = ib << 8;

        for (uint half_i = 0; half_i < 2u; ++half_i) {
            uint col = base + half_i * 128u + lane;
            float xv0 = X[col], xv1 = X[col + 32u], xv2 = X[col + 64u], xv3 = X[col + 96u];

            device const uchar* ql = b0 + half_i * 64u;
            device const uchar* qh = b0 + 128u + half_i * 32u;
            device const int8_t* sc = (device const int8_t*)(b0 + 192u + half_i * 8u);
            uchar ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
            acc0 += d0 * (float(sc[is + 0]) * float(int((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32) * xv0
                        + float(sc[is + 2]) * float(int((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32) * xv1
                        + float(sc[is + 4]) * float(int((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32) * xv2
                        + float(sc[is + 6]) * float(int((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32) * xv3);

            if (has_r1) {
                ql = b1 + half_i * 64u;
                qh = b1 + 128u + half_i * 32u;
                sc = (device const int8_t*)(b1 + 192u + half_i * 8u);
                ql0 = ql[lane]; ql1 = ql[lane + 32u]; qhv = qh[lane];
                acc1 += d1 * (float(sc[is + 0]) * float(int((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32) * xv0
                            + float(sc[is + 2]) * float(int((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32) * xv1
                            + float(sc[is + 4]) * float(int((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32) * xv2
                            + float(sc[is + 6]) * float(int((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32) * xv3);
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (has_r1) acc1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[row0] = acc0 * p.scale;
        if (has_r1) Y[row0 + 1u] = acc1 * p.scale;
    }
}

kernel void matvec_q6_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    matvec_q6_k_impl<false>(W, X, Y, p, nullptr, tg_x, lane, sg_id, n_sg);
}

kernel void matvec_q6_k_rowidx(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    device const uint* row_ids [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    matvec_q6_k_impl<true>(W, X, Y, p, row_ids, tg_x, lane, sg_id, n_sg);
}

kernel void matvec_bf16(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    uint row = tg_x * n_sg + sg_id;
    if (row >= p.N) return;
    device const uchar* row_ptr = W + ulong(row) * ulong(p.K) * 2ul;
    float acc = 0.0f;
    for (uint col = lane * 4u; col < p.K; col += 128u) {
        float4 xv = *(device const float4*)(X + col);
        device const uchar* wp = row_ptr + col * 2u;
        acc += read_bf16_aligned(wp) * xv.x + read_bf16_aligned(wp + 2) * xv.y
             + read_bf16_aligned(wp + 4) * xv.z + read_bf16_aligned(wp + 6) * xv.w;
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc * p.scale;
}

kernel void matvec_f32(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    uint row = tg_x * n_sg + sg_id;
    if (row >= p.N) return;
    device const float* row_ptr = W + ulong(row) * ulong(p.K);
    float acc = 0.0f;
    for (uint col = lane * 4u; col < p.K; col += 128u) {
        acc += dot(*(device const float4*)(row_ptr + col), *(device const float4*)(X + col));
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc * p.scale;
}

// ============================================================================
// FUNCTION-CONSTANT SPECIALIZED BATCHED MATMUL KERNELS (BT = 2, 3, 4, or 8!)
// Compile-time specialization eliminates ALL branches and unused registers!
// Grid: ((N + 3) / 4, (B + BT - 1) / BT, 1), TG: (32, 4, 1)
// ============================================================================

#define MM_FC_HEADER \
    uint row = tg_id.x * 4u + sg_id; \
    if (row >= p.N) return; \
    uint b0 = tg_id.y * BT; \
    uint nb_tok = min(BT, p.B - b0); \
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0; \
    device const float* x0 = X + (b0 + 0u) * p.K; \
    device const float* x1 = (BT > 1u) ? (X + (b0 + min(1u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x2 = (BT > 2u) ? (X + (b0 + min(2u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x3 = (BT > 3u) ? (X + (b0 + min(3u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x4 = (BT > 4u) ? (X + (b0 + min(4u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x5 = (BT > 5u) ? (X + (b0 + min(5u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x6 = (BT > 6u) ? (X + (b0 + min(6u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x7 = (BT > 7u) ? (X + (b0 + min(7u, nb_tok - 1u)) * p.K) : x0;

#define MM_FC_ACC2(col, w1, w2, off2) \
    a0 += w1 * x0[col] + w2 * x0[col + off2]; \
    if (BT > 1u) a1 += w1 * x1[col] + w2 * x1[col + off2]; \
    if (BT > 2u) a2 += w1 * x2[col] + w2 * x2[col + off2]; \
    if (BT > 3u) a3 += w1 * x3[col] + w2 * x3[col + off2]; \
    if (BT > 4u) a4 += w1 * x4[col] + w2 * x4[col + off2]; \
    if (BT > 5u) a5 += w1 * x5[col] + w2 * x5[col + off2]; \
    if (BT > 6u) a6 += w1 * x6[col] + w2 * x6[col + off2]; \
    if (BT > 7u) a7 += w1 * x7[col] + w2 * x7[col + off2];

#define MM_FC_ACC4F(col, wv) \
    a0 += dot(wv, *(device const float4*)(x0 + col)); \
    if (BT > 1u) a1 += dot(wv, *(device const float4*)(x1 + col)); \
    if (BT > 2u) a2 += dot(wv, *(device const float4*)(x2 + col)); \
    if (BT > 3u) a3 += dot(wv, *(device const float4*)(x3 + col)); \
    if (BT > 4u) a4 += dot(wv, *(device const float4*)(x4 + col)); \
    if (BT > 5u) a5 += dot(wv, *(device const float4*)(x5 + col)); \
    if (BT > 6u) a6 += dot(wv, *(device const float4*)(x6 + col)); \
    if (BT > 7u) a7 += dot(wv, *(device const float4*)(x7 + col));

#define MM_FC_FOOTER \
    a0 = simd_sum(a0); \
    if (BT > 1u) a1 = simd_sum(a1); \
    if (BT > 2u) a2 = simd_sum(a2); \
    if (BT > 3u) a3 = simd_sum(a3); \
    if (BT > 4u) a4 = simd_sum(a4); \
    if (BT > 5u) a5 = simd_sum(a5); \
    if (BT > 6u) a6 = simd_sum(a6); \
    if (BT > 7u) a7 = simd_sum(a7); \
    if (lane == 0u) { \
        Y[(b0 + 0u) * p.N + row] = a0 * p.scale; \
        if (BT > 1u && nb_tok > 1u) Y[(b0 + 1u) * p.N + row] = a1 * p.scale; \
        if (BT > 2u && nb_tok > 2u) Y[(b0 + 2u) * p.N + row] = a2 * p.scale; \
        if (BT > 3u && nb_tok > 3u) Y[(b0 + 3u) * p.N + row] = a3 * p.scale; \
        if (BT > 4u && nb_tok > 4u) Y[(b0 + 4u) * p.N + row] = a4 * p.scale; \
        if (BT > 5u && nb_tok > 5u) Y[(b0 + 5u) * p.N + row] = a5 * p.scale; \
        if (BT > 6u && nb_tok > 6u) Y[(b0 + 6u) * p.N + row] = a6 * p.scale; \
        if (BT > 7u && nb_tok > 7u) Y[(b0 + 7u) * p.N + row] = a7 * p.scale; \
    }

#define MM_FC2_HEADER \
    uint row0 = (tg_id.x * 4u + sg_id) * 2u; \
    if (row0 >= p.N) return; \
    bool has_r1 = (row0 + 1u) < p.N; \
    uint b0 = tg_id.y * BT; \
    uint nb_tok = min(BT, p.B - b0); \
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0; \
    float b_0 = 0, b_1 = 0, b_2 = 0, b_3 = 0, b_4 = 0, b_5 = 0, b_6 = 0, b_7 = 0; \
    device const float* x0 = X + (b0 + 0u) * p.K; \
    device const float* x1 = (BT > 1u) ? (X + (b0 + min(1u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x2 = (BT > 2u) ? (X + (b0 + min(2u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x3 = (BT > 3u) ? (X + (b0 + min(3u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x4 = (BT > 4u) ? (X + (b0 + min(4u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x5 = (BT > 5u) ? (X + (b0 + min(5u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x6 = (BT > 6u) ? (X + (b0 + min(6u, nb_tok - 1u)) * p.K) : x0; \
    device const float* x7 = (BT > 7u) ? (X + (b0 + min(7u, nb_tok - 1u)) * p.K) : x0;

#define MM_FC2_ACC4F(col, wv0, wv1) do { \
    float4 xv = *(device const float4*)(x0 + col); a0 += dot(wv0, xv); b_0 += dot(wv1, xv); \
    if (BT > 1u) { xv = *(device const float4*)(x1 + col); a1 += dot(wv0, xv); b_1 += dot(wv1, xv); } \
    if (BT > 2u) { xv = *(device const float4*)(x2 + col); a2 += dot(wv0, xv); b_2 += dot(wv1, xv); } \
    if (BT > 3u) { xv = *(device const float4*)(x3 + col); a3 += dot(wv0, xv); b_3 += dot(wv1, xv); } \
    if (BT > 4u) { xv = *(device const float4*)(x4 + col); a4 += dot(wv0, xv); b_4 += dot(wv1, xv); } \
    if (BT > 5u) { xv = *(device const float4*)(x5 + col); a5 += dot(wv0, xv); b_5 += dot(wv1, xv); } \
    if (BT > 6u) { xv = *(device const float4*)(x6 + col); a6 += dot(wv0, xv); b_6 += dot(wv1, xv); } \
    if (BT > 7u) { xv = *(device const float4*)(x7 + col); a7 += dot(wv0, xv); b_7 += dot(wv1, xv); } \
} while (0)

#define MM_FC2_ACC2(col, w01, w02, w11, w12, off2) do { \
    float xv1 = x0[col], xv2 = x0[col + off2]; a0 += w01 * xv1 + w02 * xv2; b_0 += w11 * xv1 + w12 * xv2; \
    if (BT > 1u) { xv1 = x1[col]; xv2 = x1[col + off2]; a1 += w01 * xv1 + w02 * xv2; b_1 += w11 * xv1 + w12 * xv2; } \
    if (BT > 2u) { xv1 = x2[col]; xv2 = x2[col + off2]; a2 += w01 * xv1 + w02 * xv2; b_2 += w11 * xv1 + w12 * xv2; } \
    if (BT > 3u) { xv1 = x3[col]; xv2 = x3[col + off2]; a3 += w01 * xv1 + w02 * xv2; b_3 += w11 * xv1 + w12 * xv2; } \
    if (BT > 4u) { xv1 = x4[col]; xv2 = x4[col + off2]; a4 += w01 * xv1 + w02 * xv2; b_4 += w11 * xv1 + w12 * xv2; } \
    if (BT > 5u) { xv1 = x5[col]; xv2 = x5[col + off2]; a5 += w01 * xv1 + w02 * xv2; b_5 += w11 * xv1 + w12 * xv2; } \
    if (BT > 6u) { xv1 = x6[col]; xv2 = x6[col + off2]; a6 += w01 * xv1 + w02 * xv2; b_6 += w11 * xv1 + w12 * xv2; } \
    if (BT > 7u) { xv1 = x7[col]; xv2 = x7[col + off2]; a7 += w01 * xv1 + w02 * xv2; b_7 += w11 * xv1 + w12 * xv2; } \
} while (0)

#define MM_FC2_FOOTER \
    a0 = simd_sum(a0); b_0 = simd_sum(b_0); \
    if (BT > 1u) { a1 = simd_sum(a1); b_1 = simd_sum(b_1); } \
    if (BT > 2u) { a2 = simd_sum(a2); b_2 = simd_sum(b_2); } \
    if (BT > 3u) { a3 = simd_sum(a3); b_3 = simd_sum(b_3); } \
    if (BT > 4u) { a4 = simd_sum(a4); b_4 = simd_sum(b_4); } \
    if (BT > 5u) { a5 = simd_sum(a5); b_5 = simd_sum(b_5); } \
    if (BT > 6u) { a6 = simd_sum(a6); b_6 = simd_sum(b_6); } \
    if (BT > 7u) { a7 = simd_sum(a7); b_7 = simd_sum(b_7); } \
    if (lane == 0u) { \
        Y[(b0 + 0u) * p.N + row0] = a0 * p.scale; \
        if (BT > 1u && nb_tok > 1u) Y[(b0 + 1u) * p.N + row0] = a1 * p.scale; \
        if (BT > 2u && nb_tok > 2u) Y[(b0 + 2u) * p.N + row0] = a2 * p.scale; \
        if (BT > 3u && nb_tok > 3u) Y[(b0 + 3u) * p.N + row0] = a3 * p.scale; \
        if (BT > 4u && nb_tok > 4u) Y[(b0 + 4u) * p.N + row0] = a4 * p.scale; \
        if (BT > 5u && nb_tok > 5u) Y[(b0 + 5u) * p.N + row0] = a5 * p.scale; \
        if (BT > 6u && nb_tok > 6u) Y[(b0 + 6u) * p.N + row0] = a6 * p.scale; \
        if (BT > 7u && nb_tok > 7u) Y[(b0 + 7u) * p.N + row0] = a7 * p.scale; \
        if (has_r1) { \
            uint row1 = row0 + 1u; \
            Y[(b0 + 0u) * p.N + row1] = b_0 * p.scale; \
            if (BT > 1u && nb_tok > 1u) Y[(b0 + 1u) * p.N + row1] = b_1 * p.scale; \
            if (BT > 2u && nb_tok > 2u) Y[(b0 + 2u) * p.N + row1] = b_2 * p.scale; \
            if (BT > 3u && nb_tok > 3u) Y[(b0 + 3u) * p.N + row1] = b_3 * p.scale; \
            if (BT > 4u && nb_tok > 4u) Y[(b0 + 4u) * p.N + row1] = b_4 * p.scale; \
            if (BT > 5u && nb_tok > 5u) Y[(b0 + 5u) * p.N + row1] = b_5 * p.scale; \
            if (BT > 6u && nb_tok > 6u) Y[(b0 + 6u) * p.N + row1] = b_6 * p.scale; \
            if (BT > 7u && nb_tok > 7u) Y[(b0 + 7u) * p.N + row1] = b_7 * p.scale; \
        } \
    }

// 2 rows/SIMD batched Q8_0: halves X L1/LSU traffic and doubles DRAM MLP.
kernel void matmul_q8_0(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MM_FC2_HEADER
    uint n_blocks = p.K >> 5;
    ulong row_bytes = ulong(n_blocks) * 34ul;
    device const uchar* rp0 = W + ulong(row0) * row_bytes;
    device const uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    uint b_off = lane >> 3;
    uint e_off = (lane & 7u) << 2;

    for (uint ib = b_off; ib < n_blocks; ib += 4u) {
        device const uchar* blk0 = rp0 + ib * 34u;
        device const uchar* blk1 = rp1 + ib * 34u;
        float4 wv0 = load_i8x4(blk0 + 2u + e_off) * read_f16_aligned(blk0);
        float4 wv1 = load_i8x4(blk1 + 2u + e_off) * read_f16_aligned(blk1);
        uint col = (ib << 5) + e_off;
        MM_FC2_ACC4F(col, wv0, wv1);
    }
    MM_FC2_FOOTER
}

kernel void matmul_q4_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MM_FC_HEADER
    uint n_blocks = p.K >> 8;
    device const uchar* row_ptr = W + ulong(row) * ulong(n_blocks) * 144ul;

    for (uint ib = 0; ib < n_blocks; ++ib) {
        device const uchar* blk = row_ptr + ib * 144u;
        half2 dm = *(device const half2*)blk;
        float d = float(dm.x), dmin = float(dm.y);
        uchar sc[8], mn[8];
        unpack_k4_scales(blk + 4, sc, mn);
        device const uchar* qs = blk + 16;
        uint base = ib << 8;

        #pragma unroll
        for (uint c = 0; c < 4u; ++c) {
            uchar q = qs[c * 32u + lane];
            float w1 = d * float(sc[c * 2u])     * float(q & 0x0Fu) - dmin * float(mn[c * 2u]);
            float w2 = d * float(sc[c * 2u + 1]) * float(q >> 4)    - dmin * float(mn[c * 2u + 1]);
            uint col = base + c * 64u + lane;
            MM_FC_ACC2(col, w1, w2, 32u);
        }
    }
    MM_FC_FOOTER
}

// 2 rows/SIMD batched Q5_K (GDN wqkv_z 519 MB): halves X loads across rows.
kernel void matmul_q5_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MM_FC2_HEADER
    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 176ul;
    device const uchar* rp0 = W + ulong(row0) * row_bytes;
    device const uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;

    for (uint ib = 0; ib < n_blocks; ++ib) {
        device const uchar* blk0 = rp0 + ib * 176u;
        device const uchar* blk1 = rp1 + ib * 176u;
        half2 dm0 = *(device const half2*)blk0, dm1 = *(device const half2*)blk1;
        float d0 = float(dm0.x), dmin0 = float(dm0.y);
        float d1 = float(dm1.x), dmin1 = float(dm1.y);
        uchar sc0[8], mn0[8], sc1[8], mn1[8];
        unpack_k4_scales(blk0 + 4, sc0, mn0);
        unpack_k4_scales(blk1 + 4, sc1, mn1);
        uchar qh0 = blk0[16 + lane], qh1 = blk1[16 + lane];
        device const uchar* qs0 = blk0 + 48;
        device const uchar* qs1 = blk1 + 48;
        uint base = ib << 8;

        #pragma unroll
        for (uint c = 0; c < 4u; ++c) {
            uchar q0 = qs0[c * 32u + lane], q1 = qs1[c * 32u + lane];
            uint m1 = 1u << (2u * c), m2 = 1u << (2u * c + 1u);
            float w01 = d0 * float(sc0[c * 2u])     * float((q0 & 0x0Fu) + ((qh0 & m1) ? 16u : 0u)) - dmin0 * float(mn0[c * 2u]);
            float w02 = d0 * float(sc0[c * 2u + 1]) * float((q0 >> 4)    + ((qh0 & m2) ? 16u : 0u)) - dmin0 * float(mn0[c * 2u + 1]);
            float w11 = d1 * float(sc1[c * 2u])     * float((q1 & 0x0Fu) + ((qh1 & m1) ? 16u : 0u)) - dmin1 * float(mn1[c * 2u]);
            float w12 = d1 * float(sc1[c * 2u + 1]) * float((q1 >> 4)    + ((qh1 & m2) ? 16u : 0u)) - dmin1 * float(mn1[c * 2u + 1]);
            uint col = base + c * 64u + lane;
            MM_FC2_ACC2(col, w01, w02, w11, w12, 32u);
        }
    }
    MM_FC2_FOOTER
}

// 2 rows/SIMD batched Q6_K (LM head 417 MB): halves X loads across rows.
template<bool Indexed>
inline void matmul_q6_k_impl(
    device const uchar* W,
    device const float* X,
    device float* Y,
    constant MatMulParams& p,
    device const uint* row_ids,
    uint3 tg_id, uint lane, uint sg_id)
{
    MM_FC2_HEADER
    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 210ul;
    uint src0 = Indexed ? row_ids[row0] : row0;
    uint src1 = (Indexed && has_r1) ? row_ids[row0 + 1u] : (row0 + 1u);
    device const uchar* rp0 = W + ulong(src0) * row_bytes;
    device const uchar* rp1 = has_r1 ? (W + ulong(src1) * row_bytes) : rp0;
    uint is = lane >> 4;

    for (uint ib = 0; ib < n_blocks; ++ib) {
        device const uchar* blk0 = rp0 + ib * 210u;
        device const uchar* blk1 = rp1 + ib * 210u;
        float d0 = read_f16_aligned(blk0 + 208);
        float d1 = read_f16_aligned(blk1 + 208);
        uint base = ib << 8;

        for (uint half_i = 0; half_i < 2u; ++half_i) {
            device const uchar* ql0p = blk0 + half_i * 64u;
            device const uchar* qh0p = blk0 + 128u + half_i * 32u;
            device const int8_t* sc0 = (device const int8_t*)(blk0 + 192u + half_i * 8u);
            uchar ql00 = ql0p[lane], ql01 = ql0p[lane + 32u], qhv0 = qh0p[lane];
            float w01 = d0 * float(sc0[is + 0]) * float(int((ql00 & 0x0Fu) | (((qhv0 >> 0) & 3u) << 4)) - 32);
            float w02 = d0 * float(sc0[is + 2]) * float(int((ql01 & 0x0Fu) | (((qhv0 >> 2) & 3u) << 4)) - 32);
            float w03 = d0 * float(sc0[is + 4]) * float(int((ql00 >> 4)    | (((qhv0 >> 4) & 3u) << 4)) - 32);
            float w04 = d0 * float(sc0[is + 6]) * float(int((ql01 >> 4)    | (((qhv0 >> 6) & 3u) << 4)) - 32);

            device const uchar* ql1p = blk1 + half_i * 64u;
            device const uchar* qh1p = blk1 + 128u + half_i * 32u;
            device const int8_t* sc1 = (device const int8_t*)(blk1 + 192u + half_i * 8u);
            uchar ql10 = ql1p[lane], ql11 = ql1p[lane + 32u], qhv1 = qh1p[lane];
            float w11 = d1 * float(sc1[is + 0]) * float(int((ql10 & 0x0Fu) | (((qhv1 >> 0) & 3u) << 4)) - 32);
            float w12 = d1 * float(sc1[is + 2]) * float(int((ql11 & 0x0Fu) | (((qhv1 >> 2) & 3u) << 4)) - 32);
            float w13 = d1 * float(sc1[is + 4]) * float(int((ql10 >> 4)    | (((qhv1 >> 4) & 3u) << 4)) - 32);
            float w14 = d1 * float(sc1[is + 6]) * float(int((ql11 >> 4)    | (((qhv1 >> 6) & 3u) << 4)) - 32);

            uint col = base + half_i * 128u + lane;
            #define Q6_ACC_TOK(xp, aa, bb) do { \
                float xv0 = xp[col], xv1 = xp[col + 32u], xv2 = xp[col + 64u], xv3 = xp[col + 96u]; \
                aa += w01 * xv0 + w02 * xv1 + w03 * xv2 + w04 * xv3; \
                bb += w11 * xv0 + w12 * xv1 + w13 * xv2 + w14 * xv3; \
            } while (0)
            Q6_ACC_TOK(x0, a0, b_0);
            if (BT > 1u) Q6_ACC_TOK(x1, a1, b_1);
            if (BT > 2u) Q6_ACC_TOK(x2, a2, b_2);
            if (BT > 3u) Q6_ACC_TOK(x3, a3, b_3);
            if (BT > 4u) Q6_ACC_TOK(x4, a4, b_4);
            if (BT > 5u) Q6_ACC_TOK(x5, a5, b_5);
            if (BT > 6u) Q6_ACC_TOK(x6, a6, b_6);
            if (BT > 7u) Q6_ACC_TOK(x7, a7, b_7);
            #undef Q6_ACC_TOK
        }
    }
    MM_FC2_FOOTER
}

kernel void matmul_q6_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    matmul_q6_k_impl<false>(W, X, Y, p, nullptr, tg_id, lane, sg_id);
}

kernel void matmul_q6_k_rowidx(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    device const uint* row_ids [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    matmul_q6_k_impl<true>(W, X, Y, p, row_ids, tg_id, lane, sg_id);
}

kernel void matmul_iq4_xs(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MM_FC_HEADER
    uint n_blocks = p.K >> 8;
    device const uchar* row_ptr = W + ulong(row) * ulong(n_blocks) * 136ul;
    uint sub_off = lane >> 4;
    uint j = lane & 15u;

    for (uint ib = 0; ib < n_blocks; ++ib) {
        device const uchar* blk = row_ptr + ib * 136u;
        float d = read_f16_aligned(blk);
        ushort scales_h = *(device const ushort*)(blk + 2);
        device const uchar* scales_l = blk + 4;
        device const uchar* qs = blk + 8;
        uint base = ib << 8;

        for (uint g = 0; g < 4u; ++g) {
            uint sb = g * 2u + sub_off;
            uint ls = ((scales_l[sb >> 1] >> (4u * (sb & 1u))) & 0x0Fu) | (((scales_h >> (2u * sb)) & 3u) << 4);
            float dl = d * float(int(ls) - 32);
            uchar q = qs[sb * 16u + j];
            float w1 = dl * float(KVALUES_IQ4NL[q & 0x0Fu]);
            float w2 = dl * float(KVALUES_IQ4NL[q >> 4]);
            uint col = base + sb * 32u + j;
            MM_FC_ACC2(col, w1, w2, 16u);
        }
    }
    MM_FC_FOOTER
}

kernel void matmul_bf16(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MM_FC_HEADER
    device const uchar* row_ptr = W + ulong(row) * ulong(p.K) * 2ul;
    for (uint col = lane * 4u; col < p.K; col += 128u) {
        device const uchar* wp = row_ptr + col * 2u;
        float4 wv = float4(read_bf16_aligned(wp), read_bf16_aligned(wp + 2),
                           read_bf16_aligned(wp + 4), read_bf16_aligned(wp + 6));
        MM_FC_ACC4F(col, wv);
    }
    MM_FC_FOOTER
}

kernel void matmul_f16(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MM_FC_HEADER
    device const uchar* row_ptr = W + ulong(row) * ulong(p.K) * 2ul;
    for (uint col = lane * 4u; col < p.K; col += 128u) {
        device const uchar* wp = row_ptr + col * 2u;
        float4 wv = float4(read_f16_aligned(wp), read_f16_aligned(wp + 2),
                           read_f16_aligned(wp + 4), read_f16_aligned(wp + 6));
        MM_FC_ACC4F(col, wv);
    }
    MM_FC_FOOTER
}

kernel void matmul_f32(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MM_FC_HEADER
    device const float* row_ptr = W + ulong(row) * ulong(p.K);
    for (uint col = lane * 4u; col < p.K; col += 128u) {
        float4 wv = *(device const float4*)(row_ptr + col);
        MM_FC_ACC4F(col, wv);
    }
    MM_FC_FOOTER
}

// ============================================================================
// Token Embedding Lookup -> broadcast to hc streams
// ============================================================================
struct EmbedParams { uint n_embd, hc, qtype; };

kernel void embed_tokens_hc(
    device const uchar* W [[buffer(0)]],
    device const int* tokens [[buffer(1)]],
    device float* out_hc [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint tok = uint(tokens[tg_id]);
    uint n_embd = p.n_embd;

    for (uint col = tid; col < n_embd; col += 256u) {
        float val = 0.0f;
        if (p.qtype == 13u) {
            uint n_blocks = n_embd >> 8, ib = col >> 8, r = col & 255u;
            device const uchar* blk = W + (ulong(tok) * ulong(n_blocks) + ib) * 176ul;
            half2 dm = *(device const half2*)blk;
            uint c = r >> 6, in_c = r & 63u, is_hi = in_c >> 5, l = in_c & 31u;
            uchar sc[8], mn[8]; unpack_k4_scales(blk + 4, sc, mn);
            uchar qh = blk[16 + l], ql = blk[48 + c * 32u + l];
            uint q4 = is_hi ? (ql >> 4) : (ql & 0x0Fu);
            uint bit = (qh & (1u << (2u * c + is_hi))) ? 16u : 0u;
            val = float(dm.x) * float(sc[c * 2u + is_hi]) * float(q4 + bit) - float(dm.y) * float(mn[c * 2u + is_hi]);
        } else if (p.qtype == 12u) {
            uint n_blocks = n_embd >> 8, ib = col >> 8, r = col & 255u;
            device const uchar* blk = W + (ulong(tok) * ulong(n_blocks) + ib) * 144ul;
            half2 dm = *(device const half2*)blk;
            uint c = r >> 6, in_c = r & 63u, is_hi = in_c >> 5, l = in_c & 31u;
            uchar sc[8], mn[8]; unpack_k4_scales(blk + 4, sc, mn);
            uchar ql = blk[16 + c * 32u + l];
            val = float(dm.x) * float(sc[c * 2u + is_hi]) * float(is_hi ? (ql >> 4) : (ql & 0x0Fu)) - float(dm.y) * float(mn[c * 2u + is_hi]);
        } else if (p.qtype == 14u) {
            uint n_blocks = n_embd >> 8, ib = col >> 8, r = col & 255u;
            device const uchar* blk = W + (ulong(tok) * ulong(n_blocks) + ib) * 210ul;
            float d = read_f16_aligned(blk + 208);
            uint half_i = r >> 7, hr = r & 127u, qgrp = hr >> 5, l = hr & 31u;
            device const uchar* ql = blk + half_i * 64u;
            device const uchar* qh = blk + 128u + half_i * 32u;
            device const int8_t* sc = (device const int8_t*)(blk + 192u + half_i * 8u);
            uchar qlv = ql[l + ((qgrp & 1u) ? 32u : 0u)];
            uint lo4 = (qgrp < 2u) ? (qlv & 0x0Fu) : (qlv >> 4);
            uint hi2 = (qh[l] >> (2u * qgrp)) & 3u;
            val = d * float(sc[(l >> 4) + 2u * qgrp]) * float(int(lo4 | (hi2 << 4)) - 32);
        } else if (p.qtype == 8u) {
            uint n_blocks = n_embd >> 5, ib = col >> 5, l = col & 31u;
            device const uchar* blk = W + (ulong(tok) * ulong(n_blocks) + ib) * 34ul;
            val = read_f16_aligned(blk) * float(int8_t(blk[2 + l]));
        } else if (p.qtype == 20u) {
            uint n_blocks = n_embd >> 5, ib = col >> 5, l = col & 31u;
            device const uchar* blk = W + (ulong(tok) * ulong(n_blocks) + ib) * 18ul;
            uchar q = blk[2u + (l & 15u)];
            val = read_f16_aligned(blk) * float(KVALUES_IQ4NL[(l < 16u) ? (q & 0x0Fu) : (q >> 4)]);
        } else if (p.qtype == 30u) {
            val = read_bf16_aligned(W + (ulong(tok) * ulong(n_embd) + col) * 2ul);
        } else if (p.qtype == 1u) {
            val = read_f16_aligned(W + (ulong(tok) * ulong(n_embd) + col) * 2ul);
        } else {
            val = ((device const float*)W)[ulong(tok) * ulong(n_embd) + col];
        }
        for (uint c = 0; c < p.hc; ++c) out_hc[(tg_id * p.hc + c) * n_embd + col] = val;
    }
}

// ============================================================================
// Hyper-Connections (HC) — Batched & Fused (reads weights ONCE per BT tokens!)
// ============================================================================
struct RMSParams { uint dim, n_rows; float eps; uint weight_stride; };

kernel void rms_norm_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RMSParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    device const float* xr = X + ulong(row) * ulong(p.dim);
    device const float* wr = W + ulong(row % p.weight_stride) * ulong(p.dim);
    device float* yr = Y + ulong(row) * ulong(p.dim);

    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.dim; i += 1024u) {
        float4 v = *(device const float4*)(xr + i);
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sbuf[8];
    if (lane == 0u) sbuf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum(lane < 8u ? sbuf[lane] : 0.0f);
        if (lane == 0u) sbuf[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    for (uint i = tid * 4u; i < p.dim; i += 1024u) {
        *(device float4*)(yr + i) = (*(device const float4*)(xr + i)) * inv * (*(device const float4*)(wr + i));
    }
}

// FUSED hc_down_inject (Q8_0, K=8192, N=260) + scale(0.25) + split SiLU — supports BT=1,2,3,4,8!
// Grid: (lr + hc, (B + BT - 1) / BT, 1), TG: (32, 2, 1)
kernel void hc_down_inject_silu_q8_0(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* lo_out [[buffer(2)]],
    device float* inj_out [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& lr [[buffer(5)]],
    constant uint& hc [[buffer(6)]],
    constant uint& B [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x;
    uint b0 = tg_id.y * BT;
    uint nb_tok = min(BT, B - b0);
    uint n_blocks = K >> 5;
    device const uchar* rp = W + ulong(row) * ulong(n_blocks) * 34ul;
    uint b_off = sg_id * 4u + (lane >> 3);
    uint e_off = (lane & 7u) << 2;

    device const float* x0 = X + (b0 + 0u) * K;
    device const float* x1 = (BT > 1u) ? (X + (b0 + min(1u, nb_tok - 1u)) * K) : x0;
    device const float* x2 = (BT > 2u) ? (X + (b0 + min(2u, nb_tok - 1u)) * K) : x0;
    device const float* x3 = (BT > 3u) ? (X + (b0 + min(3u, nb_tok - 1u)) * K) : x0;
    device const float* x4 = (BT > 4u) ? (X + (b0 + min(4u, nb_tok - 1u)) * K) : x0;
    device const float* x5 = (BT > 5u) ? (X + (b0 + min(5u, nb_tok - 1u)) * K) : x0;
    device const float* x6 = (BT > 6u) ? (X + (b0 + min(6u, nb_tok - 1u)) * K) : x0;
    device const float* x7 = (BT > 7u) ? (X + (b0 + min(7u, nb_tok - 1u)) * K) : x0;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (uint ib = b_off; ib < n_blocks; ib += 8u) {
        device const uchar* blk = rp + ib * 34u;
        float4 wv = load_i8x4(blk + 2u + e_off) * read_f16_aligned(blk);
        uint col = (ib << 5) + e_off;
        MM_FC_ACC4F(col, wv);
    }

    a0 = simd_sum(a0);
    if (BT > 1u) a1 = simd_sum(a1);
    if (BT > 2u) a2 = simd_sum(a2);
    if (BT > 3u) a3 = simd_sum(a3);
    if (BT > 4u) a4 = simd_sum(a4);
    if (BT > 5u) a5 = simd_sum(a5);
    if (BT > 6u) a6 = simd_sum(a6);
    if (BT > 7u) a7 = simd_sum(a7);

    threadgroup float sbuf[2][8];
    if (lane == 0u) {
        sbuf[sg_id][0] = a0;
        if (BT > 1u) sbuf[sg_id][1] = a1;
        if (BT > 2u) sbuf[sg_id][2] = a2;
        if (BT > 3u) sbuf[sg_id][3] = a3;
        if (BT > 4u) sbuf[sg_id][4] = a4;
        if (BT > 5u) sbuf[sg_id][5] = a5;
        if (BT > 6u) sbuf[sg_id][6] = a6;
        if (BT > 7u) sbuf[sg_id][7] = a7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u && lane < nb_tok) {
        float val = (sbuf[0][lane] + sbuf[1][lane]) * (1.0f / float(hc));
        uint tok = b0 + lane;
        if (row < lr) lo_out[tok * lr + row] = silu_f(val);
        else          inj_out[tok * hc + (row - lr)] = val;
    }
}

kernel void hc_split_silu(
    device const float* lo_inj [[buffer(0)]],
    device float* lo_out [[buffer(1)]],
    device float* inj_out [[buffer(2)]],
    constant uint& lr [[buffer(3)]],
    constant uint& hc [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint stride = lr + hc;
    if (tid < lr) lo_out[b * lr + tid] = silu_f(lo_inj[b * stride + tid]);
    if (tid < hc) inj_out[b * hc + tid] = lo_inj[b * stride + lr + tid];
}

kernel void silu_inplace(
    device float* X [[buffer(0)]],
    constant uint& N [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) X[gid] = silu_f(X[gid]);
}

template <bool Q6>
static inline __attribute__((always_inline)) void hc_gate_accumulate(
    device const float* row, device const float* xn, uint xn_index, uint lane, uint col0, uint col1,
    float4 weights0, float4 weights1, float4 lo_first, float4 lo_last, thread float& sum)
{
    float g;
    if (Q6 && BT == 1u) {
        g = simd_sum(weights0.x*lo_first.x + weights0.y*lo_first.y + weights0.z*lo_first.z + weights0.w*lo_first.w
                   + weights1.x*lo_last.x + weights1.y*lo_last.y + weights1.z*lo_last.z + weights1.w*lo_last.w);
    } else if (Q6) {
        g = simd_sum(weights0.x*row[lane] + weights0.y*row[lane + 32u] + weights0.z*row[lane + 64u] + weights0.w*row[lane + 96u]
                   + weights1.x*row[lane + 128u] + weights1.y*row[lane + 160u] + weights1.z*row[lane + 192u] + weights1.w*row[lane + 224u]);
    } else {
        g = simd_sum(dot(weights0, *(device const float4*)(row + col0))
                   + dot(weights1, *(device const float4*)(row + col1)));
    }
    if (lane == 0u) sum += xn[xn_index] * sigmoid_f(g);
}

template <bool Q6>
static inline __attribute__((always_inline)) void hc_up_gate_mean(
    device const uchar* W_up, device const float* lo, device const float* xn, device float* mixed,
    uint n_embd, uint B, uint2 tg_id, uint lane, uint sg_id)
{
    uint i = tg_id.x * 4u + sg_id;
    if (i >= n_embd) return;
    uint b0 = tg_id.y * BT;
    uint nb_tok = min(BT, B - b0);
    uint is = lane >> 4;
    uint b_off = lane >> 3;
    uint e_off = (lane & 7u) << 2;
    uint col0 = (b_off << 5) + e_off;
    uint col1 = ((b_off + 4u) << 5) + e_off;

    device const float* l0 = lo + (b0 + 0u) * 256u;
    device const float* l1 = (BT > 1u) ? (lo + (b0 + min(1u, nb_tok - 1u)) * 256u) : l0;
    device const float* l2 = (BT > 2u) ? (lo + (b0 + min(2u, nb_tok - 1u)) * 256u) : l0;
    device const float* l3 = (BT > 3u) ? (lo + (b0 + min(3u, nb_tok - 1u)) * 256u) : l0;
    device const float* l4 = (BT > 4u) ? (lo + (b0 + min(4u, nb_tok - 1u)) * 256u) : l0;
    device const float* l5 = (BT > 5u) ? (lo + (b0 + min(5u, nb_tok - 1u)) * 256u) : l0;
    device const float* l6 = (BT > 6u) ? (lo + (b0 + min(6u, nb_tok - 1u)) * 256u) : l0;
    device const float* l7 = (BT > 7u) ? (lo + (b0 + min(7u, nb_tok - 1u)) * 256u) : l0;

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    float4 lo_first = float4(0.0f), lo_last = float4(0.0f);
    if (Q6 && BT == 1u) {
        lo_first = float4(l0[lane], l0[lane + 32u], l0[lane + 64u], l0[lane + 96u]);
        lo_last = float4(l0[lane + 128u], l0[lane + 160u], l0[lane + 192u], l0[lane + 224u]);
    }

    for (uint c = 0; c < 4u; ++c) {
        float4 weights0, weights1;
        if (Q6) {
            device const uchar* blk = W_up + ulong(c * n_embd + i) * 210ul;
            float d = read_f16_aligned(blk + 208);

            uchar ql0 = blk[lane], ql1 = blk[lane + 32u], qhv = blk[128u + lane];
            device const int8_t* sc0 = (device const int8_t*)(blk + 192u);
            float w0 = d * float(sc0[is + 0]) * float(int((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32);
            float w1 = d * float(sc0[is + 2]) * float(int((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32);
            float w2 = d * float(sc0[is + 4]) * float(int((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32);
            float w3 = d * float(sc0[is + 6]) * float(int((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32);

            ql0 = blk[64u + lane]; ql1 = blk[96u + lane]; qhv = blk[160u + lane];
            device const int8_t* sc1 = (device const int8_t*)(blk + 200u);
            float w4 = d * float(sc1[is + 0]) * float(int((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32);
            float w5 = d * float(sc1[is + 2]) * float(int((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32);
            float w6 = d * float(sc1[is + 4]) * float(int((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32);
            float w7 = d * float(sc1[is + 6]) * float(int((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32);
            weights0 = float4(w0, w1, w2, w3);
            weights1 = float4(w4, w5, w6, w7);
        } else {
            device const uchar* rp = W_up + ulong(c * n_embd + i) * 272ul;
            device const uchar* blk0 = rp + b_off * 34u;
            device const uchar* blk1 = rp + (b_off + 4u) * 34u;
            float4 wv0 = load_i8x4(blk0 + 2u + e_off) * read_f16_aligned(blk0);
            float4 wv1 = load_i8x4(blk1 + 2u + e_off) * read_f16_aligned(blk1);
            weights0 = wv0;
            weights1 = wv1;
        }

        hc_gate_accumulate<Q6>(l0, xn, (b0 * 4u + c) * n_embd + i,
                               lane, col0, col1, weights0, weights1, lo_first, lo_last, s0);
        if (BT > 1u && nb_tok > 1u) {
            hc_gate_accumulate<Q6>(l1, xn, ((b0 + 1u) * 4u + c) * n_embd + i,
                                   lane, col0, col1, weights0, weights1, lo_first, lo_last, s1);
        }
        if (BT > 2u && nb_tok > 2u) {
            hc_gate_accumulate<Q6>(l2, xn, ((b0 + 2u) * 4u + c) * n_embd + i,
                                   lane, col0, col1, weights0, weights1, lo_first, lo_last, s2);
        }
        if (BT > 3u && nb_tok > 3u) {
            hc_gate_accumulate<Q6>(l3, xn, ((b0 + 3u) * 4u + c) * n_embd + i,
                                   lane, col0, col1, weights0, weights1, lo_first, lo_last, s3);
        }
        if (BT > 4u && nb_tok > 4u) {
            hc_gate_accumulate<Q6>(l4, xn, ((b0 + 4u) * 4u + c) * n_embd + i,
                                   lane, col0, col1, weights0, weights1, lo_first, lo_last, s4);
        }
        if (BT > 5u && nb_tok > 5u) {
            hc_gate_accumulate<Q6>(l5, xn, ((b0 + 5u) * 4u + c) * n_embd + i,
                                   lane, col0, col1, weights0, weights1, lo_first, lo_last, s5);
        }
        if (BT > 6u && nb_tok > 6u) {
            hc_gate_accumulate<Q6>(l6, xn, ((b0 + 6u) * 4u + c) * n_embd + i,
                                   lane, col0, col1, weights0, weights1, lo_first, lo_last, s6);
        }
        if (BT > 7u && nb_tok > 7u) {
            hc_gate_accumulate<Q6>(l7, xn, ((b0 + 7u) * 4u + c) * n_embd + i,
                                   lane, col0, col1, weights0, weights1, lo_first, lo_last, s7);
        }
    }
    if (lane == 0u) {
        mixed[(b0 + 0u) * n_embd + i] = s0 * 0.25f;
        if (BT > 1u && nb_tok > 1u) mixed[(b0 + 1u) * n_embd + i] = s1 * 0.25f;
        if (BT > 2u && nb_tok > 2u) mixed[(b0 + 2u) * n_embd + i] = s2 * 0.25f;
        if (BT > 3u && nb_tok > 3u) mixed[(b0 + 3u) * n_embd + i] = s3 * 0.25f;
        if (BT > 4u && nb_tok > 4u) mixed[(b0 + 4u) * n_embd + i] = s4 * 0.25f;
        if (BT > 5u && nb_tok > 5u) mixed[(b0 + 5u) * n_embd + i] = s5 * 0.25f;
        if (BT > 6u && nb_tok > 6u) mixed[(b0 + 6u) * n_embd + i] = s6 * 0.25f;
        if (BT > 7u && nb_tok > 7u) mixed[(b0 + 7u) * n_embd + i] = s7 * 0.25f;
    }
}

// FUSED & BATCHED hc_up (Q6_K, K=256, N=8192) + sigmoid gate + stream mean!
// Reads W_up ONLY ONCE across BT tokens (4x faster on MTP, 8x faster on prefill!)
// Grid: (2048 / 4 = 512, (B + BT - 1) / BT, 1), TG: (32, 4, 1)
kernel void hc_up_gate_mean_q6k(
    device const uchar* W_up [[buffer(0)]],
    device const float* lo [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device float* mixed [[buffer(3)]],
    constant uint& n_embd [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    hc_up_gate_mean<true>(W_up, lo, xn, mixed, n_embd, B, tg_id, lane, sg_id);
}

// FUSED & BATCHED hc_up (Q8_0, K=256, N=8192) + sigmoid gate + stream mean
kernel void hc_up_gate_mean_q8_0(
    device const uchar* W_up [[buffer(0)]],
    device const float* lo [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device float* mixed [[buffer(3)]],
    constant uint& n_embd [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    hc_up_gate_mean<false>(W_up, lo, xn, mixed, n_embd, B, tg_id, lane, sg_id);
}

kernel void hc_gate_mean(
    device const float* xn [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* mixed [[buffer(2)]],
    constant uint& n_embd [[buffer(3)]],
    constant uint& hc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, b = gid.y;
    if (i >= n_embd) return;
    float sum = 0.0f;
    uint base = b * hc * n_embd + i;
    for (uint c = 0; c < hc; ++c) { uint idx = base + c * n_embd; sum += xn[idx] * sigmoid_f(gate[idx]); }
    mixed[b * n_embd + i] = sum * (1.0f / float(hc));
}

kernel void hc_combine(
    device float* res_hc [[buffer(0)]],
    device const float* block_out [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    constant uint& n_embd [[buffer(3)]],
    constant uint& hc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x * 4u, b = gid.y;
    if (i >= n_embd) return;
    float4 bo = *(device const float4*)(block_out + b * n_embd + i);
    uint base = b * hc * n_embd + i;
    for (uint c = 0; c < hc; ++c) {
        float w = 2.0f * sigmoid_f(inject[b * hc + c]);
        *(device float4*)(res_hc + base + c * n_embd) += w * bo;
    }
}

// Fused hc_combine + per-stream RMSNorm: keeps updated float4 values in registers (1 read of res_hc instead of 3).
// Grid: (B * hc, 1, 1), TG: (256, 1, 1)
kernel void hc_combine_rms(
    device float* res_hc [[buffer(0)]],
    device const float* block_out [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    device const float* norm_w [[buffer(3)]],
    device float* xn_out [[buffer(4)]],
    constant RMSParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint b = row / p.weight_stride;
    uint c = row % p.weight_stride;
    float w_inj = 2.0f * sigmoid_f(inject[b * p.weight_stride + c]);
    device float* rr = res_hc + ulong(row) * ulong(p.dim);
    device const float* bo = block_out + ulong(b) * ulong(p.dim);
    device const float* wr = norm_w + ulong(c) * ulong(p.dim);
    device float* yr = xn_out + ulong(row) * ulong(p.dim);

    threadgroup float sbuf[8];
    if (p.dim == 2048u) {
        uint i0 = tid * 4u;
        uint i1 = i0 + 1024u;
        float4 v0 = *(device const float4*)(rr + i0) + w_inj * (*(device const float4*)(bo + i0));
        float4 v1 = *(device const float4*)(rr + i1) + w_inj * (*(device const float4*)(bo + i1));
        *(device float4*)(rr + i0) = v0;
        *(device float4*)(rr + i1) = v1;
        float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) sbuf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float tot = simd_sum(lane < 8u ? sbuf[lane] : 0.0f);
            if (lane == 0u) sbuf[0] = rsqrt(tot / 2048.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sbuf[0];
        *(device float4*)(yr + i0) = v0 * inv * (*(device const float4*)(wr + i0));
        *(device float4*)(yr + i1) = v1 * inv * (*(device const float4*)(wr + i1));
        return;
    }

    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.dim; i += 1024u) {
        float4 v = *(device const float4*)(rr + i) + w_inj * (*(device const float4*)(bo + i));
        *(device float4*)(rr + i) = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sbuf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum(lane < 8u ? sbuf[lane] : 0.0f);
        if (lane == 0u) sbuf[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    for (uint i = tid * 4u; i < p.dim; i += 1024u) {
        *(device float4*)(yr + i) = (*(device const float4*)(rr + i)) * inv * (*(device const float4*)(wr + i));
    }
}

// ============================================================================
// PLE / Engram Layer (layer 1)
// ============================================================================
struct PLEParams { uint n_embd, hc, B, kern, dil; float eps; uint save_snaps; uint tree_parents; };

static inline int tree_parent_of(uint packed, int node) {
    return (node >= 0) ? (int((packed >> (uint(node) * 4u)) & 0xFu) - 1) : (node - 1);
}

kernel void ple_gate_value(
    device const float* key_n [[buffer(0)]],
    device const float* query_n [[buffer(1)]],
    device const float* value [[buffer(2)]],
    device float* gated [[buffer(3)]],
    constant PLEParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint c = tg_id.x, b = tg_id.y;
    uint off = (b * p.hc + c) * p.n_embd;
    float dotv = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) dotv += key_n[off + i] * query_n[off + i];
    dotv = simd_sum(dotv);
    threadgroup float sbuf[8];
    if (lane == 0u) sbuf[sg_id] = dotv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum(lane < 8u ? sbuf[lane] : 0.0f) * rsqrt(float(p.n_embd));
        if (lane == 0u) {
            float mag = sqrt(max(fabs(s), 1e-6f));
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            sbuf[0] = sigmoid_f(sgn * mag);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = sbuf[0];
    device const float* val_b = value + b * p.n_embd;
    for (uint i = tid; i < p.n_embd; i += 256u) gated[off + i] = val_b[i] * g;
}

kernel void ple_dilated_conv_add(
    device float* res_hc [[buffer(0)]],
    device const float* gated [[buffer(1)]],
    device const float* norm_gated [[buffer(2)]],
    device const uchar* conv_w_f16 [[buffer(3)]],
    device float* conv_state [[buffer(4)]],
    device float* conv_snaps [[buffer(5)]],
    constant PLEParams& p [[buffer(6)]],
    uint ch [[thread_position_in_grid]])
{
    uint hc_dim = p.hc * p.n_embd;
    if (ch >= hc_dim) return;
    float w0 = read_f16_aligned(conv_w_f16 + (ch * 4u + 0u) * 2u);
    float w1 = read_f16_aligned(conv_w_f16 + (ch * 4u + 1u) * 2u);
    float w2 = read_f16_aligned(conv_w_f16 + (ch * 4u + 2u) * 2u);
    float w3 = read_f16_aligned(conv_w_f16 + (ch * 4u + 3u) * 2u);

    float h[9];
    for (uint i = 0; i < 9u; ++i) h[i] = conv_state[i * hc_dim + ch];

    if (p.tree_parents != 0u) {
        float x_tok[8];
        for (uint t = 0u; t < p.B; ++t) x_tok[t] = norm_gated[t * hc_dim + ch];
        for (uint t = 0u; t < p.B; ++t) {
            float hist[10];
            int cur = int(t);
            for (uint k = 0u; k < 10u; ++k) {
                hist[k] = (cur >= 0) ? x_tok[cur] : h[9 + cur];
                cur = tree_parent_of(p.tree_parents, cur);
            }
            res_hc[t * hc_dim + ch] += gated[t * hc_dim + ch] +
                silu_f(w0 * hist[9] + w1 * hist[6] + w2 * hist[3] + w3 * hist[0]);
            if (p.save_snaps > 0u && t + 1u < p.B) {
                ulong base = ulong(t) * 9ul * ulong(hc_dim);
                for (uint i = 0u; i < 9u; ++i) conv_snaps[base + ulong(i) * ulong(hc_dim) + ch] = hist[8u - i];
            }
            if (t + 1u == p.B) {
                for (uint i = 0u; i < 9u; ++i) conv_state[i * hc_dim + ch] = hist[8u - i];
            }
        }
        return;
    }

    for (uint t = 0; t < p.B; ++t) {
        float x_cur = norm_gated[t * hc_dim + ch];
        res_hc[t * hc_dim + ch] += gated[t * hc_dim + ch] + silu_f(w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x_cur);
        for (uint i = 0; i < 8u; ++i) h[i] = h[i + 1u];
        h[8] = x_cur;
        if (p.save_snaps > 0u && t + 1u < p.B && t % p.save_snaps == 0u) {
            ulong slot = ulong(t / p.save_snaps);
            ulong base = slot * 9ul * ulong(hc_dim);
            for (uint i = 0; i < 9u; ++i) conv_snaps[base + ulong(i) * ulong(hc_dim) + ch] = h[i];
        }
    }
    for (uint i = 0; i < 9u; ++i) conv_state[i * hc_dim + ch] = h[i];
}

// ============================================================================
// Gated DeltaNet (30 linear-attention layers)
// ============================================================================
struct GDNParams { uint B, conv_dim, n_k_heads, n_v_heads, head_dim; float eps; uint save_snaps; int restore_slot; uint tree_parents; uint tape_write; uint replay_count; uint replay_path; };

// Fused GDN causal conv1d + SiLU + per-head L2 norm on Q/K (head < 2 * n_k_heads).
// Grid: (conv_dim / 128, ceil(B / 16), 1), TG: (128, 1, 1)
kernel void gdn_conv1d_silu_l2(
    device const float* qkvz [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device float* conv_out [[buffer(3)]],
    device float* conv_snaps [[buffer(4)]],
    constant GDNParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint head = group.x;
    uint ch = head * 128u + tid;
    if (ch >= p.conv_dim) return;
    uint qkvz_stride = p.conv_dim + p.n_v_heads * p.head_dim;
    bool do_l2 = (head < p.n_k_heads * 2u);
    float w0 = conv_w[ch * 4u + 0u], w1 = conv_w[ch * 4u + 1u], w2 = conv_w[ch * 4u + 2u], w3 = conv_w[ch * 4u + 3u];
    // Only tile zero touches live state. Other tiles read their halo from immutable inputs.
    uint first = group.y * 16u;
    device const float* history = first ? qkvz + (first - 3u) * qkvz_stride : conv_state;
    uint stride = first ? qkvz_stride : p.conv_dim;
    float h0 = history[ch], h1 = history[stride + ch], h2 = history[2u * stride + ch];
    threadgroup float sbuf[4];
    threadgroup float s_inv;

    if (p.tree_parents != 0u) {
        if (first) return;
        float x_tok[8];
        for (uint t = 0u; t < p.B; ++t) x_tok[t] = qkvz[t * qkvz_stride + ch];
        for (uint t = 0u; t < p.B; ++t) {
            int p1 = tree_parent_of(p.tree_parents, int(t));
            int p2 = tree_parent_of(p.tree_parents, p1);
            int p3 = tree_parent_of(p.tree_parents, p2);
            float v2 = (p1 >= 0) ? x_tok[p1] : h2;
            float v1 = (p2 >= 0) ? x_tok[p2] : (p2 == -1 ? h2 : h1);
            float v0 = (p3 >= 0) ? x_tok[p3] : (p3 == -1 ? h2 : (p3 == -2 ? h1 : h0));
            float x = x_tok[t];
            float v = silu_f(w0 * v0 + w1 * v1 + w2 * v2 + w3 * x);
            if (do_l2) {
                float ss = simd_sum(v * v);
                if (lane == 0u) sbuf[sg_id] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_id == 0u) {
                    float tot = simd_sum(lane < 4u ? sbuf[lane] : 0.0f);
                    if (lane == 0u) s_inv = rsqrt(tot + p.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                v *= s_inv;
            }
            conv_out[t * p.conv_dim + ch] = v;
            if (p.save_snaps > 0u && t + 1u < p.B) {
                ulong base = ulong(t) * 3ul * ulong(p.conv_dim);
                conv_snaps[base + 0ul * ulong(p.conv_dim) + ch] = v1;
                conv_snaps[base + 1ul * ulong(p.conv_dim) + ch] = v2;
                conv_snaps[base + 2ul * ulong(p.conv_dim) + ch] = x;
            }
            if (t + 1u == p.B) {
                conv_state[0u * p.conv_dim + ch] = v1;
                conv_state[1u * p.conv_dim + ch] = v2;
                conv_state[2u * p.conv_dim + ch] = x;
            }
        }
        return;
    }

    for (uint t = first; t < min(first + 16u, p.B); ++t) {
        float x = qkvz[t * qkvz_stride + ch];
        float v = silu_f(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
        if (do_l2) {
            float ss = simd_sum(v * v);
            if (lane == 0u) sbuf[sg_id] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                float tot = simd_sum(lane < 4u ? sbuf[lane] : 0.0f);
                if (lane == 0u) s_inv = rsqrt(tot + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            v *= s_inv;
        }
        conv_out[t * p.conv_dim + ch] = v;
        if (p.save_snaps > 0u && t + 1u < p.B && t % p.save_snaps == 0u) {
            ulong slot = ulong(t / p.save_snaps);
            ulong base = slot * 3ul * ulong(p.conv_dim);
            conv_snaps[base + 0ul * ulong(p.conv_dim) + ch] = h0;
            conv_snaps[base + 1ul * ulong(p.conv_dim) + ch] = h1;
            conv_snaps[base + 2ul * ulong(p.conv_dim) + ch] = h2;
        }
    }
    if (first) return;
    if (p.B > 16u) {
        h0 = qkvz[(p.B - 3u) * qkvz_stride + ch];
        h1 = qkvz[(p.B - 2u) * qkvz_stride + ch];
        h2 = qkvz[(p.B - 1u) * qkvz_stride + ch];
    }
    conv_state[0u * p.conv_dim + ch] = h0;
    conv_state[1u * p.conv_dim + ch] = h1;
    conv_state[2u * p.conv_dim + ch] = h2;
}

// ============================================================================
// QSA Full Attention — Barrier-Free 8-SIMD Split-KV Online Softmax
// ============================================================================
struct QSAParams {
    uint B, pos0, n_head, n_head_kv, head_dim, rope_dim, max_seq;
    float rope_theta, eps, kq_scale;
    uint idx_n_head, idx_head_dim, idx_budget, idx_kpool;
    uint tree_depths;
    uint tree_anc0;
    uint tree_anc1;
};

static inline uint qsa_rope_pos(constant QSAParams& p, uint b) {
    return p.pos0 + (p.tree_depths != 0u ? ((p.tree_depths >> (b * 4u)) & 0xFu) : b);
}

static inline uint qsa_tree_anc_mask(constant QSAParams& p, uint b) {
    return (b < 4u) ? ((p.tree_anc0 >> (b * 8u)) & 0xFFu) : ((p.tree_anc1 >> ((b - 4u) * 8u)) & 0xFFu);
}

kernel void qsa_prep_q_gate(
    device const float* q_full [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device float* q_out [[buffer(2)]],
    device float* gate_out [[buffer(3)]],
    constant QSAParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y;
    device const float* src_q = q_full + (b * p.n_head + h) * (2u * p.head_dim);
    float qv = src_q[tid];
    gate_out[(b * p.n_head + h) * p.head_dim + tid] = src_q[p.head_dim + tid];

    float ss = simd_sum(qv * qv);
    threadgroup float sbuf[8], qtg[256];
    if (lane == 0u) sbuf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum(lane < 8u ? sbuf[lane] : 0.0f);
        if (lane == 0u) sbuf[0] = rsqrt(tot / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qtg[tid] = qv * sbuf[0] * q_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float res = qtg[tid];
    uint half_r = p.rope_dim >> 1;
    if (tid < p.rope_dim) {
        uint i = (tid < half_r) ? tid : (tid - half_r);
        float angle = float(qsa_rope_pos(p, b)) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
        float c = cos(angle), s = sin(angle);
        res = (tid < half_r) ? (qtg[i] * c - qtg[i + half_r] * s) : (qtg[i] * s + qtg[i + half_r] * c);
    }
    q_out[(b * p.n_head + h) * p.head_dim + tid] = res;
}

static inline float qsa_norm_rope_k(
    device const float* src_k, device const float* k_norm, constant QSAParams& p,
    uint pos, uint tid, uint lane, uint sg_id, threadgroup float* sbuf, threadgroup float* ktg)
{
    float kv = src_k[tid];
    float ss = simd_sum(kv * kv);
    if (lane == 0u) sbuf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum(lane < 8u ? sbuf[lane] : 0.0f);
        if (lane == 0u) sbuf[0] = rsqrt(tot / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ktg[tid] = kv * sbuf[0] * k_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float res = ktg[tid];
    uint half_r = p.rope_dim >> 1;
    if (tid < p.rope_dim) {
        uint i = (tid < half_r) ? tid : (tid - half_r);
        float angle = float(pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
        float c = cos(angle), s = sin(angle);
        res = (tid < half_r) ? (ktg[i] * c - ktg[i + half_r] * s) : (ktg[i] * s + ktg[i + half_r] * c);
    }
    return res;
}

// 256 signed bytes followed by one half scale per SIMD group.
static inline void qsa_store_q8_row(device uchar* row, float value, uint tid, uint lane, uint sg_id)
{
    device char* q = (device char*)row;
    device half* scales = (device half*)(row + 256ul);
    float amax = simd_max(fabs(value));
    half scale_h = half(amax * (1.0f / 127.0f));
    float scale = float(scale_h);
    float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    q[tid] = char(clamp(rint(value * inv), -127.0f, 127.0f));
    if (lane == 0u) scales[sg_id] = scale_h;
}

kernel void qsa_prep_kv_store(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device half* k_cache [[buffer(3)]],
    device half* v_cache [[buffer(4)]],
    constant QSAParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y, pos = p.pos0 + b;
    device const float* src_k = k_in + (b * p.n_head_kv + h) * p.head_dim;
    device const float* src_v = v_in + (b * p.n_head_kv + h) * p.head_dim;

    threadgroup float sbuf[8], ktg[256];
    float res = qsa_norm_rope_k(src_k, k_norm, p, qsa_rope_pos(p, b), tid, lane, sg_id, sbuf, ktg);
    ulong dst_off = (ulong(pos) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.head_dim) + ulong(tid);
    k_cache[dst_off] = half(res);
    v_cache[dst_off] = half(src_v[tid]);
}

kernel void qsa_prep_kv_store_q8(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]],
    constant QSAParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y, pos = p.pos0 + b;
    device const float* src_k = k_in + (b * p.n_head_kv + h) * p.head_dim;
    device const float* src_v = v_in + (b * p.n_head_kv + h) * p.head_dim;

    threadgroup float sbuf[8], ktg[256];
    float res = qsa_norm_rope_k(src_k, k_norm, p, qsa_rope_pos(p, b), tid, lane, sg_id, sbuf, ktg);
    ulong base = (ulong(pos) * ulong(p.n_head_kv) + ulong(h)) * 272ul;
    qsa_store_q8_row(k_cache + base, res, tid, lane, sg_id);
    qsa_store_q8_row(v_cache + base, src_v[tid], tid, lane, sg_id);
}

// Orthogonal 32-element Walsh-Hadamard transform across one 32-lane SIMD group (H_32 * H_32 = I).
inline float wht32(float x, uint lane) {
    #pragma unroll
    for (uint s = 1u; s < 32u; s <<= 1) {
        float y = simd_shuffle_xor(x, s);
        x = (lane & s) ? (y - x) : (x + y);
    }
    return x * 0.176776695f;
}

static inline void qsa_store_q4_row(device uchar* row, float value, uint lane, uint sg_id)
{
    device half2* scales = (device half2*)(row + 128ul);
    value = wht32(value, lane);
    float mn = simd_min(value);
    float mx = simd_max(value);
    half scale_h = half((mx - mn) * (1.0f / 15.0f));
    half min_h = half(mn);
    float scale = float(scale_h);
    float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    uint even = uint(clamp(rint((value - float(min_h)) * inv), 0.0f, 15.0f));
    uint odd = simd_shuffle_down(even, 1u);
    if ((lane & 1u) == 0u) row[(sg_id << 4) + (lane >> 1)] = uchar(even | (odd << 4));
    if (lane == 0u) scales[sg_id] = half2(scale_h, min_h);
}

// Per-32-elem Walsh-Hadamard rotated Q4_1 KV store (TQ4-style): 160 B/head = 128 B nibbles + 32 B half2(scale, min)[8].
// Keeps RoPE dims 0..63 (blocks 0-1) isolated from non-RoPE dims 64..255 (blocks 2-7).
kernel void qsa_prep_kv_store_q4(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]],
    constant QSAParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y, pos = p.pos0 + b;
    device const float* src_k = k_in + (b * p.n_head_kv + h) * p.head_dim;
    device const float* src_v = v_in + (b * p.n_head_kv + h) * p.head_dim;

    threadgroup float sbuf[8], ktg[256];
    float res = qsa_norm_rope_k(src_k, k_norm, p, qsa_rope_pos(p, b), tid, lane, sg_id, sbuf, ktg);
    ulong base = (ulong(pos) * ulong(p.n_head_kv) + ulong(h)) * 160ul;
    qsa_store_q4_row(k_cache + base, res, lane, sg_id);
    qsa_store_q4_row(v_cache + base, src_v[tid], lane, sg_id);
}

// Phase 47: PolarQuant / TurboQuant 3-bit KV cache (112 B/head = 96 B packed 3-bit + 16 B 8x half RMS scale).
// Applies orthogonal wht32 per 32-element block, then optimal 8-level Gaussian N(0,1) Lloyd-Max centroids.
constant float Q3_LUT[8] = {
    -2.15194f, -1.34391f, -0.75601f, -0.24509f,
     0.24509f,  0.75601f,  1.34391f,  2.15194f
};

static inline void qsa_store_q3_row(device uchar* row, float value, uint lane, uint sg_id)
{
    device half* scales = (device half*)(row + 96ul);
    value = wht32(value, lane);
    float ss = simd_sum(value * value);
    half sig_h = half(sqrt(ss * (1.0f / 32.0f)));
    float sig = float(sig_h);
    float inv = (sig > 1e-7f) ? (1.0f / sig) : 0.0f;
    float z = value * inv;
    uint q = uint(z >= -1.74793f) + uint(z >= -1.04996f) + uint(z >= -0.50055f) +
             uint(z >= 0.0f) + uint(z >= 0.50055f) + uint(z >= 1.04996f) + uint(z >= 1.74793f);
    uint q1 = simd_shuffle_down(q, 1u);
    uint q2 = simd_shuffle_down(q, 2u);
    uint q3 = simd_shuffle_down(q, 3u);
    uint q4 = simd_shuffle_down(q, 4u);
    uint q5 = simd_shuffle_down(q, 5u);
    uint q6 = simd_shuffle_down(q, 6u);
    uint q7 = simd_shuffle_down(q, 7u);
    if ((lane & 7u) == 0u) {
        uint bits = q | (q1 << 3) | (q2 << 6) | (q3 << 9) |
                    (q4 << 12) | (q5 << 15) | (q6 << 18) | (q7 << 21);
        uint base = (sg_id * 4u + (lane >> 3)) * 3u;
        row[base + 0u] = uchar(bits & 0xFFu);
        row[base + 1u] = uchar((bits >> 8) & 0xFFu);
        row[base + 2u] = uchar((bits >> 16) & 0xFFu);
    }
    if (lane == 0u) scales[sg_id] = sig_h;
}

kernel void qsa_prep_kv_store_q3(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]],
    constant QSAParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y, pos = p.pos0 + b;
    device const float* src_k = k_in + (b * p.n_head_kv + h) * p.head_dim;
    device const float* src_v = v_in + (b * p.n_head_kv + h) * p.head_dim;

    threadgroup float sbuf[8], ktg[256];
    float res = qsa_norm_rope_k(src_k, k_norm, p, qsa_rope_pos(p, b), tid, lane, sg_id, sbuf, ktg);
    ulong base = (ulong(pos) * ulong(p.n_head_kv) + ulong(h)) * 112ul;
    qsa_store_q3_row(k_cache + base, res, lane, sg_id);
    qsa_store_q3_row(v_cache + base, src_v[tid], lane, sg_id);
}

// Phase 56: Calibration-free WHT32 2-bit Gaussian Lloyd-Max KV (80 B/head = 64 B packed 2-bit + 16 B 8x half RMS scale).
constant float Q2_LUT[4] = { -1.51042f, -0.45278f, 0.45278f, 1.51042f };

static inline void qsa_store_q2_row(device uchar* row, float value, uint lane, uint sg_id)
{
    device half* scales = (device half*)(row + 64ul);
    value = wht32(value, lane);
    float ss = simd_sum(value * value);
    half sig_h = half(sqrt(ss * (1.0f / 32.0f)));
    float sig = float(sig_h);
    float inv = (sig > 1e-7f) ? (1.0f / sig) : 0.0f;
    float z = value * inv;
    uint q = uint(z >= -0.98160f) + uint(z >= 0.0f) + uint(z >= 0.98160f);
    uint q1 = simd_shuffle_down(q, 1u);
    uint q2 = simd_shuffle_down(q, 2u);
    uint q3 = simd_shuffle_down(q, 3u);
    uint q4 = simd_shuffle_down(q, 4u);
    uint q5 = simd_shuffle_down(q, 5u);
    uint q6 = simd_shuffle_down(q, 6u);
    uint q7 = simd_shuffle_down(q, 7u);
    if ((lane & 7u) == 0u) {
        ushort bits = ushort(q | (q1 << 2) | (q2 << 4) | (q3 << 6) |
                             (q4 << 8) | (q5 << 10) | (q6 << 12) | (q7 << 14));
        *(device ushort*)(row + ulong(sg_id * 4u + (lane >> 3)) * 2ul) = bits;
    }
    if (lane == 0u) scales[sg_id] = sig_h;
}

kernel void qsa_prep_kv_store_q2(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]],
    constant QSAParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y, pos = p.pos0 + b;
    device const float* src_k = k_in + (b * p.n_head_kv + h) * p.head_dim;
    device const float* src_v = v_in + (b * p.n_head_kv + h) * p.head_dim;
    threadgroup float sbuf[8], ktg[256];
    float res = qsa_norm_rope_k(src_k, k_norm, p, qsa_rope_pos(p, b), tid, lane, sg_id, sbuf, ktg);
    ulong base = (ulong(pos) * ulong(p.n_head_kv) + ulong(h)) * 80ul;
    qsa_store_q2_row(k_cache + base, res, lane, sg_id);
    qsa_store_q2_row(v_cache + base, src_v[tid], lane, sg_id);
}

kernel void qsa_prep_kv_store_k3v2(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]],
    constant QSAParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y, pos = p.pos0 + b;
    device const float* src_k = k_in + (b * p.n_head_kv + h) * p.head_dim;
    device const float* src_v = v_in + (b * p.n_head_kv + h) * p.head_dim;
    threadgroup float sbuf[8], ktg[256];
    float res = qsa_norm_rope_k(src_k, k_norm, p, qsa_rope_pos(p, b), tid, lane, sg_id, sbuf, ktg);
    ulong slot = ulong(pos) * ulong(p.n_head_kv) + ulong(h);
    qsa_store_q3_row(k_cache + slot * 112ul, res, lane, sg_id);
    qsa_store_q2_row(v_cache + slot * 80ul, src_v[tid], lane, sg_id);
}

constant float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline uint encode_e2m1(float value, float scale) {
    float a = abs(value);
    // Scale the midpoints so exact ties need no reciprocal.
    uint magnitude = uint(a >= 0.25f * scale) + uint(a >= 0.75f * scale) +
                     uint(a >= 1.25f * scale) + uint(a >= 1.75f * scale) +
                     uint(a >= 2.5f * scale) + uint(a >= 3.5f * scale) + uint(a >= 5.0f * scale);
    return select(0u, magnitude | (value < 0.0f ? 8u : 0u), scale > 0.0f);
}

inline void qsa_store_nvfp4(device uchar* row, float value, uint tid, uint lane) {
    float a = abs(value);
    #pragma unroll
    for (uint offset = 1u; offset < 16u; offset <<= 1) {
        a = max(a, simd_shuffle_xor(a, offset));
    }
    half scale = half(a / 6.0f);
    uint q = encode_e2m1(value, float(scale));
    uint odd = simd_shuffle_xor(q, 1u);
    if ((lane & 1u) == 0u) row[tid >> 1] = uchar(q | (odd << 4));
    if ((lane & 15u) == 0u) ((device half*)(row + 128u))[tid >> 4] = scale;
}

kernel void qsa_prep_kv_store_nvfp4(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]],
    constant QSAParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y, pos = p.pos0 + b;
    ulong input = (ulong(b) * p.n_head_kv + h) * p.head_dim + tid;
    float k = k_in[input];
    float ss = simd_sum(k * k);
    threadgroup float sbuf[8], ktg[256];
    ktg[tid] = k;
    if (lane == 0u) sbuf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float total = simd_sum(lane < 8u ? sbuf[lane] : 0.0f);
        if (lane == 0u) sbuf[0] = rsqrt(total / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = sbuf[0];
    k = k * rms * k_norm[tid];

    uint half_r = p.rope_dim >> 1;
    if (tid < p.rope_dim) {
        uint i = tid < half_r ? tid : tid - half_r;
        float angle = float(qsa_rope_pos(p, b)) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
        float c = cos(angle), s = sin(angle);
        uint peer = tid < half_r ? tid + half_r : i;
        float other = ktg[peer] * rms * k_norm[peer];
        k = tid < half_r ? k * c - other * s : other * s + k * c;
    }

    ulong base = (ulong(pos) * p.n_head_kv + h) * 160ul;
    qsa_store_nvfp4(k_cache + base, k, tid, lane);
    qsa_store_nvfp4(v_cache + base, v_in[input], tid, lane);
}

kernel void qsa_prep_kv_store_k8v4(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]],
    constant QSAParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y, pos = p.pos0 + b;
    ulong src_base = (ulong(b) * p.n_head_kv + h) * p.head_dim;
    device const float* src_k = k_in + src_base;
    device const float* src_v = v_in + src_base;

    threadgroup float sbuf[8], ktg[256];
    float res = qsa_norm_rope_k(src_k, k_norm, p, qsa_rope_pos(p, b), tid, lane, sg_id, sbuf, ktg);
    ulong slot = ulong(pos) * p.n_head_kv + h;
    qsa_store_q8_row(k_cache + slot * 272ul, res, tid, lane, sg_id);
    qsa_store_q4_row(v_cache + slot * 160ul, src_v[tid], lane, sg_id);
}

kernel void qsa_idx_store_raw(
    device const float* k_raw_in [[buffer(0)]],
    device half* idx_raw_k [[buffer(1)]],
    constant QSAParams& p [[buffer(2)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    // 1024-row ring buffer (>= max_batch + 3 tail rows) avoids O(max_seq) raw-key RAM.
    idx_raw_k[ulong((p.pos0 + b) & 1023u) * 128ul + tid] = half(k_raw_in[b * 128u + tid]);
}

kernel void qsa_idx_pool_blocks(
    device const half* idx_raw_k [[buffer(0)]],
    device const float* k_norm [[buffer(1)]],
    device char* idx_pool_k [[buffer(2)]],
    constant QSAParams& p [[buffer(3)]],
    constant uint& blk0 [[buffer(4)]],
    uint bi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint blk = blk0 + bi, p_start = blk << 2;
    float mean_v = 0.25f * (float(idx_raw_k[ulong((p_start + 0u) & 1023u) * 128ul + tid])
                          + float(idx_raw_k[ulong((p_start + 1u) & 1023u) * 128ul + tid])
                          + float(idx_raw_k[ulong((p_start + 2u) & 1023u) * 128ul + tid])
                          + float(idx_raw_k[ulong((p_start + 3u) & 1023u) * 128ul + tid]));
    float ss = simd_sum(mean_v * mean_v);
    threadgroup float sbuf[4], ktg[128];
    if (lane == 0u) sbuf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum(lane < 4u ? sbuf[lane] : 0.0f);
        if (lane == 0u) sbuf[0] = rsqrt(tot / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ktg[tid] = mean_v * sbuf[0] * k_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float res = ktg[tid];
    uint half_r = p.rope_dim >> 1;
    if (tid < p.rope_dim) {
        uint i = (tid < half_r) ? tid : (tid - half_r);
        float angle = float(p_start) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
        float c = cos(angle), s = sin(angle);
        res = (tid < half_r) ? (ktg[i] * c - ktg[i + half_r] * s) : (ktg[i] * s + ktg[i + half_r] * c);
    }
    // Per-SIMD-group (32-elem) INT8 quantization: 136 B/pool (128 B int8 + 4 half scales).
    // Keeps RoPE dims 0..63 and non-RoPE dims 64..127 in separate scale groups (1.88x smaller RAM/BW).
    float amax = simd_max(fabs(res));
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
    device char* dst = idx_pool_k + ulong(blk) * 136ul;
    dst[tid] = char(clamp(rint(res * inv), -127.0f, 127.0f));
    if (lane == 0u) {
        ((device half*)(dst + 128u))[sg_id] = half(sc);
    }
}

struct DeltaRopeParams {
    uint n_items;
    uint n_head_kv;
    uint head_dim;
    uint rope_dim;
    int  delta_pos;
    float rope_theta;
};

// Apply Delta-RoPE R(theta * delta_pos) to cached F16 QSA keys [n_items, n_head_kv, head_dim].
// Grid: (n_head_kv, n_items, 1), TG: (256, 1, 1)
kernel void qsa_delta_rope_k_f16(
    device const half* src_k [[buffer(0)]],
    device half* dst_k [[buffer(1)]],
    constant DeltaRopeParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y;
    ulong base = (ulong(b) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.head_dim);
    threadgroup float ktg[64];
    float v = float(src_k[base + tid]);
    if (tid < p.rope_dim) ktg[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.rope_dim) {
        uint half_r = p.rope_dim >> 1;
        uint i = (tid < half_r) ? tid : (tid - half_r);
        float angle = float(p.delta_pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
        float c = cos(angle), s = sin(angle);
        v = (tid < half_r) ? (ktg[i] * c - ktg[i + half_r] * s) : (ktg[i] * s + ktg[i + half_r] * c);
    }
    dst_k[base + tid] = half(v);
}

// Apply Delta-RoPE R(theta * delta_pos) to cached Q8 QSA keys (used by q8 and k8v4, 272 B/head).
// Only RoPE dims 0..63 (sg_id 0..1) are rotated and re-quantized; dims 64..255 copy bit-exact.
// Grid: (n_head_kv, n_items, 1), TG: (256, 1, 1)
kernel void qsa_delta_rope_k_q8(
    device const uchar* src_k [[buffer(0)]],
    device uchar* dst_k [[buffer(1)]],
    constant DeltaRopeParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y;
    ulong base = (ulong(b) * ulong(p.n_head_kv) + ulong(h)) * 272ul;
    device const char* sq = (device const char*)(src_k + base);
    device const half* ss = (device const half*)(src_k + base + 256ul);
    device char* dq = (device char*)(dst_k + base);
    device half* ds = (device half*)(dst_k + base + 256ul);

    threadgroup float ktg[64];
    if (tid < p.rope_dim) {
        ktg[tid] = float(sq[tid]) * float(ss[sg_id]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.rope_dim) {
        uint half_r = p.rope_dim >> 1;
        uint i = (tid < half_r) ? tid : (tid - half_r);
        float angle = float(p.delta_pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
        float c = cos(angle), s = sin(angle);
        float v = (tid < half_r) ? (ktg[i] * c - ktg[i + half_r] * s) : (ktg[i] * s + ktg[i + half_r] * c);
        float amax = simd_max(fabs(v));
        half sc_h = half(amax * (1.0f / 127.0f));
        float sc = float(sc_h);
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        dq[tid] = char(clamp(rint(v * inv), -127.0f, 127.0f));
        if (lane == 0u) ds[sg_id] = sc_h;
    } else {
        dq[tid] = sq[tid];
        if (lane == 0u) ds[sg_id] = ss[sg_id];
    }
}

// Apply Delta-RoPE R(theta * delta_pos) to cached INT8 QSA indexer pool blocks (136 B/blk).
// Only RoPE dims 0..63 (sg_id 0..1) are rotated and re-quantized; dims 64..127 copy bit-exact.
// Grid: (n_items, 1, 1), TG: (128, 1, 1)
kernel void qsa_delta_rope_idx_pool(
    device const char* src_pool [[buffer(0)]],
    device char* dst_pool [[buffer(1)]],
    constant DeltaRopeParams& p [[buffer(2)]],
    uint bi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    ulong base = ulong(bi) * 136ul;
    device const char* sq = src_pool + base;
    device const half* ss = (device const half*)(src_pool + base + 128ul);
    device char* dq = dst_pool + base;
    device half* ds = (device half*)(dst_pool + base + 128ul);

    threadgroup float ktg[64];
    if (tid < p.rope_dim) {
        ktg[tid] = float(sq[tid]) * float(ss[sg_id]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.rope_dim) {
        uint half_r = p.rope_dim >> 1;
        uint i = (tid < half_r) ? tid : (tid - half_r);
        float angle = float(p.delta_pos) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
        float c = cos(angle), s = sin(angle);
        float v = (tid < half_r) ? (ktg[i] * c - ktg[i + half_r] * s) : (ktg[i] * s + ktg[i + half_r] * c);
        float amax = simd_max(fabs(v));
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
        dq[tid] = char(clamp(rint(v * inv), -127.0f, 127.0f));
        if (lane == 0u) ds[sg_id] = half(sc);
    } else {
        dq[tid] = sq[tid];
        if (lane == 0u) ds[sg_id] = ss[sg_id];
    }
}

kernel void qsa_idx_prep_q(
    device const float* q_in [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device float* q_out [[buffer(2)]],
    constant QSAParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y;
    float qv = q_in[(b * 4u + h) * 128u + tid];
    float ss = simd_sum(qv * qv);
    threadgroup float sbuf[4], qtg[128];
    if (lane == 0u) sbuf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum(lane < 4u ? sbuf[lane] : 0.0f);
        if (lane == 0u) sbuf[0] = rsqrt(tot / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qtg[tid] = qv * sbuf[0] * q_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float res = qtg[tid];
    uint half_r = p.rope_dim >> 1;
    if (tid < p.rope_dim) {
        uint i = (tid < half_r) ? tid : (tid - half_r);
        float angle = float(qsa_rope_pos(p, b)) * pow(p.rope_theta, -2.0f * float(i) / float(p.rope_dim));
        float c = cos(angle), s = sin(angle);
        res = (tid < half_r) ? (qtg[i] * c - qtg[i + half_r] * s) : (qtg[i] * s + qtg[i + half_r] * c);
    }
    q_out[(b * 4u + h) * 128u + tid] = res;
}

kernel void qsa_idx_score_blocks(
    device const float* q_idx [[buffer(0)]],
    device const char* idx_pool_k [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint& n_pool [[buffer(3)]],
    constant uint& pos0 [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint blk = tg_id.x * 4u + sg_id, b = tg_id.y;
    if (blk >= n_pool) return;
    if (blk >= ((pos0 + b + 1u) >> 2)) { if (lane == 0u) scores[b * n_pool + blk] = -INFINITY; return; }
    device const char* kp = idx_pool_k + ulong(blk) * 136ul;
    device const half* sp = (device const half*)(kp + 128u);
    float k0 = float(kp[lane])       * float(sp[0]);
    float k1 = float(kp[lane + 32u]) * float(sp[1]);
    float k2 = float(kp[lane + 64u]) * float(sp[2]);
    float k3 = float(kp[lane + 96u]) * float(sp[3]);
    float total = 0.0f;
    for (uint h = 0; h < 4u; ++h) {
        device const float* qh = q_idx + (b * 4u + h) * 128u;
        total += max(0.0f, simd_sum(qh[lane] * k0 + qh[lane + 32u] * k1 + qh[lane + 64u] * k2 + qh[lane + 96u] * k3));
    }
    if (lane == 0u) scores[b * n_pool + blk] = total * rsqrt(128.0f);
}

// MMA 8x8 QSA block scorer for B >= 8: tiles BM=16 tokens x BN=32 blocks over D=128.
// Loads INT8 K[32x136 B] ONCE into TG memory via aligned char4 + per-32-elem scale (64x K reuse, 1.88x less BW).
// Grid: ((n_pool + 31) / 32, (B + 15) / 16, 1), TG: (128, 1, 1)
kernel void qsa_idx_score_blocks_mma(
    device const float* q_idx [[buffer(0)]],
    device const char* idx_pool_k [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint& n_pool [[buffer(3)]],
    constant uint& pos0 [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint blk0 = tg_id.x * 32u;
    uint m0 = tg_id.y * 16u;
    if (blk0 >= n_pool || m0 >= B) return;

    uint max_valid_blk = (pos0 + min(m0 + 16u, B)) >> 2;
    if (blk0 >= max_valid_blk) {
        uint bm = tid >> 5, bk = tid & 31u;
        for (uint r = bm; r < 16u; r += 4u) {
            uint b = m0 + r, blk = blk0 + bk;
            if (b < B && blk < n_pool) scores[ulong(b) * n_pool + blk] = -INFINITY;
        }
        return;
    }

    threadgroup half sk[32][136];  // 32 blocks x 128 dims (loaded ONCE)
    threadgroup half sq[16][136];  // 16 tokens x 128 dims (reloaded per head)
    threadgroup float st[4][64];

    // Load 32 x 128 INT8 K once: 128 threads -> 4 threads/row (1 thread per 32-elem scale group!)
    uint k_row = tid >> 2;
    uint k_sg  = tid & 3u;
    uint k_col = k_sg << 5;
    uint gblk_load = blk0 + k_row;
    if (gblk_load < n_pool) {
        device const char* kp = idx_pool_k + ulong(gblk_load) * 136ul;
        half sc = ((device const half*)(kp + 128u))[k_sg];
        device const char4* q4 = (device const char4*)(kp + k_col);
        threadgroup half4* dst = (threadgroup half4*)(&sk[k_row][k_col]);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) dst[j] = half4(q4[j]) * sc;
    } else {
        threadgroup half4* dst = (threadgroup half4*)(&sk[k_row][k_col]);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) dst[j] = half4(0.0h);
    }

    float tot0[2] = {0.0f, 0.0f};
    float tot1[2] = {0.0f, 0.0f};
    bool has_m1 = (m0 + 8u < B);

    // 128 threads load 16 x 128 Q -> 8 threads/row, 16 floats (4 float4) per thread
    uint q_row = tid >> 3;
    uint q_col = (tid & 7u) << 4;
    uint gb_load = m0 + q_row;

    for (uint h = 0u; h < 4u; ++h) {
        if (gb_load < B) {
            device const float4* qp = (device const float4*)(q_idx + (ulong(gb_load) * 4ul + h) * 128ul + q_col);
            threadgroup half4* qd = (threadgroup half4*)(&sq[q_row][q_col]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) qd[j] = half4(qp[j]);
        } else {
            threadgroup half4* qd = (threadgroup half4*)(&sq[q_row][q_col]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) qd[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 ma0, mb;
            simdgroup_load(ma0, &sq[0][kk], 136, ulong2(0, 0), false);
            simdgroup_load(mb, &sk[sg_id * 8u][kk], 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
            if (has_m1) {
                simdgroup_half8x8 ma1;
                simdgroup_load(ma1, &sq[8][kk], 136, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
            }
        }
        simdgroup_store(acc0, &st[sg_id][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tot0[0] += max(0.0f, st[sg_id][lane]);
        tot0[1] += max(0.0f, st[sg_id][lane + 32u]);
        if (has_m1) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(acc1, &st[sg_id][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            tot1[0] += max(0.0f, st[sg_id][lane]);
            tot1[1] += max(0.0f, st[sg_id][lane + 32u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_s = rsqrt(128.0f);
    uint c = lane & 7u;
    uint r0 = lane >> 3;
    uint r1 = r0 + 4u;
    uint gblk = blk0 + sg_id * 8u + c;
    if (gblk < n_pool) {
        uint b0 = m0 + r0, b1 = m0 + r1;
        if (b0 < B) scores[ulong(b0) * n_pool + gblk] = (gblk < ((pos0 + b0 + 1u) >> 2)) ? (tot0[0] * inv_s) : -INFINITY;
        if (b1 < B) scores[ulong(b1) * n_pool + gblk] = (gblk < ((pos0 + b1 + 1u) >> 2)) ? (tot0[1] * inv_s) : -INFINITY;
        if (has_m1) {
            uint b2 = m0 + 8u + r0, b3 = m0 + 8u + r1;
            if (b2 < B) scores[ulong(b2) * n_pool + gblk] = (gblk < ((pos0 + b2 + 1u) >> 2)) ? (tot1[0] * inv_s) : -INFINITY;
            if (b3 < B) scores[ulong(b3) * n_pool + gblk] = (gblk < ((pos0 + b3 + 1u) >> 2)) ? (tot1[1] * inv_s) : -INFINITY;
        }
    }
}

inline uint qsa_idx_score_key(float score) {
    uint bits = as_type<uint>(score);
    if ((bits & 0x7fffffffu) == 0u) return 0u;
    return bits < 0x7f800000u ? bits : 0xffffffffu;
}

kernel void qsa_idx_select_top_blocks(
    device const float* scores [[buffer(0)]],
    device uint* top_blocks [[buffer(1)]],
    constant uint& n_pool [[buffer(2)]],
    constant uint& top_k_blocks [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    if (top_k_blocks == 0u) return;
    device const float* sc = scores + ulong(b) * n_pool;
    device uint* ids = top_blocks + ulong(b) * top_k_blocks;
    threadgroup atomic_uint hist[256], out_idx, tie_idx;
    threadgroup uint prefix, need, n_valid, s_cnt[8], win_sg, win_rem;

    if (tid == 0u) {
        prefix = 0u;
        need = top_k_blocks;
        atomic_store_explicit(&out_idx, 0u, memory_order_relaxed);
    }

    // Parallel 4-pass 8-bit radix selection (1 KB TG mem, 8-SIMD prefix scan).
    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = (3u - pass) * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint valid = 0u;
        for (uint i = tid; i < n_pool; i += 256u) {
            uint key = qsa_idx_score_key(sc[i]);
            if (key != 0xffffffffu) {
                uint hi = key >> shift;
                if ((hi >> 8u) == prefix) {
                    atomic_fetch_add_explicit(&hist[hi & 255u], 1u, memory_order_relaxed);
                }
                if (pass == 0u) ++valid;
            }
        }
        if (pass == 0u) {
            uint sg_v = simd_sum(valid);
            if (lane == 0u) s_cnt[sg_id] = sg_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pass == 0u && tid == 0u) {
            uint total = 0u;
            for (uint sg = 0u; sg < 8u; ++sg) total += s_cnt[sg];
            n_valid = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (n_valid <= top_k_blocks) break;

        uint c = atomic_load_explicit(&hist[255u - tid], memory_order_relaxed);
        uint sg_sum = simd_sum(c);
        if (lane == 0u) s_cnt[sg_id] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint rem = need;
            uint w = 7u;
            for (uint sg = 0u; sg < 8u; ++sg) {
                if (s_cnt[sg] >= rem) { w = sg; break; }
                rem -= s_cnt[sg];
            }
            win_sg = w;
            win_rem = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == win_sg) {
            uint excl = simd_prefix_exclusive_sum(c);
            uint incl = excl + c;
            if (excl < win_rem && incl >= win_rem) {
                prefix = (prefix << 8u) | (255u - tid);
                need = win_rem - excl;
                if (pass == 3u)
                    atomic_store_explicit(&tie_idx, top_k_blocks - need, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (need == 0u) break;
    }

    // Reserve disjoint output ranges for strict winners and cutoff ties.
    bool take_all = n_valid <= top_k_blocks;
    uint cutoff = prefix;
    for (uint i = tid; i < n_pool; i += 256u) {
        uint key = qsa_idx_score_key(sc[i]);
        if (key == 0xffffffffu) continue;
        if (take_all || key > cutoff) {
            ids[atomic_fetch_add_explicit(&out_idx, 1u, memory_order_relaxed)] = i;
        } else if (key == cutoff) {
            uint dst = atomic_fetch_add_explicit(&tie_idx, 1u, memory_order_relaxed);
            if (dst < top_k_blocks) ids[dst] = i;
        }
    }
}

struct QSAG2Values {
    float4 lo, hi;
};

struct QSAG2State {
    float m, l;
    QSAG2Values acc;
};

inline QSAG2Values qsa_g2_load_strided(device const half* row, uint lane)
{
    row += lane;
    return {float4(row[0], row[32], row[64], row[96]),
            float4(row[128], row[160], row[192], row[224])};
}

inline float qsa_g2_score_f16(QSAG2Values q, QSAG2Values k)
{
    return simd_sum(q.lo.x*k.lo.x + q.lo.y*k.lo.y + q.lo.z*k.lo.z + q.lo.w*k.lo.w
                  + q.hi.x*k.hi.x + q.hi.y*k.hi.y + q.hi.z*k.hi.z + q.hi.w*k.hi.w);
}

inline void qsa_g2_update(float score, QSAG2Values v, thread QSAG2State& state)
{
    float m = max(state.m, score);
    float alpha = exp(state.m - m);
    float weight = exp(score - m);
    state.acc.lo = state.acc.lo * alpha + weight * v.lo;
    state.acc.hi = state.acc.hi * alpha + weight * v.hi;
    state.l = state.l * alpha + weight;
    state.m = m;
}

inline QSAG2Values qsa_g2_rotate_query(QSAG2Values q, uint lane)
{
    float4 a0 = float4(q.lo.x + q.lo.y, q.lo.x - q.lo.y, q.lo.z + q.lo.w, q.lo.z - q.lo.w);
    float4 a1 = float4(q.hi.x + q.hi.y, q.hi.x - q.hi.y, q.hi.z + q.hi.w, q.hi.z - q.hi.w);
    float4 b0 = float4(a0.x + a0.z, a0.y + a0.w, a0.x - a0.z, a0.y - a0.w);
    float4 b1 = float4(a1.x + a1.z, a1.y + a1.w, a1.x - a1.z, a1.y - a1.w);
    float4 lo = b0 + b1, hi = b0 - b1;
    float4 p0 = simd_shuffle_xor(lo, 1u), p1 = simd_shuffle_xor(hi, 1u);
    lo = (lane & 1u) ? (p0 - lo) : (lo + p0);
    hi = (lane & 1u) ? (p1 - hi) : (hi + p1);
    p0 = simd_shuffle_xor(lo, 2u); p1 = simd_shuffle_xor(hi, 2u);
    lo = (lane & 2u) ? (p0 - lo) : (lo + p0);
    hi = (lane & 2u) ? (p1 - hi) : (hi + p1);
    return {lo * 0.176776695f, hi * 0.176776695f};
}

template <uint KBytes>
inline QSAG2Values qsa_g2_load_query(device const float* q, float scale, uint lane)
{
    if (KBytes == 512u) {
        q += lane;
        return {float4(q[0], q[32], q[64], q[96]) * scale,
                float4(q[128], q[160], q[192], q[224]) * scale};
    }
    device const float4* qp4 = (device const float4*)(q + (lane << 3));
    QSAG2Values values = {qp4[0] * scale, qp4[1] * scale};
    if (KBytes == 160u || KBytes == 112u || KBytes == 80u) return qsa_g2_rotate_query(values, lane);
    return values;
}

static inline __attribute__((always_inline)) void qsa_attend_one(
    device const half* k_cache, device const half* v_cache, ulong slot, uint lane,
    QSAG2Values q, thread QSAG2State& state)
{
    device const half* kp = k_cache + slot * 256ul + ulong(lane);
    device const half* vp = v_cache + slot * 256ul + ulong(lane);
    float sc = simd_sum(q.lo.x*float(kp[0]) + q.lo.y*float(kp[32]) + q.lo.z*float(kp[64]) + q.lo.w*float(kp[96])
                      + q.hi.x*float(kp[128]) + q.hi.y*float(kp[160]) + q.hi.z*float(kp[192]) + q.hi.w*float(kp[224]));
    float m_new = max(state.m, sc);
    float alpha = exp(state.m - m_new), w = exp(sc - m_new);
    state.acc.lo.x = state.acc.lo.x * alpha + w * float(vp[0]);
    state.acc.lo.y = state.acc.lo.y * alpha + w * float(vp[32]);
    state.acc.lo.z = state.acc.lo.z * alpha + w * float(vp[64]);
    state.acc.lo.w = state.acc.lo.w * alpha + w * float(vp[96]);
    state.acc.hi.x = state.acc.hi.x * alpha + w * float(vp[128]);
    state.acc.hi.y = state.acc.hi.y * alpha + w * float(vp[160]);
    state.acc.hi.z = state.acc.hi.z * alpha + w * float(vp[192]);
    state.acc.hi.w = state.acc.hi.w * alpha + w * float(vp[224]);
    state.l = state.l * alpha + w;
    state.m = m_new;
}

template <uint KBytes, uint VBytes>
static inline void qsa_attend_one(
    device const uchar* k_cache, device const uchar* v_cache, ulong slot, uint lane,
    QSAG2Values q, float q_sum, thread QSAG2State& state)
{
    uint blk = lane >> 2;
    device const uchar* k_row = k_cache + slot * KBytes;
    device const uchar* v_row = v_cache + slot * VBytes;
    float sc;
    if (KBytes == 272u) {
        device const char4* kp = (device const char4*)(k_row + (lane << 3));
        float sk = float(((device const half*)(k_row + 256ul))[blk]);
        sc = simd_sum((dot(q.lo, float4(kp[0])) + dot(q.hi, float4(kp[1]))) * sk);
    } else if (KBytes == 112u) {
        device const uchar* kp = k_row + lane * 3u;
        uint bits = uint(kp[0]) | (uint(kp[1]) << 8) | (uint(kp[2]) << 16);
        float sk = float(((device const half*)(k_row + 96ul))[blk]);
        float4 k0 = float4(Q3_LUT[bits & 7u], Q3_LUT[(bits >> 3) & 7u], Q3_LUT[(bits >> 6) & 7u], Q3_LUT[(bits >> 9) & 7u]);
        float4 k1 = float4(Q3_LUT[(bits >> 12) & 7u], Q3_LUT[(bits >> 15) & 7u], Q3_LUT[(bits >> 18) & 7u], Q3_LUT[(bits >> 21) & 7u]);
        sc = simd_sum((dot(q.lo, k0) + dot(q.hi, k1)) * sk);
    } else if (KBytes == 80u) {
        uint bits = uint(*(device const ushort*)(k_row + lane * 2u));
        float sk = float(((device const half*)(k_row + 64ul))[blk]);
        float4 k0 = float4(Q2_LUT[bits & 3u], Q2_LUT[(bits >> 2) & 3u], Q2_LUT[(bits >> 4) & 3u], Q2_LUT[(bits >> 6) & 3u]);
        float4 k1 = float4(Q2_LUT[(bits >> 8) & 3u], Q2_LUT[(bits >> 10) & 3u], Q2_LUT[(bits >> 12) & 3u], Q2_LUT[(bits >> 14) & 3u]);
        sc = simd_sum((dot(q.lo, k0) + dot(q.hi, k1)) * sk);
    } else {
        uchar4 kp = *(device const uchar4*)(k_row + (lane << 2));
        float2 ksm = float2(((device const half2*)(k_row + 128ul))[blk]);
        float4 k0 = float4(kp.x & 15u, kp.x >> 4, kp.y & 15u, kp.y >> 4);
        float4 k1 = float4(kp.z & 15u, kp.z >> 4, kp.w & 15u, kp.w >> 4);
        sc = simd_sum((dot(q.lo, k0) + dot(q.hi, k1)) * ksm.x + q_sum * ksm.y);
    }

    float m_new = max(state.m, sc);
    float alpha = exp(state.m - m_new), w = exp(sc - m_new);
    if (VBytes == 272u) {
        device const char4* vp = (device const char4*)(v_row + (lane << 3));
        float wv = w * float(((device const half*)(v_row + 256ul))[blk]);
        state.acc.lo = state.acc.lo * alpha + float4(vp[0]) * wv;
        state.acc.hi = state.acc.hi * alpha + float4(vp[1]) * wv;
    } else if (VBytes == 112u) {
        device const uchar* vp = v_row + lane * 3u;
        uint bits = uint(vp[0]) | (uint(vp[1]) << 8) | (uint(vp[2]) << 16);
        float wv = w * float(((device const half*)(v_row + 96ul))[blk]);
        float4 v0 = float4(Q3_LUT[bits & 7u], Q3_LUT[(bits >> 3) & 7u], Q3_LUT[(bits >> 6) & 7u], Q3_LUT[(bits >> 9) & 7u]);
        float4 v1 = float4(Q3_LUT[(bits >> 12) & 7u], Q3_LUT[(bits >> 15) & 7u], Q3_LUT[(bits >> 18) & 7u], Q3_LUT[(bits >> 21) & 7u]);
        state.acc.lo = state.acc.lo * alpha + v0 * wv;
        state.acc.hi = state.acc.hi * alpha + v1 * wv;
    } else if (VBytes == 80u) {
        uint bits = uint(*(device const ushort*)(v_row + lane * 2u));
        float wv = w * float(((device const half*)(v_row + 64ul))[blk]);
        float4 v0 = float4(Q2_LUT[bits & 3u], Q2_LUT[(bits >> 2) & 3u], Q2_LUT[(bits >> 4) & 3u], Q2_LUT[(bits >> 6) & 3u]);
        float4 v1 = float4(Q2_LUT[(bits >> 8) & 3u], Q2_LUT[(bits >> 10) & 3u], Q2_LUT[(bits >> 12) & 3u], Q2_LUT[(bits >> 14) & 3u]);
        state.acc.lo = state.acc.lo * alpha + v0 * wv;
        state.acc.hi = state.acc.hi * alpha + v1 * wv;
    } else {
        uchar4 vp = *(device const uchar4*)(v_row + (lane << 2));
        float2 vsm = float2(((device const half2*)(v_row + 128ul))[blk]);
        float4 v0 = float4(vp.x & 15u, vp.x >> 4, vp.y & 15u, vp.y >> 4);
        float4 v1 = float4(vp.z & 15u, vp.z >> 4, vp.w & 15u, vp.w >> 4);
        float ws = w * vsm.x, wm = w * vsm.y;
        state.acc.lo = state.acc.lo * alpha + v0 * ws + wm;
        state.acc.hi = state.acc.hi * alpha + v1 * ws + wm;
    }
    state.l = state.l * alpha + w;
    state.m = m_new;
}

template <uint KBytes, uint VBytes>
static inline __attribute__((always_inline)) float qsa_score_one(
    device const uchar* k_cache, ulong slot, uint lane, QSAG2Values q, float q_sum)
{
    uint blk = lane >> 2;
    device const uchar* k_row = k_cache + slot * KBytes;
    if (KBytes == 272u) {
        device const char4* kp = (device const char4*)(k_row + (lane << 3));
        float sk = float(((device const half*)(k_row + 256ul))[blk]);
        return simd_sum((dot(q.lo, float4(kp[0])) + dot(q.hi, float4(kp[1]))) * sk);
    } else if (KBytes == 112u) {
        device const uchar* kp = k_row + lane * 3u;
        uint bits = uint(kp[0]) | (uint(kp[1]) << 8) | (uint(kp[2]) << 16);
        float sk = float(((device const half*)(k_row + 96ul))[blk]);
        float4 k0 = float4(Q3_LUT[bits & 7u], Q3_LUT[(bits >> 3) & 7u], Q3_LUT[(bits >> 6) & 7u], Q3_LUT[(bits >> 9) & 7u]);
        float4 k1 = float4(Q3_LUT[(bits >> 12) & 7u], Q3_LUT[(bits >> 15) & 7u], Q3_LUT[(bits >> 18) & 7u], Q3_LUT[(bits >> 21) & 7u]);
        return simd_sum((dot(q.lo, k0) + dot(q.hi, k1)) * sk);
    } else if (KBytes == 80u) {
        uint bits = uint(*(device const ushort*)(k_row + lane * 2u));
        float sk = float(((device const half*)(k_row + 64ul))[blk]);
        float4 k0 = float4(Q2_LUT[bits & 3u], Q2_LUT[(bits >> 2) & 3u], Q2_LUT[(bits >> 4) & 3u], Q2_LUT[(bits >> 6) & 3u]);
        float4 k1 = float4(Q2_LUT[(bits >> 8) & 3u], Q2_LUT[(bits >> 10) & 3u], Q2_LUT[(bits >> 12) & 3u], Q2_LUT[(bits >> 14) & 3u]);
        return simd_sum((dot(q.lo, k0) + dot(q.hi, k1)) * sk);
    } else {
        uchar4 kp = *(device const uchar4*)(k_row + (lane << 2));
        float2 ksm = float2(((device const half2*)(k_row + 128ul))[blk]);
        float4 k0 = float4(kp.x & 15u, kp.x >> 4, kp.y & 15u, kp.y >> 4);
        float4 k1 = float4(kp.z & 15u, kp.z >> 4, kp.w & 15u, kp.w >> 4);
        return simd_sum((dot(q.lo, k0) + dot(q.hi, k1)) * ksm.x + q_sum * ksm.y);
    }
}

template <uint VBytes>
static inline __attribute__((always_inline)) void qsa_accum_v(
    device const uchar* v_cache, ulong slot, uint lane, float w, thread QSAG2Values& acc)
{
    uint blk = lane >> 2;
    device const uchar* v_row = v_cache + slot * VBytes;
    if (VBytes == 272u) {
        device const char4* vp = (device const char4*)(v_row + (lane << 3));
        float wv = w * float(((device const half*)(v_row + 256ul))[blk]);
        acc.lo += float4(vp[0]) * wv;
        acc.hi += float4(vp[1]) * wv;
    } else if (VBytes == 112u) {
        device const uchar* vp = v_row + lane * 3u;
        uint bits = uint(vp[0]) | (uint(vp[1]) << 8) | (uint(vp[2]) << 16);
        float wv = w * float(((device const half*)(v_row + 96ul))[blk]);
        float4 v0 = float4(Q3_LUT[bits & 7u], Q3_LUT[(bits >> 3) & 7u], Q3_LUT[(bits >> 6) & 7u], Q3_LUT[(bits >> 9) & 7u]);
        float4 v1 = float4(Q3_LUT[(bits >> 12) & 7u], Q3_LUT[(bits >> 15) & 7u], Q3_LUT[(bits >> 18) & 7u], Q3_LUT[(bits >> 21) & 7u]);
        acc.lo += v0 * wv;
        acc.hi += v1 * wv;
    } else if (VBytes == 80u) {
        uint bits = uint(*(device const ushort*)(v_row + lane * 2u));
        float wv = w * float(((device const half*)(v_row + 64ul))[blk]);
        float4 v0 = float4(Q2_LUT[bits & 3u], Q2_LUT[(bits >> 2) & 3u], Q2_LUT[(bits >> 4) & 3u], Q2_LUT[(bits >> 6) & 3u]);
        float4 v1 = float4(Q2_LUT[(bits >> 8) & 3u], Q2_LUT[(bits >> 10) & 3u], Q2_LUT[(bits >> 12) & 3u], Q2_LUT[(bits >> 14) & 3u]);
        acc.lo += v0 * wv;
        acc.hi += v1 * wv;
    } else {
        uchar4 vp = *(device const uchar4*)(v_row + (lane << 2));
        float2 vsm = float2(((device const half2*)(v_row + 128ul))[blk]);
        float4 v0 = float4(vp.x & 15u, vp.x >> 4, vp.y & 15u, vp.y >> 4);
        float4 v1 = float4(vp.z & 15u, vp.z >> 4, vp.w & 15u, vp.w >> 4);
        float ws = w * vsm.x, wm = w * vsm.y;
        acc.lo += v0 * ws + wm;
        acc.hi += v1 * ws + wm;
    }
}

// Phase 61: 4-token block-softmax with pipelined K-then-V loads (1 rescale + 5 exp per 4 tokens instead of 4 + 8).
template <uint KBytes, uint VBytes, typename CacheT>
static inline __attribute__((always_inline)) void qsa_attend_block4(
    device const CacheT* k_cache, device const CacheT* v_cache, uint t0, uint n_head_kv,
    uint kv_h, uint lane, QSAG2Values q, float q_sum, thread QSAG2State& state)
{
    ulong s0 = ulong(t0) * n_head_kv + kv_h;
    ulong s1 = s0 + n_head_kv, s2 = s0 + 2ul * n_head_kv, s3 = s0 + 3ul * n_head_kv;
    if (KBytes == 512u) {
        device const half* kc = (device const half*)k_cache;
        device const half* vc = (device const half*)v_cache;
        auto sc_f16 = [&](ulong sl) -> float {
            device const half* kp = kc + sl * 256ul + ulong(lane);
            return simd_sum(q.lo.x*float(kp[0]) + q.lo.y*float(kp[32]) + q.lo.z*float(kp[64]) + q.lo.w*float(kp[96])
                          + q.hi.x*float(kp[128]) + q.hi.y*float(kp[160]) + q.hi.z*float(kp[192]) + q.hi.w*float(kp[224]));
        };
        float sc0 = sc_f16(s0), sc1 = sc_f16(s1), sc2 = sc_f16(s2), sc3 = sc_f16(s3);
        float m_new = max(state.m, max(max(sc0, sc1), max(sc2, sc3)));
        float alpha = exp(state.m - m_new);
        float w0 = exp(sc0 - m_new), w1 = exp(sc1 - m_new), w2 = exp(sc2 - m_new), w3 = exp(sc3 - m_new);
        state.acc.lo *= alpha; state.acc.hi *= alpha;
        auto acc_f16 = [&](ulong sl, float w) {
            device const half* vp = vc + sl * 256ul + ulong(lane);
            state.acc.lo.x += w * float(vp[0]);   state.acc.lo.y += w * float(vp[32]);
            state.acc.lo.z += w * float(vp[64]);  state.acc.lo.w += w * float(vp[96]);
            state.acc.hi.x += w * float(vp[128]); state.acc.hi.y += w * float(vp[160]);
            state.acc.hi.z += w * float(vp[192]); state.acc.hi.w += w * float(vp[224]);
        };
        acc_f16(s0, w0); acc_f16(s1, w1); acc_f16(s2, w2); acc_f16(s3, w3);
        state.l = state.l * alpha + (w0 + w1 + w2 + w3);
        state.m = m_new;
    } else {
        device const uchar* kc = (device const uchar*)k_cache;
        device const uchar* vc = (device const uchar*)v_cache;
        float sc0 = qsa_score_one<KBytes, VBytes>(kc, s0, lane, q, q_sum);
        float sc1 = qsa_score_one<KBytes, VBytes>(kc, s1, lane, q, q_sum);
        float sc2 = qsa_score_one<KBytes, VBytes>(kc, s2, lane, q, q_sum);
        float sc3 = qsa_score_one<KBytes, VBytes>(kc, s3, lane, q, q_sum);
        float m_new = max(state.m, max(max(sc0, sc1), max(sc2, sc3)));
        float alpha = exp(state.m - m_new);
        float w0 = exp(sc0 - m_new), w1 = exp(sc1 - m_new), w2 = exp(sc2 - m_new), w3 = exp(sc3 - m_new);
        state.acc.lo *= alpha; state.acc.hi *= alpha;
        qsa_accum_v<VBytes>(vc, s0, lane, w0, state.acc);
        qsa_accum_v<VBytes>(vc, s1, lane, w1, state.acc);
        qsa_accum_v<VBytes>(vc, s2, lane, w2, state.acc);
        qsa_accum_v<VBytes>(vc, s3, lane, w3, state.acc);
        state.l = state.l * alpha + (w0 + w1 + w2 + w3);
        state.m = m_new;
    }
}

template <uint KBytes, uint VBytes, typename CacheT>
static inline __attribute__((always_inline)) void qsa_attend_position(
    device const CacheT* k_cache, device const CacheT* v_cache, uint pos, uint n_head_kv,
    uint kv_h, uint lane, QSAG2Values q, float q_sum, thread QSAG2State& state)
{
    ulong slot = ulong(pos) * n_head_kv + kv_h;
    if (KBytes == 512u) {
        qsa_attend_one((device const half*)k_cache, (device const half*)v_cache, slot, lane, q, state);
    } else {
        qsa_attend_one<KBytes, VBytes>((device const uchar*)k_cache, (device const uchar*)v_cache,
                                     slot, lane, q, q_sum, state);
    }
}

template <uint KBytes, uint VBytes, bool Split, typename CacheT>
static inline __attribute__((always_inline)) void qsa_attn_single(
    device const float* q_in, device const float* gate_in,
    device const CacheT* k_cache, device const CacheT* v_cache, device const uint* top_blocks,
    device float* out, device float2* split_ml, constant QSAParams& p,
    uint2 tg_id, uint lane, uint sg_id,
    threadgroup float* s_m, threadgroup float* s_l, threadgroup float (*s_acc)[256])
{
    uint h = tg_id.x, b = Split ? 0u : tg_id.y;
    uint kv_h = h >> 3;
    uint first = Split ? tg_id.y * 8u + sg_id : sg_id;
    const uint step = Split ? 32u : 8u;
    uint seq_len = p.pos0 + b + 1u;
    const bool wide_offsets = KBytes == 272u && VBytes == 160u;
    ulong head_base = wide_offsets ? (ulong(b) * p.n_head + h) * 256ul : ulong((b * p.n_head + h) * 256u);
    QSAG2Values q = qsa_g2_load_query<KBytes>(q_in + head_base, p.kq_scale, lane);
    float q_sum = 0.0f;
    if (KBytes == 160u) q_sum = (q.lo.x + q.lo.y + q.lo.z + q.lo.w) + (q.hi.x + q.hi.y + q.hi.z + q.hi.w);

    QSAG2State state = {-INFINITY, 0.0f, {float4(0.0f), float4(0.0f)}};
    const uint top_k_blocks = p.idx_budget / p.idx_kpool;
    const bool tree_mode = (p.tree_anc0 != 0u);
    const uint anc_mask = tree_mode ? qsa_tree_anc_mask(p, b) : 0xFFu;
    const uint n_full_pools = (tree_mode ? p.pos0 : seq_len) >> 2;
    if (n_full_pools <= top_k_blocks) {
        for (uint t = first; t < seq_len; t += step) {
            if (tree_mode && t >= p.pos0 && ((anc_mask >> (t - p.pos0)) & 1u) == 0u) continue;
            qsa_attend_position<KBytes, VBytes>(k_cache, v_cache, t, p.n_head_kv, kv_h, lane, q, q_sum, state);
        }
    } else {
        for (uint bi = first; bi < top_k_blocks; bi += step) {
            ulong block = wide_offsets && !Split ? ulong(b) * top_k_blocks + bi : ulong(b * top_k_blocks + bi);
            uint t0 = top_blocks[block] << 2;
            qsa_attend_block4<KBytes, VBytes>(k_cache, v_cache, t0, p.n_head_kv, kv_h, lane, q, q_sum, state);
        }
        if (first == 0u) {
            for (uint t = n_full_pools << 2; t < seq_len; ++t) {
                if (tree_mode && t >= p.pos0 && ((anc_mask >> (t - p.pos0)) & 1u) == 0u) continue;
                qsa_attend_position<KBytes, VBytes>(k_cache, v_cache, t, p.n_head_kv, kv_h, lane, q, q_sum, state);
            }
        }
    }

    if (lane == 0u) { s_m[sg_id] = state.m; s_l[sg_id] = state.l; }
    const uint stride = VBytes == 512u ? 32u : 1u;
    uint base = VBytes == 512u ? lane : lane << 3;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        s_acc[sg_id][base + i * stride] = state.acc.lo[i];
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        s_acc[sg_id][base + (i + 4u) * stride] = state.acc.hi[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dim = sg_id * 32u + lane;
    float gmax = -INFINITY;
    for (uint s = 0; s < 8u; ++s) gmax = max(gmax, s_m[s]);
    float gsum = 0.0f, gacc = 0.0f;
    for (uint s = 0; s < 8u; ++s) {
        if (s_l[s] > 0.0f) {
            float sc = exp(s_m[s] - gmax);
            gsum += s_l[s] * sc;
            gacc += s_acc[s][dim] * sc;
        }
    }
    if (Split) {
        uint split = h * 4u + tg_id.y;
        out[split * 256u + dim] = gacc;
        if (sg_id == 0u && lane == 0u) split_ml[split] = float2(gmax, gsum);
    } else {
        float y = (gsum > 0.0f) ? (gacc / gsum) : 0.0f;
        if (VBytes == 160u || VBytes == 112u || VBytes == 80u) y = wht32(y, lane);
        ulong out_pos = wide_offsets ? head_base + dim : ulong(uint(head_base) + dim);
        out[out_pos] = y * sigmoid_f(gate_in[out_pos]);
    }
}

kernel void qsa_attn_gated(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const half* k_cache [[buffer(2)]],
    device const half* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_attn_single<512u, 512u, false>(
        q_in, gate_in, k_cache, v_cache, top_blocks, out, nullptr, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_q8(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_attn_single<272u, 272u, false>(
        q_in, gate_in, k_cache, v_cache, top_blocks, out, nullptr, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_q4(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_attn_single<160u, 160u, false>(
        q_in, gate_in, k_cache, v_cache, top_blocks, out, nullptr, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_q3(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_attn_single<112u, 112u, false>(
        q_in, gate_in, k_cache, v_cache, top_blocks, out, nullptr, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_q2(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_attn_single<80u, 80u, false>(
        q_in, gate_in, k_cache, v_cache, top_blocks, out, nullptr, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_k3v2(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_attn_single<112u, 80u, false>(
        q_in, gate_in, k_cache, v_cache, top_blocks, out, nullptr, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_k8v4(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_attn_single<272u, 160u, false>(
        q_in, gate_in, k_cache, v_cache, top_blocks, out, nullptr, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

template <uint KBytes, uint VBytes>
inline void qsa_g2_attend(
    device const half* k_cache, device const half* v_cache, ulong slot, uint lane,
    QSAG2Values q0, QSAG2Values q1,
    thread QSAG2State& state0, thread QSAG2State& state1)
{
    QSAG2Values k = qsa_g2_load_strided(k_cache + slot * 256ul, lane);
    float score0 = qsa_g2_score_f16(q0, k);
    float score1 = qsa_g2_score_f16(q1, k);
    QSAG2Values v = qsa_g2_load_strided(v_cache + slot * 256ul, lane);
    qsa_g2_update(score0, v, state0);
    qsa_g2_update(score1, v, state1);
}

template <uint RowBytes>
inline QSAG2Values qsa_g2_dequant(device const uchar* row, uint lane)
{
    uint blk = lane >> 2;
    if (RowBytes == 272u) {
        device const char4* packed = (device const char4*)(row + (lane << 3));
        float scale = float(((device const half*)(row + 256ul))[blk]);
        return {float4(packed[0]) * scale, float4(packed[1]) * scale};
    }
    if (RowBytes == 112u) {
        device const uchar* p3 = row + lane * 3u;
        uint bits = uint(p3[0]) | (uint(p3[1]) << 8) | (uint(p3[2]) << 16);
        float scale = float(((device const half*)(row + 96ul))[blk]);
        float4 lo = float4(Q3_LUT[bits & 7u], Q3_LUT[(bits >> 3) & 7u], Q3_LUT[(bits >> 6) & 7u], Q3_LUT[(bits >> 9) & 7u]);
        float4 hi = float4(Q3_LUT[(bits >> 12) & 7u], Q3_LUT[(bits >> 15) & 7u], Q3_LUT[(bits >> 18) & 7u], Q3_LUT[(bits >> 21) & 7u]);
        return {lo * scale, hi * scale};
    }
    if (RowBytes == 80u) {
        uint bits = uint(*(device const ushort*)(row + lane * 2u));
        float scale = float(((device const half*)(row + 64ul))[blk]);
        float4 lo = float4(Q2_LUT[bits & 3u], Q2_LUT[(bits >> 2) & 3u], Q2_LUT[(bits >> 4) & 3u], Q2_LUT[(bits >> 6) & 3u]);
        float4 hi = float4(Q2_LUT[(bits >> 8) & 3u], Q2_LUT[(bits >> 10) & 3u], Q2_LUT[(bits >> 12) & 3u], Q2_LUT[(bits >> 14) & 3u]);
        return {lo * scale, hi * scale};
    }

    uchar4 packed = *(device const uchar4*)(row + (lane << 2));
    float2 scale_min = float2(((device const half2*)(row + 128ul))[blk]);
    float4 lo = float4(packed.x & 15u, packed.x >> 4, packed.y & 15u, packed.y >> 4);
    float4 hi = float4(packed.z & 15u, packed.z >> 4, packed.w & 15u, packed.w >> 4);
    return {lo * scale_min.x + scale_min.y, hi * scale_min.x + scale_min.y};
}

template <uint KBytes, uint VBytes>
inline void qsa_g2_attend(
    device const uchar* k_cache, device const uchar* v_cache, ulong slot, uint lane,
    QSAG2Values q0, QSAG2Values q1,
    thread QSAG2State& state0, thread QSAG2State& state1)
{
    QSAG2Values k = qsa_g2_dequant<KBytes>(k_cache + slot * KBytes, lane);
    float score0 = simd_sum(dot(q0.lo, k.lo) + dot(q0.hi, k.hi));
    float score1 = simd_sum(dot(q1.lo, k.lo) + dot(q1.hi, k.hi));
    QSAG2Values v = qsa_g2_dequant<VBytes>(v_cache + slot * VBytes, lane);
    qsa_g2_update(score0, v, state0);
    qsa_g2_update(score1, v, state1);
}

// Phase 61: 2-head shared-KV 4-token block-softmax + pipelined K-then-V loads.
template <uint KBytes, uint VBytes, typename Cache>
static inline __attribute__((always_inline)) void qsa_g2_attend_block4(
    device const Cache* k_cache, device const Cache* v_cache, ulong s0, uint n_head_kv, uint lane,
    QSAG2Values q0, QSAG2Values q1, thread QSAG2State& state0, thread QSAG2State& state1)
{
    ulong slots[4] = { s0, s0 + n_head_kv, s0 + 2ul * n_head_kv, s0 + 3ul * n_head_kv };
    float sc0[4], sc1[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        if (KBytes == 512u) {
            QSAG2Values k = qsa_g2_load_strided(((device const half*)k_cache) + slots[i] * 256ul, lane);
            sc0[i] = qsa_g2_score_f16(q0, k);
            sc1[i] = qsa_g2_score_f16(q1, k);
        } else {
            QSAG2Values k = qsa_g2_dequant<KBytes>(((device const uchar*)k_cache) + slots[i] * KBytes, lane);
            sc0[i] = simd_sum(dot(q0.lo, k.lo) + dot(q0.hi, k.hi));
            sc1[i] = simd_sum(dot(q1.lo, k.lo) + dot(q1.hi, k.hi));
        }
    }
    float m0_new = max(state0.m, max(max(sc0[0], sc0[1]), max(sc0[2], sc0[3])));
    float a0 = exp(state0.m - m0_new);
    float w0[4] = { exp(sc0[0] - m0_new), exp(sc0[1] - m0_new), exp(sc0[2] - m0_new), exp(sc0[3] - m0_new) };
    state0.acc.lo *= a0; state0.acc.hi *= a0;
    state0.l = state0.l * a0 + (w0[0] + w0[1] + w0[2] + w0[3]);
    state0.m = m0_new;

    float m1_new = max(state1.m, max(max(sc1[0], sc1[1]), max(sc1[2], sc1[3])));
    float a1 = exp(state1.m - m1_new);
    float w1[4] = { exp(sc1[0] - m1_new), exp(sc1[1] - m1_new), exp(sc1[2] - m1_new), exp(sc1[3] - m1_new) };
    state1.acc.lo *= a1; state1.acc.hi *= a1;
    state1.l = state1.l * a1 + (w1[0] + w1[1] + w1[2] + w1[3]);
    state1.m = m1_new;

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        QSAG2Values v = (VBytes == 512u)
            ? qsa_g2_load_strided(((device const half*)v_cache) + slots[i] * 256ul, lane)
            : qsa_g2_dequant<VBytes>(((device const uchar*)v_cache) + slots[i] * VBytes, lane);
        state0.acc.lo += v.lo * w0[i]; state0.acc.hi += v.hi * w0[i];
        state1.acc.lo += v.lo * w1[i]; state1.acc.hi += v.hi * w1[i];
    }
}

template <uint VBytes, bool Split = false>
inline void qsa_g2_write(
    QSAG2State state, uint sg_id, uint lane,
    threadgroup float* s_m, threadgroup float* s_l, threadgroup float (*s_acc)[256],
    device const float* gate, device float* out, device float2* split_ml = nullptr, uint split_idx = 0u)
{
    if (lane == 0u) {
        s_m[sg_id] = state.m;
        s_l[sg_id] = state.l;
    }
    const uint stride = VBytes == 512u ? 32u : 1u;
    uint base = VBytes == 512u ? lane : lane << 3;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        s_acc[sg_id][base + i * stride] = state.acc.lo[i];
        s_acc[sg_id][base + (i + 4u) * stride] = state.acc.hi[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dim = sg_id * 32u + lane;
    float gmax = -INFINITY;
    for (uint s = 0; s < 8u; ++s) gmax = max(gmax, s_m[s]);
    float gsum = 0.0f, gacc = 0.0f;
    for (uint s = 0; s < 8u; ++s) {
        if (s_l[s] > 0.0f) {
            float sc = exp(s_m[s] - gmax);
            gsum += s_l[s] * sc;
            gacc += s_acc[s][dim] * sc;
        }
    }
    if (Split) {
        out[split_idx * 256u + dim] = gacc;
        if (sg_id == 0u && lane == 0u) split_ml[split_idx] = float2(gmax, gsum);
    } else {
        float y = (gsum > 0.0f) ? (gacc / gsum) : 0.0f;
        if (VBytes == 160u || VBytes == 112u || VBytes == 80u) y = wht32(y, lane);
        out[dim] = y * sigmoid_f(gate[dim]);
    }
}

template <uint KBytes, uint VBytes, bool Split = false, typename Cache>
inline void qsa_g2(
    device const float* q_in, device const float* gate_in,
    device const Cache* k_cache, device const Cache* v_cache,
    device const uint* top_blocks, device float* out, constant QSAParams& p,
    uint2 tg_id, uint lane, uint sg_id,
    threadgroup float* s_m, threadgroup float* s_l, threadgroup float (*s_acc)[256],
    device float2* split_ml = nullptr)
{
    uint h0 = tg_id.x * 2u;
    uint h1 = h0 + 1u;
    uint kv_h = h0 >> 3;
    uint b = Split ? 0u : tg_id.y;
    uint first = Split ? tg_id.y * 8u + sg_id : sg_id;
    const uint step = Split ? 64u : 8u;
    uint seq_len = p.pos0 + b + 1u;
    ulong head0 = (ulong(b) * p.n_head + h0) * 256ul;
    ulong head1 = (ulong(b) * p.n_head + h1) * 256ul;
    QSAG2Values q0 = qsa_g2_load_query<KBytes>(q_in + head0, p.kq_scale, lane);
    QSAG2Values q1 = qsa_g2_load_query<KBytes>(q_in + head1, p.kq_scale, lane);
    QSAG2State state0 = {-INFINITY, 0.0f, {float4(0.0f), float4(0.0f)}};
    QSAG2State state1 = state0;

    #define ATTEND_ONE_G2(slot) \
        qsa_g2_attend<KBytes, VBytes>(k_cache, v_cache, slot, lane, q0, q1, state0, state1)
    const uint top_k_blocks = p.idx_budget / p.idx_kpool;
    const bool tree_mode = (p.tree_anc0 != 0u);
    const uint anc_mask = tree_mode ? qsa_tree_anc_mask(p, b) : 0xFFu;
    const uint n_full_pools = (tree_mode ? p.pos0 : seq_len) >> 2;
    if (n_full_pools <= top_k_blocks) {
        for (uint t = first; t < seq_len; t += step) {
            if (tree_mode && t >= p.pos0 && ((anc_mask >> (t - p.pos0)) & 1u) == 0u) continue;
            ATTEND_ONE_G2(ulong(t) * p.n_head_kv + kv_h);
        }
    } else {
        for (uint bi = first; bi < top_k_blocks; bi += step) {
            uint t0 = top_blocks[ulong(b) * top_k_blocks + bi] << 2;
            ulong slot = ulong(t0) * p.n_head_kv + kv_h;
            qsa_g2_attend_block4<KBytes, VBytes>(k_cache, v_cache, slot, p.n_head_kv, lane, q0, q1, state0, state1);
        }
        if (first == 0u) {
            for (uint t = n_full_pools << 2; t < seq_len; ++t) {
                if (tree_mode && t >= p.pos0 && ((anc_mask >> (t - p.pos0)) & 1u) == 0u) continue;
                ATTEND_ONE_G2(ulong(t) * p.n_head_kv + kv_h);
            }
        }
    }
    #undef ATTEND_ONE_G2

    if (Split) {
        qsa_g2_write<VBytes, true>(state0, sg_id, lane, s_m, s_l, s_acc, nullptr, out, split_ml, h0 * 8u + tg_id.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_g2_write<VBytes, true>(state1, sg_id, lane, s_m, s_l, s_acc, nullptr, out, split_ml, h1 * 8u + tg_id.y);
    } else {
        qsa_g2_write<VBytes, false>(state0, sg_id, lane, s_m, s_l, s_acc, gate_in + head0, out + head0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_g2_write<VBytes, false>(state1, sg_id, lane, s_m, s_l, s_acc, gate_in + head1, out + head1);
    }
}

kernel void qsa_attn_gated_g2(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const half* k_cache [[buffer(2)]],
    device const half* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<512u, 512u>(q_in, gate_in, k_cache, v_cache, top_blocks, out, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_g2_q8(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<272u, 272u>(q_in, gate_in, k_cache, v_cache, top_blocks, out, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_g2_q4(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<160u, 160u>(q_in, gate_in, k_cache, v_cache, top_blocks, out, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_g2_q3(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<112u, 112u>(q_in, gate_in, k_cache, v_cache, top_blocks, out, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_g2_q2(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<80u, 80u>(q_in, gate_in, k_cache, v_cache, top_blocks, out, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_g2_k3v2(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<112u, 80u>(q_in, gate_in, k_cache, v_cache, top_blocks, out, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

kernel void qsa_attn_gated_g2_k8v4(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<272u, 160u>(q_in, gate_in, k_cache, v_cache, top_blocks, out, p, tg_id, lane, sg_id, s_m, s_l, s_acc);
}

// Phase 61: 2-Pass Shared-KV G2 Split-8 QSA Attention for B=1 long-context decode (8 head-pairs x 8 splits = 64 TGs, 2x less KV bandwidth).
kernel void qsa_attn_split(
    device const float* q_in [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device const uint* top_blocks [[buffer(3)]],
    device float* split_out [[buffer(4)]],
    device float2* split_ml [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<512u, 512u, true>(q_in, nullptr, k_cache, v_cache, top_blocks, split_out, p, tg_id, lane, sg_id, s_m, s_l, s_acc, split_ml);
}

kernel void qsa_attn_split_q8(
    device const float* q_in [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const uint* top_blocks [[buffer(3)]],
    device float* split_out [[buffer(4)]],
    device float2* split_ml [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<272u, 272u, true>(q_in, nullptr, k_cache, v_cache, top_blocks, split_out, p, tg_id, lane, sg_id, s_m, s_l, s_acc, split_ml);
}

kernel void qsa_attn_split_q4(
    device const float* q_in [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const uint* top_blocks [[buffer(3)]],
    device float* split_out [[buffer(4)]],
    device float2* split_ml [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<160u, 160u, true>(q_in, nullptr, k_cache, v_cache, top_blocks, split_out, p, tg_id, lane, sg_id, s_m, s_l, s_acc, split_ml);
}

kernel void qsa_attn_split_q3(
    device const float* q_in [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const uint* top_blocks [[buffer(3)]],
    device float* split_out [[buffer(4)]],
    device float2* split_ml [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<112u, 112u, true>(q_in, nullptr, k_cache, v_cache, top_blocks, split_out, p, tg_id, lane, sg_id, s_m, s_l, s_acc, split_ml);
}

kernel void qsa_attn_split_q2(
    device const float* q_in [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const uint* top_blocks [[buffer(3)]],
    device float* split_out [[buffer(4)]],
    device float2* split_ml [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<80u, 80u, true>(q_in, nullptr, k_cache, v_cache, top_blocks, split_out, p, tg_id, lane, sg_id, s_m, s_l, s_acc, split_ml);
}

kernel void qsa_attn_split_k3v2(
    device const float* q_in [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const uint* top_blocks [[buffer(3)]],
    device float* split_out [[buffer(4)]],
    device float2* split_ml [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<112u, 80u, true>(q_in, nullptr, k_cache, v_cache, top_blocks, split_out, p, tg_id, lane, sg_id, s_m, s_l, s_acc, split_ml);
}

kernel void qsa_attn_split_k8v4(
    device const float* q_in [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const uint* top_blocks [[buffer(3)]],
    device float* split_out [[buffer(4)]],
    device float2* split_ml [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    qsa_g2<272u, 160u, true>(q_in, nullptr, k_cache, v_cache, top_blocks, split_out, p, tg_id, lane, sg_id, s_m, s_l, s_acc, split_ml);
}

inline QSAG2Values qsa_load_nvfp4(device const uchar* row, uint lane) {
    uchar4 q = *(device const uchar4*)(row + (lane << 2));
    float scale = float(((device const half*)(row + 128u))[lane >> 1]);
    return {
        float4(E2M1_LUT[q.x & 15u], E2M1_LUT[q.x >> 4],
               E2M1_LUT[q.y & 15u], E2M1_LUT[q.y >> 4]) * scale,
        float4(E2M1_LUT[q.z & 15u], E2M1_LUT[q.z >> 4],
               E2M1_LUT[q.w & 15u], E2M1_LUT[q.w >> 4]) * scale
    };
}

template <bool TwoHeads>
inline void qsa_attend_nvfp4(device const uchar* k_cache, device const uchar* v_cache,
                             ulong slot, uint lane, QSAG2Values q0, QSAG2Values q1,
                             thread QSAG2State& state0, thread QSAG2State& state1)
{
    QSAG2Values k = qsa_load_nvfp4(k_cache + slot * 160ul, lane);
    float score0 = simd_sum(dot(q0.lo, k.lo) + dot(q0.hi, k.hi));
    QSAG2Values v = qsa_load_nvfp4(v_cache + slot * 160ul, lane);
    qsa_g2_update(score0, v, state0);
    if (TwoHeads) {
        float score1 = simd_sum(dot(q1.lo, k.lo) + dot(q1.hi, k.hi));
        qsa_g2_update(score1, v, state1);
    }
}

template <bool TwoHeads, bool Split>
inline void qsa_scan_nvfp4(
    device const float* q_in, device const uchar* k_cache, device const uchar* v_cache,
    device const uint* top_blocks, constant QSAParams& p, uint h, uint b, uint split,
    uint lane, uint sg_id, thread QSAG2State& state0, thread QSAG2State& state1)
{
    device const float4* qp = (device const float4*)(q_in + (ulong(b) * p.n_head + h) * 256ul + lane * 8u);
    QSAG2Values q0 = {qp[0] * p.kq_scale, qp[1] * p.kq_scale};
    QSAG2Values q1 = q0;
    if (TwoHeads) q1 = {qp[64] * p.kq_scale, qp[65] * p.kq_scale};
    uint kv_h = h >> 3;
    uint first = Split ? split * 8u + sg_id : sg_id;
    uint stride = Split ? 64u : 8u;
    uint seq_len = p.pos0 + b + 1u;
    const bool tree_mode = (p.tree_anc0 != 0u);
    const uint anc_mask = tree_mode ? qsa_tree_anc_mask(p, b) : 0xFFu;
    uint full_pools = (tree_mode ? p.pos0 : seq_len) >> 2;
    uint top_k_blocks = p.idx_budget / p.idx_kpool;
    if (full_pools <= top_k_blocks) {
        for (uint t = first; t < seq_len; t += stride) {
            if (tree_mode && t >= p.pos0 && ((anc_mask >> (t - p.pos0)) & 1u) == 0u) continue;
            qsa_attend_nvfp4<TwoHeads>(k_cache, v_cache, ulong(t) * p.n_head_kv + kv_h,
                                      lane, q0, q1, state0, state1);
        }
    } else {
        for (uint bi = first; bi < top_k_blocks; bi += stride) {
            uint t = top_blocks[ulong(b) * top_k_blocks + bi] << 2;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                qsa_attend_nvfp4<TwoHeads>(k_cache, v_cache, ulong(t + i) * p.n_head_kv + kv_h,
                                          lane, q0, q1, state0, state1);
            }
        }
        if (first == 0u) {
            for (uint t = full_pools << 2; t < seq_len; ++t) {
                if (tree_mode && t >= p.pos0 && ((anc_mask >> (t - p.pos0)) & 1u) == 0u) continue;
                qsa_attend_nvfp4<TwoHeads>(k_cache, v_cache, ulong(t) * p.n_head_kv + kv_h,
                                          lane, q0, q1, state0, state1);
            }
        }
    }
}

inline float3 qsa_reduce_nvfp4(QSAG2State state, uint sg_id, uint lane,
                               threadgroup float* s_m, threadgroup float* s_l,
                               threadgroup float (*s_acc)[256])
{
    if (lane == 0u) {
        s_m[sg_id] = state.m;
        s_l[sg_id] = state.l;
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        s_acc[sg_id][lane * 8u + i] = state.acc.lo[i];
        s_acc[sg_id][lane * 8u + i + 4u] = state.acc.hi[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dim = sg_id * 32u + lane;
    float m = -INFINITY, sum = 0.0f, acc = 0.0f;
    for (uint s = 0u; s < 8u; ++s) m = max(m, s_m[s]);
    for (uint s = 0u; s < 8u; ++s) {
        if (s_l[s] > 0.0f) {
            float scale = exp(s_m[s] - m);
            sum += s_l[s] * scale;
            acc += s_acc[s][dim] * scale;
        }
    }
    return float3(m, sum, acc);
}

inline float qsa_gate_nvfp4(float3 reduced, float gate) {
    float y = reduced.y > 0.0f ? reduced.z / reduced.y : 0.0f;
    return y * sigmoid_f(gate);
}

kernel void qsa_attn_gated_nvfp4(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    QSAG2State state = {-INFINITY, 0.0f, {float4(0.0f), float4(0.0f)}};
    QSAG2State unused = state;
    qsa_scan_nvfp4<false, false>(q_in, k_cache, v_cache, top_blocks, p, tg_id.x, tg_id.y,
                                 0u, lane, sg_id, state, unused);
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    ulong dim = (ulong(tg_id.y) * p.n_head + tg_id.x) * 256ul + sg_id * 32u + lane;
    float3 reduced = qsa_reduce_nvfp4(state, sg_id, lane, s_m, s_l, s_acc);
    out[dim] = qsa_gate_nvfp4(reduced, gate_in[dim]);
}

kernel void qsa_attn_gated_g2_nvfp4(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device const uchar* v_cache [[buffer(3)]],
    device const uint* top_blocks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x * 2u, b = tg_id.y;
    QSAG2State state0 = {-INFINITY, 0.0f, {float4(0.0f), float4(0.0f)}};
    QSAG2State state1 = state0;
    qsa_scan_nvfp4<true, false>(q_in, k_cache, v_cache, top_blocks, p, h, b,
                                0u, lane, sg_id, state0, state1);
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    ulong dim = (ulong(b) * p.n_head + h) * 256ul + sg_id * 32u + lane;
    float3 reduced0 = qsa_reduce_nvfp4(state0, sg_id, lane, s_m, s_l, s_acc);
    out[dim] = qsa_gate_nvfp4(reduced0, gate_in[dim]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 reduced1 = qsa_reduce_nvfp4(state1, sg_id, lane, s_m, s_l, s_acc);
    out[dim + 256ul] = qsa_gate_nvfp4(reduced1, gate_in[dim + 256ul]);
}

kernel void qsa_attn_split_nvfp4(
    device const float* q_in [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const uint* top_blocks [[buffer(3)]],
    device float* split_out [[buffer(4)]],
    device float2* split_ml [[buffer(5)]],
    constant QSAParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    QSAG2State state0 = {-INFINITY, 0.0f, {float4(0.0f), float4(0.0f)}};
    QSAG2State state1 = state0;
    uint h0 = tg_id.x * 2u;
    qsa_scan_nvfp4<true, true>(q_in, k_cache, v_cache, top_blocks, p, h0, 0u,
                               tg_id.y, lane, sg_id, state0, state1);
    threadgroup float s_m[8], s_l[8], s_acc[8][256];
    uint dim = sg_id * 32u + lane;
    float3 r0 = qsa_reduce_nvfp4(state0, sg_id, lane, s_m, s_l, s_acc);
    uint s0 = h0 * 8u + tg_id.y;
    split_out[s0 * 256u + dim] = r0.z;
    if (dim == 0u) split_ml[s0] = r0.xy;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 r1 = qsa_reduce_nvfp4(state1, sg_id, lane, s_m, s_l, s_acc);
    uint s1 = (h0 + 1u) * 8u + tg_id.y;
    split_out[s1 * 256u + dim] = r1.z;
    if (dim == 0u) split_ml[s1] = r1.xy;
}

kernel void qsa_attn_split_merge(
    device const float* split_out [[buffer(0)]], // [16, 8, 256]
    device const float2* split_ml [[buffer(1)]], // [16, 8]
    device const float* gate_in [[buffer(2)]],   // [16, 256]
    device float* out [[buffer(3)]],             // [16, 256]
    constant uint& do_wht [[buffer(4)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint dim = sg_id * 32u + lane;
    float2 ml[8];
    float gmax = -INFINITY;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        ml[s] = split_ml[h * 8u + s];
        gmax = max(gmax, ml[s].x);
    }
    float gsum = 0.0f, gacc = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        if (ml[s].y > 0.0f) {
            float sc = exp(ml[s].x - gmax);
            gsum += ml[s].y * sc;
            gacc += split_out[(h * 8u + s) * 256u + dim] * sc;
        }
    }
    float y = (gsum > 0.0f) ? (gacc / gsum) : 0.0f;
    if (do_wht != 0u) y = wht32(y, lane);
    out[h * 256u + dim] = y * sigmoid_f(gate_in[h * 256u + dim]);
}

// ============================================================================
// Fused MoE + GPU-Indirect Grouped/Deduplicated MoE + Batched Shared Expert
// ============================================================================
struct MoEParams { uint K, N, n_expert, top_k, B; };

kernel void moe_router_gemv(
    device const float* W_router [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant MoEParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint e = tg_id.x * 4u + sg_id;
    if (e >= p.n_expert) return;
    uint b0 = tg_id.y * BT;
    uint nb_tok = min(BT, p.B - b0);
    device const float* w = W_router + ulong(e) * ulong(p.K);
    device const float* x0 = X + (b0 + 0u) * p.K;
    device const float* x1 = (BT > 1u) ? (X + (b0 + min(1u, nb_tok - 1u)) * p.K) : x0;
    device const float* x2 = (BT > 2u) ? (X + (b0 + min(2u, nb_tok - 1u)) * p.K) : x0;
    device const float* x3 = (BT > 3u) ? (X + (b0 + min(3u, nb_tok - 1u)) * p.K) : x0;
    device const float* x4 = (BT > 4u) ? (X + (b0 + min(4u, nb_tok - 1u)) * p.K) : x0;
    device const float* x5 = (BT > 5u) ? (X + (b0 + min(5u, nb_tok - 1u)) * p.K) : x0;
    device const float* x6 = (BT > 6u) ? (X + (b0 + min(6u, nb_tok - 1u)) * p.K) : x0;
    device const float* x7 = (BT > 7u) ? (X + (b0 + min(7u, nb_tok - 1u)) * p.K) : x0;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (uint col = lane * 4u; col < p.K; col += 128u) {
        float4 wv = *(device const float4*)(w + col);
        MM_FC_ACC4F(col, wv);
    }
    a0 = simd_sum(a0);
    if (BT > 1u) a1 = simd_sum(a1);
    if (BT > 2u) a2 = simd_sum(a2);
    if (BT > 3u) a3 = simd_sum(a3);
    if (BT > 4u) a4 = simd_sum(a4);
    if (BT > 5u) a5 = simd_sum(a5);
    if (BT > 6u) a6 = simd_sum(a6);
    if (BT > 7u) a7 = simd_sum(a7);
    if (lane == 0u) {
        logits[(b0 + 0u) * p.n_expert + e] = a0;
        if (BT > 1u && nb_tok > 1u) logits[(b0 + 1u) * p.n_expert + e] = a1;
        if (BT > 2u && nb_tok > 2u) logits[(b0 + 2u) * p.n_expert + e] = a2;
        if (BT > 3u && nb_tok > 3u) logits[(b0 + 3u) * p.n_expert + e] = a3;
        if (BT > 4u && nb_tok > 4u) logits[(b0 + 4u) * p.n_expert + e] = a4;
        if (BT > 5u && nb_tok > 5u) logits[(b0 + 5u) * p.n_expert + e] = a5;
        if (BT > 6u && nb_tok > 6u) logits[(b0 + 6u) * p.n_expert + e] = a6;
        if (BT > 7u && nb_tok > 7u) logits[(b0 + 7u) * p.n_expert + e] = a7;
    }
}

kernel void moe_router_select(
    device const float* logits_in [[buffer(0)]],
    device uint* top_ids [[buffer(1)]],
    device float* top_w [[buffer(2)]],
    constant MoEParams& p [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    float dotv = logits_in[b * p.n_expert + tid];
    threadgroup float sbuf[8], picked_w[8];
    threadgroup uint  ibuf[8], picked_i[8];

    float mx = simd_max(dotv);
    if (lane == 0u) sbuf[sg_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float gm = simd_max(lane < 8u ? sbuf[lane] : -INFINITY);
        if (lane == 0u) sbuf[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ex = exp(dotv - sbuf[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sm = simd_sum(ex);
    if (lane == 0u) sbuf[sg_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float gs = simd_sum(lane < 8u ? sbuf[lane] : 0.0f);
        if (lane == 0u) sbuf[0] = 1.0f / gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float pval = ex * sbuf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < p.top_k; ++k) {
        float sg_mx = simd_max(pval);
        uint sg_id_min = simd_min((pval == sg_mx) ? tid : 0xFFFFFFFFu);
        if (lane == 0u) { sbuf[sg_id] = sg_mx; ibuf[sg_id] = sg_id_min; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float v = lane < 8u ? sbuf[lane] : -1.0f;
            float gm = simd_max(v);
            uint win_id = simd_min((lane < 8u && v == gm) ? ibuf[lane] : 0xFFFFFFFFu);
            if (lane == 0u) { picked_w[k] = gm; picked_i[k] = win_id; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == picked_i[k]) pval = -2.0f;
    }
    if (tid < p.top_k) {
        float wsum = picked_w[0] + picked_w[1] + picked_w[2] + picked_w[3]
                   + picked_w[4] + picked_w[5] + picked_w[6] + picked_w[7];
        top_ids[b * p.top_k + tid] = picked_i[tid];
        top_w[b * p.top_k + tid]   = picked_w[tid] / max(wsum, 1e-12f);
    }
}

// GPU Expert Bucketing for B > 1 (deduplicates shared experts across MTP tokens AND prefill!)
// Groups all B * 8 (b, k) pairs by expert_id into tiles of up to 4 tokens per tile.
// Writes indirect dispatch grids for both Gate/Up (128, n_tiles, 1) and Down (512, n_tiles, 1)!
// Grid: (1, 1, 1), TG: (256, 1, 1)
struct MoETile {
    uint eid;
    uint cnt;      // 1..4
    uint bk[4];    // b * 8 + k
};

kernel void moe_bucket_experts(
    device const uint* top_ids [[buffer(0)]],      // [B * 8]
    device MoETile* tiles [[buffer(1)]],           // [max_tiles]
    device uint* indirect_gu [[buffer(2)]],        // {128, n_tiles, 1}
    device uint* indirect_dn [[buffer(3)]],        // {512, n_tiles, 1}
    constant uint& B [[buffer(4)]],
    constant uint& n_ff_exp [[buffer(5)]],         // 512
    constant uint& n_embd [[buffer(6)]],           // 2048
    uint tid [[thread_index_in_threadgroup]])
{
    uint total = B * 8u; // <= 512
    threadgroup uint s_ids[512];
    threadgroup atomic_uint tg_tiles;

    for (uint i = tid; i < total; i += 256u) s_ids[i] = top_ids[i];
    if (tid == 0u) atomic_store_explicit(&tg_tiles, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fast register bitmask path for B <= 8 (total <= 64, avoids 256B stack spill in MTP & DFlash2 verify)
    if (total <= 64u) {
        ulong mask = 0ul;
        for (uint i = 0; i < total; ++i) {
            if (s_ids[i] == tid) mask |= (1ul << i);
        }
        uint cnt = uint(popcount(mask));
        if (cnt > 0u) {
            uint n_my = (cnt + 3u) >> 2;
            uint base_t = atomic_fetch_add_explicit(&tg_tiles, n_my, memory_order_relaxed);
            for (uint t = 0; t < n_my; ++t) {
                MoETile tile;
                tile.eid = tid;
                uint c = 0u;
                while (c < 4u && mask != 0ul) {
                    uint idx = uint(ctz(mask));
                    tile.bk[c++] = idx;
                    mask &= (mask - 1ul);
                }
                tile.cnt = c;
                for (uint s = c; s < 4u; ++s) tile.bk[s] = tile.bk[0];
                tiles[base_t + t] = tile;
            }
        }
    } else {
        uint matched[64];
        uint cnt = 0u;
        for (uint i = 0; i < total; ++i) {
            if (s_ids[i] == tid) matched[cnt++] = i;
        }
        if (cnt > 0u) {
            uint n_my = (cnt + 3u) >> 2;
            uint base_t = atomic_fetch_add_explicit(&tg_tiles, n_my, memory_order_relaxed);
            for (uint t = 0; t < n_my; ++t) {
                uint c = min(4u, cnt - t * 4u);
                MoETile tile;
                tile.eid = tid;
                tile.cnt = c;
                for (uint s = 0; s < 4u; ++s) tile.bk[s] = (s < c) ? matched[t * 4u + s] : matched[t * 4u];
                tiles[base_t + t] = tile;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint n_tiles = atomic_load_explicit(&tg_tiles, memory_order_relaxed);
        indirect_gu[0] = (n_ff_exp + 7u) >> 3;
        indirect_gu[1] = n_tiles;
        indirect_gu[2] = 1u;
        indirect_dn[0] = (n_embd + 7u) >> 3;
        indirect_dn[1] = n_tiles;
        indirect_dn[2] = 1u;
    }
}

// GROUPED MoE Gate+Up+SiLU (IQ4_XS) — 2 rows/SIMD with specialized cnt==1 fast path.
// Dispatched indirectly with Grid: (64, n_tiles, 1), TG: (32, 4, 1)
static inline void moe_iq4xs_gu_single_row_pair(
    device const uchar* gp0, device const uchar* up0, device const uchar* gp1, device const uchar* up1,
    device const float* x0, device float* out, uint n_blocks, bool has_r1, uint lane)
{
    uint sub_off = lane >> 4, j = lane & 15u;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint ib = 0; ib < n_blocks; ++ib) {
        device const uchar* gb0 = gp0 + ib * 136u;
        device const uchar* ub0 = up0 + ib * 136u;
        device const uchar* gb1 = gp1 + ib * 136u;
        device const uchar* ub1 = up1 + ib * 136u;
        float dg0 = read_f16_aligned(gb0), du0 = read_f16_aligned(ub0);
        float dg1 = read_f16_aligned(gb1), du1 = read_f16_aligned(ub1);
        ushort shg0 = *(device const ushort*)(gb0 + 2), shu0 = *(device const ushort*)(ub0 + 2);
        ushort shg1 = *(device const ushort*)(gb1 + 2), shu1 = *(device const ushort*)(ub1 + 2);
        uint slg0 = *(device const uint*)(gb0 + 4), slu0 = *(device const uint*)(ub0 + 4);
        uint slg1 = *(device const uint*)(gb1 + 4), slu1 = *(device const uint*)(ub1 + 4);
        uint base = ib << 8;

        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {
            uint sb = g * 2u + sub_off;
            uint col = base + sb * 32u + j;
            float xv0 = x0[col], xv1 = x0[col + 16u];

            uint lsg0 = ((slg0 >> (4u * sb)) & 0x0Fu) | (((shg0 >> (2u * sb)) & 3u) << 4);
            uint lsu0 = ((slu0 >> (4u * sb)) & 0x0Fu) | (((shu0 >> (2u * sb)) & 3u) << 4);
            float dlg0 = dg0 * float(int(lsg0) - 32), dlu0 = du0 * float(int(lsu0) - 32);
            uchar qg0 = gb0[8u + sb * 16u + j], qu0 = ub0[8u + sb * 16u + j];
            g0 += dlg0 * (float(KVALUES_IQ4NL[qg0 & 0x0Fu]) * xv0 + float(KVALUES_IQ4NL[qg0 >> 4]) * xv1);
            u0 += dlu0 * (float(KVALUES_IQ4NL[qu0 & 0x0Fu]) * xv0 + float(KVALUES_IQ4NL[qu0 >> 4]) * xv1);

            uint lsg1 = ((slg1 >> (4u * sb)) & 0x0Fu) | (((shg1 >> (2u * sb)) & 3u) << 4);
            uint lsu1 = ((slu1 >> (4u * sb)) & 0x0Fu) | (((shu1 >> (2u * sb)) & 3u) << 4);
            float dlg1 = dg1 * float(int(lsg1) - 32), dlu1 = du1 * float(int(lsu1) - 32);
            uchar qg1 = gb1[8u + sb * 16u + j], qu1 = ub1[8u + sb * 16u + j];
            g1 += dlg1 * (float(KVALUES_IQ4NL[qg1 & 0x0Fu]) * xv0 + float(KVALUES_IQ4NL[qg1 >> 4]) * xv1);
            u1 += dlu1 * (float(KVALUES_IQ4NL[qu1 & 0x0Fu]) * xv0 + float(KVALUES_IQ4NL[qu1 >> 4]) * xv1);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0u) {
        out[0] = silu_f(g0) * u0;
        if (has_r1) out[1] = silu_f(g1) * u1;
    }
}

kernel void moe_gate_up_grouped_iq4xs(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const MoETile* tiles [[buffer(3)]],
    device float* H_out [[buffer(4)]], // [B * 8, 512]
    constant MoEParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tg_id.x * 4u + sg_id) * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;

    MoETile tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 136ul;
    ulong exp_bytes = ulong(p.N) * row_bytes;
    device const uchar* gp0 = W_gate + ulong(eid) * exp_bytes + ulong(row0) * row_bytes;
    device const uchar* up0 = W_up   + ulong(eid) * exp_bytes + ulong(row0) * row_bytes;
    device const uchar* gp1 = has_r1 ? (gp0 + row_bytes) : gp0;
    device const uchar* up1 = has_r1 ? (up0 + row_bytes) : up0;

    uint sub_off = lane >> 4, j = lane & 15u;

    if (cnt == 1u) {
        device const float* x0 = X + (tile.bk[0] >> 3) * p.K;
        moe_iq4xs_gu_single_row_pair(gp0, up0, gp1, up1, x0, H_out + (tile.bk[0] * p.N + row0),
                                     n_blocks, has_r1, lane);
        return;
    }

    device const float* x0 = X + (tile.bk[0] >> 3) * p.K;
    device const float* x1 = X + (tile.bk[1] >> 3) * p.K;
    device const float* x2 = X + (tile.bk[2] >> 3) * p.K;
    device const float* x3 = X + (tile.bk[3] >> 3) * p.K;

    for (uint r = 0; r < 2u; ++r) {
        if (r == 1u && !has_r1) break;
        device const uchar* gp = (r == 0u) ? gp0 : gp1;
        device const uchar* up = (r == 0u) ? up0 : up1;
        float g0 = 0, g1 = 0, g2 = 0, g3 = 0;
        float u0 = 0, u1 = 0, u2 = 0, u3 = 0;

        for (uint ib = 0; ib < n_blocks; ++ib) {
            device const uchar* gb = gp + ib * 136u;
            device const uchar* ub = up + ib * 136u;
            float dg = read_f16_aligned(gb), du = read_f16_aligned(ub);
            ushort shg = *(device const ushort*)(gb + 2);
            ushort shu = *(device const ushort*)(ub + 2);
            uint slg = *(device const uint*)(gb + 4);
            uint slu = *(device const uint*)(ub + 4);
            uint base = ib << 8;

            #pragma unroll
            for (uint g = 0; g < 4u; ++g) {
                uint sb = g * 2u + sub_off;
                uint lsg = ((slg >> (4u * sb)) & 0x0Fu) | (((shg >> (2u * sb)) & 3u) << 4);
                uint lsu = ((slu >> (4u * sb)) & 0x0Fu) | (((shu >> (2u * sb)) & 3u) << 4);
                float dlg = dg * float(int(lsg) - 32), dlu = du * float(int(lsu) - 32);
                uchar qg = gb[8u + sb * 16u + j], qu = ub[8u + sb * 16u + j];
                float wg0 = dlg * float(KVALUES_IQ4NL[qg & 0x0Fu]), wg1 = dlg * float(KVALUES_IQ4NL[qg >> 4]);
                float wu0 = dlu * float(KVALUES_IQ4NL[qu & 0x0Fu]), wu1 = dlu * float(KVALUES_IQ4NL[qu >> 4]);
                uint col = base + sb * 32u + j;

                float xv0 = x0[col], xv1 = x0[col + 16u];
                g0 += wg0 * xv0 + wg1 * xv1; u0 += wu0 * xv0 + wu1 * xv1;
                xv0 = x1[col]; xv1 = x1[col + 16u];
                g1 += wg0 * xv0 + wg1 * xv1; u1 += wu0 * xv0 + wu1 * xv1;
                if (cnt > 2u) {
                    xv0 = x2[col]; xv1 = x2[col + 16u];
                    g2 += wg0 * xv0 + wg1 * xv1; u2 += wu0 * xv0 + wu1 * xv1;
                    if (cnt > 3u) {
                        xv0 = x3[col]; xv1 = x3[col + 16u];
                        g3 += wg0 * xv0 + wg1 * xv1; u3 += wu0 * xv0 + wu1 * xv1;
                    }
                }
            }
        }
        uint row = row0 + r;
        g0 = simd_sum(g0); u0 = simd_sum(u0);
        g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0u) {
            H_out[tile.bk[0] * p.N + row] = silu_f(g0) * u0;
            H_out[tile.bk[1] * p.N + row] = silu_f(g1) * u1;
        }
        if (cnt > 2u) {
            g2 = simd_sum(g2); u2 = simd_sum(u2);
            if (lane == 0u) H_out[tile.bk[2] * p.N + row] = silu_f(g2) * u2;
            if (cnt > 3u) {
                g3 = simd_sum(g3); u3 = simd_sum(u3);
                if (lane == 0u) H_out[tile.bk[3] * p.N + row] = silu_f(g3) * u3;
            }
        }
    }
}

// GROUPED MoE Down (Q4_K) — 2 rows/SIMD with specialized cnt==1 fast path.
// Writes partial outputs to H_down[bk, 2048] (zero atomics!)
kernel void moe_down_grouped_q4k(
    device const uchar* W_down [[buffer(0)]],
    device const float* H_in [[buffer(1)]],   // [B * 8, 512]
    device const MoETile* tiles [[buffer(2)]],
    device float* Y_part [[buffer(3)]],       // [B * 8, 2048]
    constant MoEParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tg_id.x * 4u + sg_id) * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;

    MoETile tile = tiles[tg_id.y];
    uint eid = tile.eid;
    uint cnt = tile.cnt;
    uint n_blocks = p.K >> 8; // 2
    ulong row_bytes = ulong(n_blocks) * 144ul;
    ulong exp_bytes = ulong(p.N) * row_bytes;
    device const uchar* rp0 = W_down + ulong(eid) * exp_bytes + ulong(row0) * row_bytes;
    device const uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;

    if (cnt == 1u) {
        device const float* h0 = H_in + tile.bk[0] * p.K;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint ib = 0; ib < n_blocks; ++ib) {
            device const uchar* blk0 = rp0 + ib * 144u;
            device const uchar* blk1 = rp1 + ib * 144u;
            half2 dm0 = *(device const half2*)blk0;
            half2 dm1 = *(device const half2*)blk1;
            float d0 = float(dm0.x), dmin0 = float(dm0.y);
            float d1 = float(dm1.x), dmin1 = float(dm1.y);
            uchar sc0[8], mn0[8], sc1[8], mn1[8];
            unpack_k4_scales(blk0 + 4, sc0, mn0);
            unpack_k4_scales(blk1 + 4, sc1, mn1);
            device const uchar* qs0 = blk0 + 16;
            device const uchar* qs1 = blk1 + 16;
            uint base = ib << 8;

            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                uint col = base + c * 64u + lane;
                float hv0 = h0[col], hv1 = h0[col + 32u];
                uchar q0 = qs0[c * 32u + lane];
                uchar q1 = qs1[c * 32u + lane];
                a0 += (d0 * float(sc0[c * 2u])     * float(q0 & 0x0Fu) - dmin0 * float(mn0[c * 2u]))     * hv0
                    + (d0 * float(sc0[c * 2u + 1]) * float(q0 >> 4)    - dmin0 * float(mn0[c * 2u + 1])) * hv1;
                a1 += (d1 * float(sc1[c * 2u])     * float(q1 & 0x0Fu) - dmin1 * float(mn1[c * 2u]))     * hv0
                    + (d1 * float(sc1[c * 2u + 1]) * float(q1 >> 4)    - dmin1 * float(mn1[c * 2u + 1])) * hv1;
            }
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        if (lane == 0u) {
            Y_part[tile.bk[0] * p.N + row0] = a0;
            if (has_r1) Y_part[tile.bk[0] * p.N + row0 + 1u] = a1;
        }
        return;
    }

    device const float* h0 = H_in + tile.bk[0] * p.K;
    device const float* h1 = H_in + tile.bk[1] * p.K;
    device const float* h2 = H_in + tile.bk[2] * p.K;
    device const float* h3 = H_in + tile.bk[3] * p.K;

    for (uint r = 0; r < 2u; ++r) {
        if (r == 1u && !has_r1) break;
        device const uchar* rp = (r == 0u) ? rp0 : rp1;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (uint ib = 0; ib < n_blocks; ++ib) {
            device const uchar* blk = rp + ib * 144u;
            half2 dm = *(device const half2*)blk;
            float d = float(dm.x), dmin = float(dm.y);
            uchar sc[8], mn[8];
            unpack_k4_scales(blk + 4, sc, mn);
            device const uchar* qs = blk + 16;
            uint base = ib << 8;

            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                uchar q = qs[c * 32u + lane];
                float w1 = d * float(sc[c * 2u])     * float(q & 0x0Fu) - dmin * float(mn[c * 2u]);
                float w2 = d * float(sc[c * 2u + 1]) * float(q >> 4)    - dmin * float(mn[c * 2u + 1]);
                uint col = base + c * 64u + lane;

                a0 += w1 * h0[col] + w2 * h0[col + 32u];
                a1 += w1 * h1[col] + w2 * h1[col + 32u];
                if (cnt > 2u) {
                    a2 += w1 * h2[col] + w2 * h2[col + 32u];
                    if (cnt > 3u) a3 += w1 * h3[col] + w2 * h3[col + 32u];
                }
            }
        }
        uint row = row0 + r;
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        if (lane == 0u) {
            Y_part[tile.bk[0] * p.N + row] = a0;
            Y_part[tile.bk[1] * p.N + row] = a1;
        }
        if (cnt > 2u) {
            a2 = simd_sum(a2);
            if (lane == 0u) Y_part[tile.bk[2] * p.N + row] = a2;
            if (cnt > 3u) {
                a3 = simd_sum(a3);
                if (lane == 0u) Y_part[tile.bk[3] * p.N + row] = a3;
            }
        }
    }
}

// Weighted reduction of Y_part[B, 8, 2048] + gated shared expert -> Y_out[B, 2048] (float4)
// Grid: (2048 / 4 / 64 = 8, B, 1), TG: (64, 1, 1)
kernel void moe_reduce_8_shexp_f4(
    device const float* Y_part [[buffer(0)]],
    device const float* top_w [[buffer(1)]],
    device const float* shexp_out [[buffer(2)]],
    device const float* shexp_gate [[buffer(3)]],
    device float* Y_out [[buffer(4)]],
    constant uint& n_embd [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x * 4u, b = gid.y;
    if (i >= n_embd) return;
    float4 acc = sigmoid_f(shexp_gate[b]) * (*(device const float4*)(shexp_out + b * n_embd + i));
    for (uint k = 0; k < 8u; ++k) {
        acc += top_w[b * 8u + k] * (*(device const float4*)(Y_part + (b * 8u + k) * n_embd + i));
    }
    *(device float4*)(Y_out + b * n_embd + i) = acc;
}

// Fast B==1 MoE Gate+Up+SiLU (IQ4_XS) — zero bucketing overhead for single-token decode!
kernel void moe_gate_up_silu_iq4xs(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const uint* top_ids [[buffer(3)]],
    device float* H_out [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg_id, k = tg_id.y, b = tg_id.z;
    if (row >= p.N) return;
    uint eid = top_ids[b * p.top_k + k];
    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 136ul;
    ulong exp_bytes = ulong(p.N) * row_bytes;
    device const uchar* gp = W_gate + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
    device const uchar* up = W_up   + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
    device const float* x = X + b * p.K;

    uint sub_off = lane >> 4, j = lane & 15u;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint ib = 0; ib < n_blocks; ++ib) {
        device const uchar* gb = gp + ib * 136u;
        device const uchar* ub = up + ib * 136u;
        float dg = read_f16_aligned(gb), du = read_f16_aligned(ub);
        ushort shg = *(device const ushort*)(gb + 2), shu = *(device const ushort*)(ub + 2);
        uint slg = *(device const uint*)(gb + 4), slu = *(device const uint*)(ub + 4);
        uint base = ib << 8;
        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {
            uint sb = g * 2u + sub_off;
            uint lsg = ((slg >> (4u * sb)) & 0x0Fu) | (((shg >> (2u * sb)) & 3u) << 4);
            uint lsu = ((slu >> (4u * sb)) & 0x0Fu) | (((shu >> (2u * sb)) & 3u) << 4);
            float dlg = dg * float(int(lsg) - 32), dlu = du * float(int(lsu) - 32);
            uchar qg = gb[8u + sb * 16u + j], qu = ub[8u + sb * 16u + j];
            uint col = base + sb * 32u + j;
            float xv0 = x[col], xv1 = x[col + 16u];
            acc_g += dlg * (float(KVALUES_IQ4NL[qg & 0x0Fu]) * xv0 + float(KVALUES_IQ4NL[qg >> 4]) * xv1);
            acc_u += dlu * (float(KVALUES_IQ4NL[qu & 0x0Fu]) * xv0 + float(KVALUES_IQ4NL[qu >> 4]) * xv1);
        }
    }
    acc_g = simd_sum(acc_g); acc_u = simd_sum(acc_u);
    if (lane == 0u) H_out[(b * p.top_k + k) * p.N + row] = silu_f(acc_g) * acc_u;
}

kernel void moe_gate_up_silu_q5k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const uint* top_ids [[buffer(3)]],
    device float* H_out [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg_id, k = tg_id.y, b = tg_id.z;
    if (row >= p.N) return;
    uint eid = top_ids[b * p.top_k + k];
    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 176ul, exp_bytes = ulong(p.N) * row_bytes;
    device const uchar* gp = W_gate + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
    device const uchar* up = W_up   + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
    device const float* x = X + b * p.K;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint ib = 0; ib < n_blocks; ++ib) {
        device const uchar* gb = gp + ib * 176u, *ub = up + ib * 176u;
        half2 dmg = *(device const half2*)gb, dmu = *(device const half2*)ub;
        uchar scg[8], mng[8], scu[8], mnu[8];
        unpack_k4_scales(gb + 4, scg, mng);
        unpack_k4_scales(ub + 4, scu, mnu);
        uchar qhg = gb[16 + lane], qhu = ub[16 + lane];
        uint base = ib << 8;
        #pragma unroll
        for (uint c = 0; c < 4u; ++c) {
            uchar qg = gb[48 + c * 32u + lane], qu = ub[48 + c * 32u + lane];
            uint b1g = (qhg & (1u << (2u * c))) ? 16u : 0u, b2g = (qhg & (1u << (2u * c + 1u))) ? 16u : 0u;
            uint b1u = (qhu & (1u << (2u * c))) ? 16u : 0u, b2u = (qhu & (1u << (2u * c + 1u))) ? 16u : 0u;
            uint col = base + c * 64u + lane;
            float xv0 = x[col], xv1 = x[col + 32u];
            acc_g += (float(dmg.x) * float(scg[c * 2u])     * float((qg & 0x0Fu) + b1g) - float(dmg.y) * float(mng[c * 2u]))     * xv0
                   + (float(dmg.x) * float(scg[c * 2u + 1]) * float((qg >> 4) + b2g)    - float(dmg.y) * float(mng[c * 2u + 1])) * xv1;
            acc_u += (float(dmu.x) * float(scu[c * 2u])     * float((qu & 0x0Fu) + b1u) - float(dmu.y) * float(mnu[c * 2u]))     * xv0
                   + (float(dmu.x) * float(scu[c * 2u + 1]) * float((qu >> 4) + b2u)    - float(dmu.y) * float(mnu[c * 2u + 1])) * xv1;
        }
    }
    acc_g = simd_sum(acc_g); acc_u = simd_sum(acc_u);
    if (lane == 0u) H_out[(b * p.top_k + k) * p.N + row] = silu_f(acc_g) * acc_u;
}

kernel void moe_down_accum_q4k(
    device const uchar* W_down [[buffer(0)]],
    device const float* H_in [[buffer(1)]],
    device const uint* top_ids [[buffer(2)]],
    device const float* top_w [[buffer(3)]],
    device float* Y_out [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    device const float* shared_out [[buffer(6)]],
    device const float* shared_gate [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg_id, b = tg_id.y;
    if (row >= p.N) return;
    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 144ul, exp_bytes = ulong(p.N) * row_bytes;

    float total = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        uint eid = top_ids[b * p.top_k + k];
        float prob = top_w[b * p.top_k + k];
        device const uchar* row_ptr = W_down + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
        device const float* h = H_in + (b * p.top_k + k) * p.K;
        float acc = 0.0f;
        for (uint ib = 0; ib < n_blocks; ++ib) {
            device const uchar* blk = row_ptr + ib * 144u;
            half2 dm = *(device const half2*)blk;
            float d = float(dm.x), dmin = float(dm.y);
            uchar sc[8], mn[8];
            unpack_k4_scales(blk + 4, sc, mn);
            device const uchar* qs = blk + 16;
            uint base = ib << 8;
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                uchar q = qs[c * 32u + lane];
                uint col = base + c * 64u + lane;
                acc += (d * float(sc[c * 2u])     * float(q & 0x0Fu) - dmin * float(mn[c * 2u]))     * h[col]
                     + (d * float(sc[c * 2u + 1]) * float(q >> 4)    - dmin * float(mn[c * 2u + 1])) * h[col + 32u];
            }
        }
        total += prob * acc;
    }
    total = simd_sum(total);
    if (lane == 0u) Y_out[b * p.N + row] = total + sigmoid_f(shared_gate[b]) * shared_out[b * p.N + row];
}

kernel void moe_down_accum_q5k(
    device const uchar* W_down [[buffer(0)]],
    device const float* H_in [[buffer(1)]],
    device const uint* top_ids [[buffer(2)]],
    device const float* top_w [[buffer(3)]],
    device float* Y_out [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    device const float* shared_out [[buffer(6)]],
    device const float* shared_gate [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg_id, b = tg_id.y;
    if (row >= p.N) return;
    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 176ul, exp_bytes = ulong(p.N) * row_bytes;

    float total = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        uint eid = top_ids[b * p.top_k + k];
        float prob = top_w[b * p.top_k + k];
        device const uchar* row_ptr = W_down + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
        device const float* h = H_in + (b * p.top_k + k) * p.K;
        float acc = 0.0f;
        for (uint ib = 0; ib < n_blocks; ++ib) {
            device const uchar* blk = row_ptr + ib * 176u;
            half2 dm = *(device const half2*)blk;
            float d = float(dm.x), dmin = float(dm.y);
            uchar sc[8], mn[8];
            unpack_k4_scales(blk + 4, sc, mn);
            uchar qh = blk[16 + lane];
            uint base = ib << 8;
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                uchar q = blk[48 + c * 32u + lane];
                uint b1 = (qh & (1u << (2u * c))) ? 16u : 0u, b2 = (qh & (1u << (2u * c + 1u))) ? 16u : 0u;
                uint col = base + c * 64u + lane;
                acc += (d * float(sc[c * 2u])     * float((q & 0x0Fu) + b1) - dmin * float(mn[c * 2u]))     * h[col]
                     + (d * float(sc[c * 2u + 1]) * float((q >> 4) + b2)    - dmin * float(mn[c * 2u + 1])) * h[col + 32u];
            }
        }
        total += prob * acc;
    }
    total = simd_sum(total);
    if (lane == 0u) Y_out[b * p.N + row] = total + sigmoid_f(shared_gate[b]) * shared_out[b * p.N + row];
}

template <uint BlockBytes>
struct MoEKBlock {
    device const uchar* blk;
    float d, dmin;
    uchar scales[8], mins[8];

    MoEKBlock(device const uchar* block, bool valid = true) thread : blk(block) {
        if (!valid) return;
        if (BlockBytes == 210u) {
            d = read_f16_aligned(blk + 208u);
        } else {
            half2 dm = *(device const half2*)blk;
            d = float(dm.x);
            dmin = float(dm.y);
            unpack_k4_scales(blk + 4u, scales, mins);
        }
    }

    float weight(uint sub, uint lane) const {
        if (BlockBytes == 210u) {
            uint half_i = sub >> 2, qgrp = sub & 3u;
            uchar ql = blk[half_i * 64u + (qgrp & 1u) * 32u + lane];
            uchar qh = blk[128u + half_i * 32u + lane];
            int8_t scale = int8_t(blk[192u + sub * 2u + (lane >> 4)]);
            uint lo = (qgrp < 2u) ? (ql & 0x0Fu) : (ql >> 4);
            uint hi = (qh >> (2u * qgrp)) & 3u;
            return d * float(scale) * float(int(lo | (hi << 4)) - 32);
        }
        uchar ql = blk[(BlockBytes == 144u ? 16u : 48u) + (sub >> 1) * 32u + lane];
        uint q = (sub & 1u) ? (ql >> 4) : (ql & 0x0Fu);
        if (BlockBytes == 176u) q |= ((blk[16u + lane] >> sub) & 1u) << 4;
        return d * float(scales[sub]) * float(q) - dmin * float(mins[sub]);
    }
};

template <uint BlockBytes, bool TwoRows>
inline float2 moe_k_dot_rows(device const uchar* w0, device const uchar* w1,
                             device const float* x, uint n_blocks, uint lane)
{
    float2 acc(0.0f);
    for (uint ib = 0u; ib < n_blocks; ++ib) {
        MoEKBlock<BlockBytes> block0(w0 + ib * BlockBytes);
        MoEKBlock<BlockBytes> block1(w1 + ib * BlockBytes);
        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            float xv = x[(ib << 8) + (sub << 5) + lane];
            acc.x += block0.weight(sub, lane) * xv;
            if (TwoRows) acc.y += block1.weight(sub, lane) * xv;
        }
    }
    return acc;
}

template <uint BlockBytes>
struct MoEKVector {
    device const uchar* blk;
    float d, dmin;
    uint scale_lo, min_lo, scale_hi;

    MoEKVector(device const uchar* block) : blk(block) {
        if (BlockBytes == 210u) {
            d = read_f16_aligned(blk + 208u);
        } else {
            half2 dm = *(device const half2*)blk;
            d = float(dm.x);
            dmin = float(dm.y);
            scale_lo = *(device const uint*)(blk + 4u);
            min_lo = *(device const uint*)(blk + 8u);
            scale_hi = *(device const uint*)(blk + 12u);
        }
    }

    float2 factors(uint sub, uint col) const {
        if (BlockBytes == 210u) {
            return float2(d * float(int8_t(blk[192u + sub * 2u + (col >> 4)])), 0.0f);
        }
        uint shift = (sub & 3u) << 3;
        uint s = scale_lo >> shift, m = min_lo >> shift;
        if (sub >= 4u) {
            uint high = scale_hi >> shift;
            s = (high & 15u) | ((s >> 2) & 48u);
            m = ((high >> 4) & 15u) | ((m >> 2) & 48u);
        }
        return float2(d * float(s & 63u), dmin * float(m & 63u));
    }

    float4 weights(uint sub, uint col, float2 dm) const {
        if (BlockBytes == 210u) {
            uint half_i = sub >> 2, group = sub & 3u;
            device const uchar* lo = blk + half_i * 64u + (group & 1u) * 32u + col;
            device const uchar* hi = blk + 128u + half_i * 32u + col;
            uint4 ql = uint4(as_type<uchar4>(ushort2(*(device const ushort*)lo, *(device const ushort*)(lo + 2u))));
            uint4 qh = uint4(as_type<uchar4>(ushort2(*(device const ushort*)hi, *(device const ushort*)(hi + 2u))));
            uint4 q = ((ql >> ((group >> 1) * 4u)) & 15u) | (((qh >> (group * 2u)) & 3u) << 4);
            return dm.x * (float4(q) - 32.0f);
        }
        uint offset = BlockBytes == 144u ? 16u : 48u;
        uint4 q = uint4(*(device const uchar4*)(blk + offset + (sub >> 1) * 32u + col));
        q = (q >> ((sub & 1u) * 4u)) & 15u;
        if (BlockBytes == 176u) {
            uint4 high = uint4(*(device const uchar4*)(blk + 16u + col));
            q |= ((high >> sub) & 1u) << 4;
        }
        return dm.x * float4(q) - dm.y;
    }
    void weights_pair(uint sub0, uint col, float2 dm0, float2 dm1,
                      thread float4& w0, thread float4& w1) const {
        if (BlockBytes == 210u) {
            uint half_i = sub0 >> 2, g0 = sub0 & 3u, g1 = g0 + 2u;
            device const uchar* lo = blk + half_i * 64u + (g0 & 1u) * 32u + col;
            device const uchar* hi = blk + 128u + half_i * 32u + col;
            uint4 ql = uint4(as_type<uchar4>(ushort2(*(device const ushort*)lo, *(device const ushort*)(lo + 2u))));
            uint4 qh = uint4(as_type<uchar4>(ushort2(*(device const ushort*)hi, *(device const ushort*)(hi + 2u))));
            uint4 q0 = (ql & 15u) | (((qh >> (g0 * 2u)) & 3u) << 4);
            uint4 q1 = (ql >> 4)  | (((qh >> (g1 * 2u)) & 3u) << 4);
            w0 = dm0.x * (float4(q0) - 32.0f);
            w1 = dm1.x * (float4(q1) - 32.0f);
            return;
        }
        uint offset = BlockBytes == 144u ? 16u : 48u;
        uint4 ql = uint4(*(device const uchar4*)(blk + offset + (sub0 >> 1) * 32u + col));
        uint4 q0 = ql & 15u;
        uint4 q1 = ql >> 4;
        if (BlockBytes == 176u) {
            uint4 high = uint4(*(device const uchar4*)(blk + 16u + col));
            q0 |= ((high >> sub0) & 1u) << 4;
            q1 |= ((high >> (sub0 + 1u)) & 1u) << 4;
        }
        w0 = dm0.x * float4(q0) - dm0.y;
        w1 = dm1.x * float4(q1) - dm1.y;
    }
    void weights_pair_h(uint sub0, uint col, float2 dm0, float2 dm1,
                        thread half4& w0, thread half4& w1) const {
        if (BlockBytes == 210u) {
            uint half_i = sub0 >> 2, g0 = sub0 & 3u, g1 = g0 + 2u;
            device const uchar* lo = blk + half_i * 64u + (g0 & 1u) * 32u + col;
            device const uchar* hi = blk + 128u + half_i * 32u + col;
            uchar4 ql = as_type<uchar4>(ushort2(*(device const ushort*)lo, *(device const ushort*)(lo + 2u)));
            uchar4 qh = as_type<uchar4>(ushort2(*(device const ushort*)hi, *(device const ushort*)(hi + 2u)));
            short4 q0 = short4((ql & 15u) | (((qh >> (g0 * 2u)) & 3u) << 4)) - 32;
            short4 q1 = short4((ql >> 4)  | (((qh >> (g1 * 2u)) & 3u) << 4)) - 32;
            w0 = half4(q0) * half(dm0.x);
            w1 = half4(q1) * half(dm1.x);
            return;
        }
        uint offset = BlockBytes == 144u ? 16u : 48u;
        uchar4 ql = *(device const uchar4*)(blk + offset + (sub0 >> 1) * 32u + col);
        ushort4 q0 = ushort4(ql & 15u);
        ushort4 q1 = ushort4(ql >> 4);
        if (BlockBytes == 176u) {
            uchar4 high = *(device const uchar4*)(blk + 16u + col);
            q0 |= ushort4((high >> sub0) & 1u) << 4;
            q1 |= ushort4((high >> (sub0 + 1u)) & 1u) << 4;
        }
        w0 = half4(q0) * half(dm0.x) - half(dm0.y);
        w1 = half4(q1) * half(dm1.x) - half(dm1.y);
    }
};

template <uint BlockBytes>
inline float moe_k_down_half_simd(device const uchar* w, device const float* x,
                                  uint n_blocks, uint lane)
{
    uint sub0 = BlockBytes == 210u ? ((lane >> 3) << 2) + ((lane >> 2) & 1u)
                                  : (lane >> 2) << 1;
    uint sub1 = sub0 + (BlockBytes == 210u ? 2u : 1u);
    uint col = (lane & 3u) << 3;
    float acc = 0.0f;
    for (uint ib = 0u; ib < n_blocks; ++ib) {
        MoEKVector<BlockBytes> block(w + ib * BlockBytes);
        float2 dm0 = block.factors(sub0, col), dm1 = block.factors(sub1, col);
        device const float4* x0 = (device const float4*)(x + (ib << 8) + (sub0 << 5) + col);
        device const float4* x1 = (device const float4*)(x + (ib << 8) + (sub1 << 5) + col);
        float4 w0a, w1a, w0b, w1b;
        block.weights_pair(sub0, col, dm0, dm1, w0a, w1a);
        block.weights_pair(sub0, col + 4u, dm0, dm1, w0b, w1b);
        acc += dot(w0a, x0[0]) + dot(w0b, x0[1]) + dot(w1a, x1[0]) + dot(w1b, x1[1]);
    }
    #pragma unroll
    for (uint offset = 1u; offset < 16u; offset <<= 1) acc += simd_shuffle_xor(acc, offset);
    return acc;
}

template <uint BlockBytes>
inline float moe_k_gate_up_half_simd(device const uchar* w, device const uchar* u,
                                     device const float* x, uint n_blocks, uint lane)
{
    uint sub0 = BlockBytes == 210u ? ((lane >> 3) << 2) + ((lane >> 2) & 1u)
                                   : (lane >> 2) << 1;
    uint sub1 = sub0 + (BlockBytes == 210u ? 2u : 1u);
    uint col = (lane & 3u) << 3;
    float ag = 0.0f, au = 0.0f;
    for (uint ib = 0u; ib < n_blocks; ++ib) {
        MoEKVector<BlockBytes> bg(w + ib * BlockBytes);
        MoEKVector<BlockBytes> bu(u + ib * BlockBytes);
        float2 dg0 = bg.factors(sub0, col), dg1 = bg.factors(sub1, col);
        float2 du0 = bu.factors(sub0, col), du1 = bu.factors(sub1, col);
        device const float4* x0 = (device const float4*)(x + (ib << 8) + (sub0 << 5) + col);
        device const float4* x1 = (device const float4*)(x + (ib << 8) + (sub1 << 5) + col);
        float4 xv00 = x0[0], xv01 = x0[1], xv10 = x1[0], xv11 = x1[1];
        float4 w0a, w1a, w0b, w1b;
        bg.weights_pair(sub0, col, dg0, dg1, w0a, w1a);
        bg.weights_pair(sub0, col + 4u, dg0, dg1, w0b, w1b);
        ag += dot(w0a, xv00) + dot(w0b, xv01) + dot(w1a, xv10) + dot(w1b, xv11);
        bu.weights_pair(sub0, col, du0, du1, w0a, w1a);
        bu.weights_pair(sub0, col + 4u, du0, du1, w0b, w1b);
        au += dot(w0a, xv00) + dot(w0b, xv01) + dot(w1a, xv10) + dot(w1b, xv11);
    }
    #pragma unroll
    for (uint offset = 1u; offset < 16u; offset <<= 1) {
        ag += simd_shuffle_xor(ag, offset);
        au += simd_shuffle_xor(au, offset);
    }
    return silu_f(ag) * au;
}

template <uint BlockBytes, bool GateUp, uint Count>
inline void moe_k_vector_row(device const uchar* w, device const uchar* u,
                             device const float* X, uint4 bk, uint cnt, device float* out,
                             constant MoEParams& p, uint row, uint n_blocks, uint lane)
{
    device const float4* inputs[Count];
    #pragma unroll
    for (uint t = 0u; t < Count; ++t) {
        uint input_row = GateUp ? bk[t] >> 3 : bk[t];
        inputs[t] = (device const float4*)(X + ulong(input_row) * p.K);
    }
    float4 a(0.0f), up(0.0f);
    uint sub0 = BlockBytes == 210u ? ((lane >> 4) << 2) + ((lane >> 3) & 1u)
                                  : (lane >> 3) << 1;
    uint sub1 = sub0 + (BlockBytes == 210u ? 2u : 1u);
    uint col = (lane & 7u) << 2;
    for (uint ib = 0u; ib < n_blocks; ++ib) {
        MoEKVector<BlockBytes> block(w + ib * BlockBytes);
        MoEKVector<BlockBytes> upper(u + ib * BlockBytes);
        float4 w0, w1, u0 = float4(0.0f), u1 = float4(0.0f);
        block.weights_pair(sub0, col, block.factors(sub0, col), block.factors(sub1, col), w0, w1);
        if (GateUp) {
            upper.weights_pair(sub0, col, upper.factors(sub0, col), upper.factors(sub1, col), u0, u1);
        }
        uint i0 = (ib << 6) + (sub0 << 3) + (lane & 7u);
        uint i1 = (ib << 6) + (sub1 << 3) + (lane & 7u);
        #pragma unroll
        for (uint t = 0u; t < Count; ++t) {
            float4 x0 = inputs[t][i0], x1 = inputs[t][i1];
            a[t] += dot(w0, x0) + dot(w1, x1);
            if (GateUp) up[t] += dot(u0, x0) + dot(u1, x1);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < Count; ++t) {
        float v = simd_sum(a[t]);
        if (GateUp) v = silu_f(v) * simd_sum(up[t]);
        if (t < cnt && lane == 0u) out[ulong(bk[t]) * p.N + row] = v;
    }
}

template <uint BlockBytes, bool GateUp>
inline void moe_k_vector_rows(device const uchar* W, device const uchar* W_up,
                              device const float* X, uint4 bk, uint cnt, device float* out,
                              constant MoEParams& p, uint row0, uint rows, uint n_blocks, uint lane)
{
    ulong row_bytes = ulong(n_blocks) * BlockBytes;
    if (cnt == 1u) {
        uint input_row = GateUp ? (bk[0] >> 3) : bk[0];
        device const float* x = X + ulong(input_row) * p.K;
        uint row_end = min(p.N, row0 + rows);
        for (uint r = row0; r < row_end; r += 2u) {
            uint row = r + (lane >> 4);
            uint valid_row = min(row, row_end - 1u);
            float value = GateUp
                ? moe_k_gate_up_half_simd<BlockBytes>(W + ulong(valid_row) * row_bytes,
                                                      W_up + ulong(valid_row) * row_bytes,
                                                      x, n_blocks, lane & 15u)
                : moe_k_down_half_simd<BlockBytes>(W + ulong(valid_row) * row_bytes,
                                                   x, n_blocks, lane & 15u);
            if ((lane & 15u) == 0u && row < row_end) out[ulong(bk[0]) * p.N + row] = value;
        }
        return;
    }
    for (uint r = 0u; r < rows && row0 + r < p.N; ++r) {
        uint row = row0 + r;
        device const uchar* w = W + ulong(row) * row_bytes;
        device const uchar* up = GateUp ? W_up + ulong(row) * row_bytes : w;
        if (cnt == 1u) {
            moe_k_vector_row<BlockBytes, GateUp, 1u>(w, up, X, bk, cnt, out, p, row, n_blocks, lane);
        } else if (cnt == 2u) {
            moe_k_vector_row<BlockBytes, GateUp, 2u>(w, up, X, bk, cnt, out, p, row, n_blocks, lane);
        } else if (cnt == 3u) {
            moe_k_vector_row<BlockBytes, GateUp, 3u>(w, up, X, bk, cnt, out, p, row, n_blocks, lane);
        } else {
            moe_k_vector_row<BlockBytes, GateUp, 4u>(w, up, X, bk, cnt, out, p, row, n_blocks, lane);
        }
    }
}

template <uint BlockBytes, bool GateUp>
inline void moe_k_grouped(device const uchar* W, device const uchar* W_up,
                          device const float* X, MoETile tile, device float* out,
                          constant MoEParams& p, uint row0, uint lane)
{
    uint n_blocks = p.K >> 8;
    ulong expert_offset = ulong(tile.eid) * p.N * n_blocks * BlockBytes;
    uint4 bk(tile.bk[0], tile.bk[1], tile.bk[2], tile.bk[3]);
    moe_k_vector_rows<BlockBytes, GateUp>(W + expert_offset, W_up + expert_offset, X,
                                         bk, tile.cnt, out, p, row0, 2u, n_blocks, lane);
}

kernel void moe_gate_up_silu_q4k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const uint* top_ids [[buffer(3)]],
    device float* H_out [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg_id, k = tg_id.y, b = tg_id.z;
    if (row >= p.N) return;
    uint eid = top_ids[b * p.top_k + k];
    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 144ul, exp_bytes = ulong(p.N) * row_bytes;
    device const uchar* gp = W_gate + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
    device const uchar* up = W_up   + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
    device const float* x = X + b * p.K;

    moe_k_vector_row<144u, true, 1u>(gp, up, x, uint4(0u), 1u,
                                     H_out + ulong(b * p.top_k + k) * p.N, p, row, n_blocks, lane);
}

kernel void moe_gate_up_silu_q6k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const uint* top_ids [[buffer(3)]],
    device float* H_out [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg_id, k = tg_id.y, b = tg_id.z;
    if (row >= p.N) return;
    uint eid = top_ids[b * p.top_k + k];
    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 210ul, exp_bytes = ulong(p.N) * row_bytes;
    device const uchar* gp = W_gate + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
    device const uchar* up = W_up   + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
    device const float* x = X + b * p.K;

    moe_k_vector_row<210u, true, 1u>(gp, up, x, uint4(0u), 1u,
                                     H_out + ulong(b * p.top_k + k) * p.N, p, row, n_blocks, lane);
}

kernel void moe_down_accum_q6k(
    device const uchar* W_down [[buffer(0)]],
    device const float* H_in [[buffer(1)]],
    device const uint* top_ids [[buffer(2)]],
    device const float* top_w [[buffer(3)]],
    device float* Y_out [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    device const float* shared_out [[buffer(6)]],
    device const float* shared_gate [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg_id, b = tg_id.y;
    if (row >= p.N) return;
    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 210ul;
    float total = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint bk = b * p.top_k + k;
        device const uchar* w = W_down + (ulong(top_ids[bk]) * p.N + row) * row_bytes;
        device const float* h = H_in + ulong(bk) * p.K;
        float acc = moe_k_dot_rows<210u, false>(w, w, h, n_blocks, lane).x;
        total += top_w[bk] * acc;
    }
    total = simd_sum(total);
    if (lane == 0u) Y_out[b * p.N + row] = total + sigmoid_f(shared_gate[b]) * shared_out[b * p.N + row];
}

kernel void moe_gate_up_grouped_q4k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const MoETile* tiles [[buffer(3)]],
    device float* H_out [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    moe_k_grouped<144u, true>(W_gate, W_up, X, tiles[tg_id.y], H_out,
                             p, (tg_id.x * 4u + sg_id) * 2u, lane);
}

kernel void moe_gate_up_grouped_q5k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const MoETile* tiles [[buffer(3)]],
    device float* H_out [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    moe_k_grouped<176u, true>(W_gate, W_up, X, tiles[tg_id.y], H_out,
                             p, (tg_id.x * 4u + sg_id) * 2u, lane);
}

kernel void moe_gate_up_grouped_q6k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const MoETile* tiles [[buffer(3)]],
    device float* H_out [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    moe_k_grouped<210u, true>(W_gate, W_up, X, tiles[tg_id.y], H_out,
                             p, (tg_id.x * 4u + sg_id) * 2u, lane);
}

kernel void moe_down_grouped_q5k(
    device const uchar* W_down [[buffer(0)]],
    device const float* H_in [[buffer(1)]],
    device const MoETile* tiles [[buffer(2)]],
    device float* Y_part [[buffer(3)]],
    constant MoEParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    moe_k_grouped<176u, false>(W_down, W_down, H_in, tiles[tg_id.y], Y_part,
                              p, (tg_id.x * 4u + sg_id) * 2u, lane);
}

kernel void moe_down_grouped_q6k(
    device const uchar* W_down [[buffer(0)]],
    device const float* H_in [[buffer(1)]],
    device const MoETile* tiles [[buffer(2)]],
    device float* Y_part [[buffer(3)]],
    constant MoEParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    moe_k_grouped<210u, false>(W_down, W_down, H_in, tiles[tg_id.y], Y_part,
                              p, (tg_id.x * 4u + sg_id) * 2u, lane);
}

// FUSED & BATCHED Shared Expert Gate+Up+SiLU (Q8_0) — reads weights ONCE across BT tokens!
// Grid: (512 / 2 = 256, (B + BT - 1) / BT, 1), TG: (32, 2, 1)
kernel void shexp_gate_up_silu_q8_0(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* H_out [[buffer(3)]],
    constant MatMulParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 2u + sg_id;
    if (row >= p.N) return;
    uint b0 = tg_id.y * BT;
    uint nb_tok = min(BT, p.B - b0);

    uint n_blocks = p.K >> 5;
    ulong row_bytes = ulong(n_blocks) * 34ul;
    device const uchar* gp = W_gate + ulong(row) * row_bytes;
    device const uchar* up = W_up   + ulong(row) * row_bytes;
    uint b_off = lane >> 3, e_off = (lane & 7u) << 2;

    device const float* x0 = X + (b0 + 0u) * p.K;
    device const float* x1 = (BT > 1u) ? (X + (b0 + min(1u, nb_tok - 1u)) * p.K) : x0;
    device const float* x2 = (BT > 2u) ? (X + (b0 + min(2u, nb_tok - 1u)) * p.K) : x0;
    device const float* x3 = (BT > 3u) ? (X + (b0 + min(3u, nb_tok - 1u)) * p.K) : x0;
    device const float* x4 = (BT > 4u) ? (X + (b0 + min(4u, nb_tok - 1u)) * p.K) : x0;
    device const float* x5 = (BT > 5u) ? (X + (b0 + min(5u, nb_tok - 1u)) * p.K) : x0;
    device const float* x6 = (BT > 6u) ? (X + (b0 + min(6u, nb_tok - 1u)) * p.K) : x0;
    device const float* x7 = (BT > 7u) ? (X + (b0 + min(7u, nb_tok - 1u)) * p.K) : x0;

    float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0;
    float u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0, u5 = 0, u6 = 0, u7 = 0;

    for (uint ib = b_off; ib < n_blocks; ib += 4u) {
        device const uchar* gb = gp + ib * 34u;
        device const uchar* ub = up + ib * 34u;
        float4 wg = load_i8x4(gb + 2u + e_off) * read_f16_aligned(gb);
        float4 wu = load_i8x4(ub + 2u + e_off) * read_f16_aligned(ub);
        uint col = (ib << 5) + e_off;

        float4 xv = *(device const float4*)(x0 + col); g0 += dot(wg, xv); u0 += dot(wu, xv);
        if (BT > 1u) { xv = *(device const float4*)(x1 + col); g1 += dot(wg, xv); u1 += dot(wu, xv); }
        if (BT > 2u) { xv = *(device const float4*)(x2 + col); g2 += dot(wg, xv); u2 += dot(wu, xv); }
        if (BT > 3u) { xv = *(device const float4*)(x3 + col); g3 += dot(wg, xv); u3 += dot(wu, xv); }
        if (BT > 4u) { xv = *(device const float4*)(x4 + col); g4 += dot(wg, xv); u4 += dot(wu, xv); }
        if (BT > 5u) { xv = *(device const float4*)(x5 + col); g5 += dot(wg, xv); u5 += dot(wu, xv); }
        if (BT > 6u) { xv = *(device const float4*)(x6 + col); g6 += dot(wg, xv); u6 += dot(wu, xv); }
        if (BT > 7u) { xv = *(device const float4*)(x7 + col); g7 += dot(wg, xv); u7 += dot(wu, xv); }
    }
    #define SH_FIN(gv, uv, ti) do { \
        float gs = simd_sum(gv), us = simd_sum(uv); \
        if (lane == 0u) H_out[(b0 + ti) * p.N + row] = silu_f(gs) * us; \
    } while (0)

    SH_FIN(g0, u0, 0u);
    if (BT > 1u && nb_tok > 1u) SH_FIN(g1, u1, 1u);
    if (BT > 2u && nb_tok > 2u) SH_FIN(g2, u2, 2u);
    if (BT > 3u && nb_tok > 3u) SH_FIN(g3, u3, 3u);
    if (BT > 4u && nb_tok > 4u) SH_FIN(g4, u4, 4u);
    if (BT > 5u && nb_tok > 5u) SH_FIN(g5, u5, 5u);
    if (BT > 6u && nb_tok > 6u) SH_FIN(g6, u6, 6u);
    if (BT > 7u && nb_tok > 7u) SH_FIN(g7, u7, 7u);
    #undef SH_FIN
}

kernel void silu_mul_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) out[gid] = silu_f(gate[gid]) * up[gid];
}

// ============================================================================
// Layer-39 Pi-LoRA (rank-8 F16)
// ============================================================================
struct LoRAParams { uint K, N, rank, B; float scale; };

kernel void lora_a_f16(
    device const uchar* A_f16 [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* tmp [[buffer(2)]],
    constant LoRAParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint r = tg_id.x, b = tg_id.y;
    device const uchar* arow = A_f16 + ulong(r) * ulong(p.K) * 2ul;
    device const float* x = X + b * p.K;
    float sum = 0.0f;
    for (uint i = tid; i < p.K; i += 128u) sum += read_f16_aligned(arow + i * 2u) * x[i];
    sum = simd_sum(sum);
    threadgroup float sbuf[4];
    if (lane == 0u) sbuf[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum(lane < 4u ? sbuf[lane] : 0.0f);
        if (lane == 0u) tmp[b * p.rank + r] = tot * p.scale;
    }
}

kernel void lora_b_add_f16(
    device const uchar* B_f16 [[buffer(0)]],
    device const float* tmp [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant LoRAParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x, b = gid.y;
    if (n >= p.N) return;
    device const uchar* brow = B_f16 + ulong(n) * ulong(p.rank) * 2ul;
    float acc = 0.0f;
    for (uint r = 0; r < p.rank; ++r) acc += read_f16_aligned(brow + r * 2u) * tmp[b * p.rank + r];
    Y[b * p.N + n] += acc;
}

kernel void lora_b_add_q8_0(
    device const uchar* B_q8 [[buffer(0)]],
    device const float* tmp [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant LoRAParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x, b = gid.y;
    if (n >= p.N) return;
    uint n_blocks = p.rank >> 5;
    device const uchar* brow = B_q8 + ulong(n) * ulong(n_blocks) * 34ul;
    device const float* tp = tmp + ulong(b) * ulong(p.rank);
    float acc = 0.0f;
    for (uint ib = 0u; ib < n_blocks; ++ib) {
        device const uchar* blk = brow + ib * 34u;
        float d = read_f16_aligned(blk);
        float blk_sum = 0.0f;
        uint base = ib << 5;
        #pragma unroll
        for (uint j = 0u; j < 32u; j += 4u) {
            blk_sum += dot(load_i8x4(blk + 2u + j), *(device const float4*)(tp + base + j));
        }
        acc += d * blk_sum;
    }
    Y[ulong(b) * ulong(p.N) + n] += acc;
}

kernel void lora_b_add_f32(
    device const float* B_f32 [[buffer(0)]],
    device const float* tmp [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant LoRAParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x, b = gid.y;
    if (n >= p.N) return;
    device const float* brow = B_f32 + ulong(n) * ulong(p.rank);
    device const float* tp = tmp + ulong(b) * ulong(p.rank);
    float acc = 0.0f;
    for (uint r = 0u; r < p.rank; ++r) acc += brow[r] * tp[r];
    Y[ulong(b) * ulong(p.N) + n] += acc;
}

kernel void lora_b_add_bf16(
    device const uchar* B_bf16 [[buffer(0)]],
    device const float* tmp [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant LoRAParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x, b = gid.y;
    if (n >= p.N) return;
    device const uchar* brow = B_bf16 + ulong(n) * ulong(p.rank) * 2ul;
    device const float* tp = tmp + ulong(b) * ulong(p.rank);
    float acc = 0.0f;
    for (uint r = 0u; r < p.rank; ++r) acc += read_bf16_aligned(brow + r * 2u) * tp[r];
    Y[ulong(b) * ulong(p.N) + n] += acc;
}

// 3D MoE expert LoRA A (F16): A[n_expert, rank, K] * H_in[B * top_k, K] -> tmp[B * top_k, rank]
// Grid: (top_k, B, 1), TG: (128, 1, 1)
kernel void lora_moe_a_f16(
    device const uchar* A_f16 [[buffer(0)]],
    device const float* H_in [[buffer(1)]],
    device const uint* top_ids [[buffer(2)]],
    device float* tmp [[buffer(3)]],
    constant LoRAParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint k = tg_id.x, b = tg_id.y;
    uint bk = b * 8u + k;
    uint eid = top_ids[bk];
    device const float* h = H_in + ulong(bk) * ulong(p.K);
    ulong exp_stride = ulong(p.rank) * ulong(p.K) * 2ul;
    device const uchar* a_exp = A_f16 + ulong(eid) * exp_stride;
    threadgroup float sbuf[4];

    for (uint r = 0u; r < p.rank; ++r) {
        device const uchar* arow = a_exp + ulong(r) * ulong(p.K) * 2ul;
        float sum = 0.0f;
        for (uint i = tid; i < p.K; i += 128u) sum += read_f16_aligned(arow + i * 2u) * h[i];
        sum = simd_sum(sum);
        if (lane == 0u) sbuf[sg_id] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float tot = simd_sum(lane < 4u ? sbuf[lane] : 0.0f);
            if (lane == 0u) tmp[ulong(bk) * ulong(p.rank) + r] = tot * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 3D MoE expert LoRA B weighted add (F16): Y[b, n] += sum_k top_w[b,k] * dot(B[eid, n, :], tmp[b,k, :])
// Grid: ((N + 255) / 256, B, 1), TG: (256, 1, 1)
kernel void lora_moe_b_add_f16(
    device const uchar* B_f16 [[buffer(0)]],
    device const float* tmp [[buffer(1)]],
    device const uint* top_ids [[buffer(2)]],
    device const float* top_w [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant LoRAParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x, b = gid.y;
    if (n >= p.N) return;
    ulong exp_stride = ulong(p.N) * ulong(p.rank) * 2ul;
    float total = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        uint bk = b * 8u + k;
        uint eid = top_ids[bk];
        float w = top_w[bk];
        device const uchar* brow = B_f16 + ulong(eid) * exp_stride + ulong(n) * ulong(p.rank) * 2ul;
        device const float* tp = tmp + ulong(bk) * ulong(p.rank);
        float acc = 0.0f;
        for (uint r = 0u; r < p.rank; ++r) acc += read_f16_aligned(brow + r * 2u) * tp[r];
        total += w * acc;
    }
    Y[ulong(b) * ulong(p.N) + n] += total;
}

struct MTPFuseParams { uint n_embd, hc, qtype; float eps; };

// Fused MTP input prep: TG 0 dequantizes tok_embd[tok] + RMSNorm(enorm) -> eh_out[c, 0..n_embd-1];
// TG 1 RMSNorms all hc*n_embd streams of h_src with shared RMS -> eh_out[c, n_embd..2*n_embd-1].
// Grid: (2, 1, 1), TG: (256, 1, 1). Replaces 4 kernels + 3 barriers with 1 launch.
kernel void mtp_fuse_embed_norms(
    device const uchar* tok_embd [[buffer(0)]],
    device const int* tok_ptr [[buffer(1)]],
    device const float* h_src [[buffer(2)]],
    device const float* w_enorm [[buffer(3)]],
    device const float* w_hnorm [[buffer(4)]],
    device float* eh_out [[buffer(5)]],
    constant MTPFuseParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    const uint n_embd = p.n_embd;
    const uint hc = p.hc;
    threadgroup float sbuf[8];

    if (tg_id == 0u) {
        uint tok = uint(tok_ptr[0]);
        float ev[8];
        float ss = 0.0f;
        uint n_it = n_embd >> 8; // 8 for n_embd=2048
        for (uint it = 0u; it < n_it; ++it) {
            uint col = tid + it * 256u;
            float val = 0.0f;
            if (p.qtype == 13u) {
                uint n_blocks = n_embd >> 8, ib = col >> 8, r = col & 255u;
                device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_blocks) + ib) * 176ul;
                half2 dm = *(device const half2*)blk;
                uint c = r >> 6, in_c = r & 63u, is_hi = in_c >> 5, l = in_c & 31u;
                uchar sc[8], mn[8]; unpack_k4_scales(blk + 4, sc, mn);
                uchar qh = blk[16 + l], ql = blk[48 + c * 32u + l];
                uint q4 = is_hi ? (ql >> 4) : (ql & 0x0Fu);
                uint bit = (qh & (1u << (2u * c + is_hi))) ? 16u : 0u;
                val = float(dm.x) * float(sc[c * 2u + is_hi]) * float(q4 + bit) - float(dm.y) * float(mn[c * 2u + is_hi]);
            } else if (p.qtype == 12u) {
                uint n_blocks = n_embd >> 8, ib = col >> 8, r = col & 255u;
                device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_blocks) + ib) * 144ul;
                half2 dm = *(device const half2*)blk;
                uint c = r >> 6, in_c = r & 63u, is_hi = in_c >> 5, l = in_c & 31u;
                uchar sc[8], mn[8]; unpack_k4_scales(blk + 4, sc, mn);
                uchar ql = blk[16 + c * 32u + l];
                val = float(dm.x) * float(sc[c * 2u + is_hi]) * float(is_hi ? (ql >> 4) : (ql & 0x0Fu)) - float(dm.y) * float(mn[c * 2u + is_hi]);
            } else if (p.qtype == 14u) {
                uint n_blocks = n_embd >> 8, ib = col >> 8, r = col & 255u;
                device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_blocks) + ib) * 210ul;
                float d = read_f16_aligned(blk + 208);
                uint half_i = r >> 7, hr = r & 127u, qgrp = hr >> 5, l = hr & 31u;
                device const uchar* ql = blk + half_i * 64u;
                device const uchar* qh = blk + 128u + half_i * 32u;
                device const int8_t* sc = (device const int8_t*)(blk + 192u + half_i * 8u);
                uchar qlv = ql[l + ((qgrp & 1u) ? 32u : 0u)];
                uint lo4 = (qgrp < 2u) ? (qlv & 0x0Fu) : (qlv >> 4);
                uint hi2 = (qh[l] >> (2u * qgrp)) & 3u;
                val = d * float(sc[(l >> 4) + 2u * qgrp]) * float(int(lo4 | (hi2 << 4)) - 32);
            } else if (p.qtype == 8u) {
                uint n_blocks = n_embd >> 5, ib = col >> 5, l = col & 31u;
                device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_blocks) + ib) * 34ul;
                val = read_f16_aligned(blk) * float(int8_t(blk[2 + l]));
            } else if (p.qtype == 20u) {
                uint n_blocks = n_embd >> 5, ib = col >> 5, l = col & 31u;
                device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_blocks) + ib) * 18ul;
                uchar q = blk[2u + (l & 15u)];
                val = read_f16_aligned(blk) * float(KVALUES_IQ4NL[(l < 16u) ? (q & 0x0Fu) : (q >> 4)]);
            } else if (p.qtype == 30u) {
                val = read_bf16_aligned(tok_embd + (ulong(tok) * ulong(n_embd) + col) * 2ul);
            } else if (p.qtype == 1u) {
                val = read_f16_aligned(tok_embd + (ulong(tok) * ulong(n_embd) + col) * 2ul);
            } else {
                val = ((device const float*)tok_embd)[ulong(tok) * ulong(n_embd) + col];
            }
            ev[it] = val;
            ss += val * val;
        }
        ss = simd_sum(ss);
        if (lane == 0u) sbuf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float tot = simd_sum(lane < 8u ? sbuf[lane] : 0.0f);
            if (lane == 0u) sbuf[0] = rsqrt(tot / float(n_embd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sbuf[0];
        for (uint it = 0u; it < n_it; ++it) {
            uint col = tid + it * 256u;
            float out_v = ev[it] * inv * w_enorm[col];
            for (uint c = 0u; c < hc; ++c) eh_out[c * (2u * n_embd) + col] = out_v;
        }
    } else {
        uint hc_dim = hc * n_embd; // 8192
        float4 hv[8];
        float ss = 0.0f;
        uint n_it = hc_dim >> 10; // 8 for 8192 (256 threads * 4 floats = 1024/iter)
        for (uint it = 0u; it < n_it; ++it) {
            uint idx = tid * 4u + it * 1024u;
            float4 v = *(device const float4*)(h_src + idx);
            hv[it] = v;
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sbuf[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float tot = simd_sum(lane < 8u ? sbuf[lane] : 0.0f);
            if (lane == 0u) sbuf[0] = rsqrt(tot / float(hc_dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sbuf[0];
        for (uint it = 0u; it < n_it; ++it) {
            uint idx = tid * 4u + it * 1024u;
            uint c = idx / n_embd;
            uint col = idx - c * n_embd;
            *(device float4*)(eh_out + c * (2u * n_embd) + n_embd + col) =
                hv[it] * inv * (*(device const float4*)(w_hnorm + idx));
        }
    }
}

template <uint Parts, uint EmptyIndex>
static inline void argmax_part(
    device const float* row, device float* part_val, device uint* part_idx, device float* part_val2,
    uint n, uint part, uint out_pos, uint tid, uint lane, uint sg_id,
    threadgroup float* s_v1, threadgroup float* s_v2, threadgroup uint* s_i1)
{
    uint chunk = (n + Parts - 1u) / Parts;
    chunk = (chunk + 255u) & ~255u;
    uint start = part * chunk;
    uint end = min(start + chunk, n);

    float b1 = -INFINITY, b2 = -INFINITY;
    uint i1 = EmptyIndex;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > b1) { b2 = b1; b1 = v; i1 = i; }
        else if (v > b2) { b2 = v; }
    }
    float smx1 = simd_max(b1);
    uint sid1 = simd_min((b1 == smx1) ? i1 : 0xFFFFFFFFu);
    float smx2 = simd_max((i1 == sid1) ? b2 : b1);

    if (lane == 0u) { s_v1[sg_id] = smx1; s_i1[sg_id] = sid1; s_v2[sg_id] = smx2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v1 = (lane < 8u) ? s_v1[lane] : -INFINITY;
        uint ix1 = (lane < 8u) ? s_i1[lane] : 0xFFFFFFFFu;
        float v2 = (lane < 8u) ? s_v2[lane] : -INFINITY;
        float g1 = simd_max(v1);
        uint gi1 = simd_min((v1 == g1) ? ix1 : 0xFFFFFFFFu);
        float g2 = simd_max((ix1 == gi1) ? v2 : v1);
        if (lane == 0u) {
            part_val[out_pos] = g1;
            part_idx[out_pos] = gi1;
            part_val2[out_pos] = g2;
        }
    }
}

// Parallel 2-stage vocab argmax + exact top1-top2 margin: 64 TGs/row saturate all GPU cores.
// Stage 1: Grid (64, n_logits, 1), TG (256, 1, 1)
kernel void argmax_vocab_part(
    device const float* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device uint* part_idx [[buffer(2)]],
    device float* part_val2 [[buffer(3)]],
    constant uint& vocab_size [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_v1[8], s_v2[8];
    threadgroup uint s_i1[8];
    device const float* row = logits + ulong(tg_id.y) * ulong(vocab_size);
    argmax_part<64u, 0xFFFFFFFFu>(row, part_val, part_idx, part_val2, vocab_size, tg_id.x,
                                 tg_id.y * 64u + tg_id.x, tid, lane, sg_id, s_v1, s_v2, s_i1);
}

// Stage 2: Grid (n_logits, 1, 1), TG (64, 1, 1)
kernel void argmax_vocab_final(
    device const float* part_val [[buffer(0)]],
    device const uint* part_idx [[buffer(1)]],
    device const float* part_val2 [[buffer(2)]],
    device int* out_ids [[buffer(3)]],
    device float* out_margin [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint pos = b * 64u + tid;
    float v1 = part_val[pos];
    uint ix1 = part_idx[pos];
    float v2 = part_val2[pos];
    float smx1 = simd_max(v1);
    uint sid1 = simd_min((v1 == smx1) ? ix1 : 0xFFFFFFFFu);
    float smx2 = simd_max((ix1 == sid1) ? v2 : v1);
    threadgroup float s_v1[2], s_v2[2];
    threadgroup uint s_i1[2];
    if (lane == 0u) { s_v1[sg_id] = smx1; s_i1[sg_id] = sid1; s_v2[sg_id] = smx2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        bool pick1 = (s_v1[1] > s_v1[0]) || (s_v1[1] == s_v1[0] && s_i1[1] < s_i1[0]);
        float g1 = pick1 ? s_v1[1] : s_v1[0];
        uint wi = pick1 ? s_i1[1] : s_i1[0];
        float g2 = pick1 ? max(s_v2[1], s_v1[0]) : max(s_v2[0], s_v1[1]);
        out_ids[b] = int(wi);
        out_margin[b] = g1 - g2;
    }
}

kernel void argmax_vocab_final_mapped(
    device const float* part_val [[buffer(0)]],
    device const uint* part_idx [[buffer(1)]],
    device const float* part_val2 [[buffer(2)]],
    device int* out_ids [[buffer(3)]],
    device float* out_margin [[buffer(4)]],
    device const uint* row_ids [[buffer(5)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint pos = b * 64u + tid;
    float v1 = part_val[pos];
    uint ix1 = part_idx[pos];
    float v2 = part_val2[pos];
    float smx1 = simd_max(v1);
    uint sid1 = simd_min((v1 == smx1) ? ix1 : 0xFFFFFFFFu);
    float smx2 = simd_max((ix1 == sid1) ? v2 : v1);
    threadgroup float s_v1[2], s_v2[2];
    threadgroup uint s_i1[2];
    if (lane == 0u) { s_v1[sg_id] = smx1; s_i1[sg_id] = sid1; s_v2[sg_id] = smx2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        bool pick1 = (s_v1[1] > s_v1[0]) || (s_v1[1] == s_v1[0] && s_i1[1] < s_i1[0]);
        float g1 = pick1 ? s_v1[1] : s_v1[0];
        uint wi = pick1 ? s_i1[1] : s_i1[0];
        float g2 = pick1 ? max(s_v2[1], s_v1[0]) : max(s_v2[0], s_v1[1]);
        out_ids[b] = int(row_ids[wi]);
        out_margin[b] = g1 - g2;
    }
}

inline float dot_q6_k_indexed(
    device const uchar* W, device const float* X, uint row, uint K, uint lane)
{
    uint n_blocks = K >> 8;
    ulong row_bytes = ulong(n_blocks) * 210ul;
    device const uchar* rp = W + ulong(row) * row_bytes;
    uint is = lane >> 4;
    float acc = 0.0f;
    for (uint ib = 0u; ib < n_blocks; ++ib) {
        device const uchar* b0 = rp + ib * 210u;
        float d0 = read_f16_aligned(b0 + 208);
        uint base = ib << 8;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint col = base + half_i * 128u + lane;
            float xv0 = X[col], xv1 = X[col + 32u], xv2 = X[col + 64u], xv3 = X[col + 96u];
            device const uchar* ql = b0 + half_i * 64u;
            device const uchar* qh = b0 + 128u + half_i * 32u;
            device const int8_t* sc = (device const int8_t*)(b0 + 192u + half_i * 8u);
            uchar ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
            acc += d0 * (float(sc[is + 0]) * float(int((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32) * xv0
                       + float(sc[is + 2]) * float(int((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32) * xv1
                       + float(sc[is + 4]) * float(int((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32) * xv2
                       + float(sc[is + 6]) * float(int((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32) * xv3);
        }
    }
    return simd_sum(acc);
}

// FR-Spec indexed Q6_K LM-head matvec for extra prompt/special token IDs >= base_n during MTP draft.
kernel void matvec_q6_k_indexed(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device const uint* extra_ids [[buffer(2)]],
    device float* Y_extra [[buffer(3)]],
    constant MatMulParams& p [[buffer(4)]], // p.K = n_embd, p.N = n_extra
    uint tg_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    uint idx = tg_x * n_sg + sg_id;
    if (idx >= p.N) return;
    float acc = dot_q6_k_indexed(W, X, extra_ids[idx], p.K, lane);
    if (lane == 0u) Y_extra[idx] = acc * p.scale;
}

kernel void matmul_q6_k_indexed(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device const uint* extra_ids [[buffer(2)]],
    device float* Y_extra [[buffer(3)]],
    constant MatMulParams& p [[buffer(4)]], // p.K = n_embd, p.N = n_extra, p.B = S
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    uint idx = tg_id.x * n_sg + sg_id, slot = tg_id.y;
    if (idx >= p.N || slot >= p.B) return;
    float acc = dot_q6_k_indexed(W, X + ulong(slot) * p.K, extra_ids[idx], p.K, lane);
    if (lane == 0u) Y_extra[ulong(slot) * p.N + idx] = acc * p.scale;
}

// Parallel 2-stage FR-Spec draft argmax + exact top1-top2 logit margin (zero extra DRAM reads).
// Stage 1: Grid (16, 1, 1), TG (256, 1, 1)
kernel void argmax_draft_part(
    device const float* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device uint* part_idx [[buffer(2)]],
    device float* part_val2 [[buffer(3)]],
    constant uint& total_n [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_v1[8], s_v2[8];
    threadgroup uint s_i1[8];
    argmax_part<16u, 0u>(logits, part_val, part_idx, part_val2, total_n, tg_x, tg_x,
                         tid, lane, sg_id, s_v1, s_v2, s_i1);
}

// Stage 2: Grid (1, 1, 1), TG (32, 1, 1)
kernel void argmax_draft_final(
    device const float* part_val [[buffer(0)]],
    device const uint* part_idx [[buffer(1)]],
    device const float* part_val2 [[buffer(2)]],
    device const uint* extra_ids [[buffer(3)]],
    device int* out_id [[buffer(4)]],
    device float* out_margin [[buffer(5)]],
    constant uint& base_n [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]])
{
    float v1 = (lane < 16u) ? part_val[lane] : -INFINITY;
    uint ix1 = (lane < 16u) ? part_idx[lane] : 0xFFFFFFFFu;
    float v2 = (lane < 16u) ? part_val2[lane] : -INFINITY;
    float g1 = simd_max(v1);
    uint wi = simd_min((v1 == g1) ? ix1 : 0xFFFFFFFFu);
    float g2 = simd_max((ix1 == wi) ? v2 : v1);
    if (lane == 0u) {
        out_id[0] = int(wi < base_n ? wi : extra_ids[wi - base_n]);
        out_margin[0] = g1 - g2;
    }
}

// ============================================================================
// HIGH-THROUGHPUT PREFILL KERNELS (Apple Silicon simdgroup_matrix 8x8 MMA)
// Tile: BM=32 tokens x BN=64 output rows x BK=32 (4 SGs = 128 threads, ~8 KB TG mem)
// ============================================================================
constant uint SG_SA_STRIDE = 40u;
constant uint SG_SB_STRIDE = 40u;

static inline void sg_store_half4(threadgroup half* dst, float4 value)
{
    dst[0] = half(value.x);
    dst[1] = half(value.y);
    dst[2] = half(value.z);
    dst[3] = half(value.w);
}

template <uint BM>
static inline void sg_load_x(
    device const float* X, constant MatMulParams& p, uint m0, uint k0, uint tid, bool has_m1,
    threadgroup half (*sb)[SG_SB_STRIDE])
{
    const uint Cols = BM == 16u ? 4u : 8u;
    uint xm = tid / (32u / Cols);
    uint xc = (tid % (32u / Cols)) * Cols;
    if (m0 + xm < p.B) {
        device const float* xp = X + ulong(m0 + xm) * ulong(p.K) + ulong(k0 + xc);
        sg_store_half4(&sb[xm][xc], *(device const float4*)xp);
        if (BM != 16u) sg_store_half4(&sb[xm][xc + 4u], *(device const float4*)(xp + 4u));
    } else if (BM != 16u || xm < 8u || has_m1) {
        for (uint j = 0u; j < Cols; ++j) sb[xm][xc + j] = half(0.0h);
    }
}

template <uint BM, uint BN>
static inline void sg_mma_step(
    threadgroup half (*sa)[SG_SA_STRIDE], threadgroup half (*sb)[SG_SB_STRIDE],
    thread simdgroup_float8x8* acc0, thread simdgroup_float8x8* acc1, uint sg_id, bool has_m1)
{
    uint sg_m = BM == 16u ? 0u : (sg_id >> 1) * 16u;
    uint sg_n = BM == 16u ? sg_id * 8u : (sg_id & 1u) * (BN / 2u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_half8x8 ma0, ma1;
        simdgroup_load(ma0, &sb[sg_m][kk], SG_SB_STRIDE, ulong2(0, 0), false);
        if (BM == 16u) {
            simdgroup_half8x8 mb;
            simdgroup_load(mb, &sa[sg_n][kk], SG_SA_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0[0], ma0, mb, acc0[0]);
            if (has_m1) {
                simdgroup_load(ma1, &sb[8][kk], SG_SB_STRIDE, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc1[0], ma1, mb, acc1[0]);
            }
        } else {
            simdgroup_load(ma1, &sb[sg_m + 8u][kk], SG_SB_STRIDE, ulong2(0, 0), false);
            for (uint ni = 0u; ni < BN / 16u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &sa[sg_n + ni * 8u][kk], SG_SA_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0[ni], ma0, mb, acc0[ni]);
                simdgroup_multiply_accumulate(acc1[ni], ma1, mb, acc1[ni]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void sg_store_tile(
    simdgroup_float8x8 acc, threadgroup float* sc, device float* Y, constant MatMulParams& p,
    uint m, uint n, uint lane)
{
    uint gn = n + (lane & 7u);
    simdgroup_store(acc, sc, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (gn < p.N) {
        uint gm0 = m + (lane >> 3), gm1 = m + ((lane + 32u) >> 3);
        if (gm0 < p.B) Y[ulong(gm0) * ulong(p.N) + gn] = sc[lane] * p.scale;
        if (gm1 < p.B) Y[ulong(gm1) * ulong(p.N) + gn] = sc[lane + 32u] * p.scale;
    }
}

template <uint BM, uint BN>
static inline void sg_store_tiles(
    thread const simdgroup_float8x8* acc0, thread const simdgroup_float8x8* acc1,
    threadgroup float* sc, device float* Y, constant MatMulParams& p,
    uint m0, uint n0, uint lane, uint sg_id, bool has_m1)
{
    uint m = BM == 16u ? m0 : m0 + (sg_id >> 1) * 16u;
    uint n = n0 + (BM == 16u ? sg_id * 8u : (sg_id & 1u) * (BN / 2u));
    const uint TilesN = BM == 16u ? 1u : BN / 16u;
    for (uint ni = 0u; ni < TilesN; ++ni) {
        sg_store_tile(acc0[ni], sc, Y, p, m, n + ni * 8u, lane);
        if (BM != 16u || has_m1) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            sg_store_tile(acc1[ni], sc, Y, p, m + 8u, n + ni * 8u, lane);
        }
        if (BN == 64u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// KMode is the quant bit width, or 16 for BF16.
template <uint ECols, uint KMode>
static inline void sg_load_weights(
    device const uchar* blk, uint sub, uint e0, float d, float dmin,
    thread const uchar* s_sc, thread const uchar* s_mn, threadgroup half* dst)
{
    if (KMode == 8u) {
        device const uchar* qp = blk + 2u + e0;
        #pragma unroll
        for (uint j = 0u; j < ECols; j += 4u) {
            sg_store_half4(dst + j, load_i8x4(qp + j) * d);
        }
    } else if (KMode == 16u) {
        device const uchar* wp = blk + e0 * 2u;
        #pragma unroll
        for (uint j = 0u; j < ECols; j += 8u) {
            uint4 v = *(device const uint4*)(wp + j * 2u);
            dst[j + 0u] = half(as_type<float>((v.x & 0xFFFFu) << 16));
            dst[j + 1u] = half(as_type<float>(v.x & 0xFFFF0000u));
            dst[j + 2u] = half(as_type<float>((v.y & 0xFFFFu) << 16));
            dst[j + 3u] = half(as_type<float>(v.y & 0xFFFF0000u));
            dst[j + 4u] = half(as_type<float>((v.z & 0xFFFFu) << 16));
            dst[j + 5u] = half(as_type<float>(v.z & 0xFFFF0000u));
            dst[j + 6u] = half(as_type<float>((v.w & 0xFFFFu) << 16));
            dst[j + 7u] = half(as_type<float>(v.w & 0xFFFF0000u));
        }
    } else if (KMode == 6u) {
        uint half_i = sub >> 2;
        uint qgrp = sub & 3u;
        device const uchar* qlp = blk + half_i * 64u + ((qgrp & 1u) ? 32u : 0u) + e0;
        device const uchar* qhp = blk + 128u + half_i * 32u + e0;
        int8_t scv = ((device const int8_t*)(blk + 192u + half_i * 8u))[(e0 >> 4) + 2u * qgrp];
        float ds = d * float(scv);
        uint sh = 2u * qgrp;
        bool hi_nib = (qgrp >= 2u);
        #pragma unroll
        for (uint j = 0u; j < ECols; ++j) {
            uchar ql = qlp[j];
            uint lo4 = hi_nib ? (ql >> 4) : (ql & 0x0Fu);
            uint hi2 = (qhp[j] >> sh) & 3u;
            dst[j] = half(ds * float(int(lo4 | (hi2 << 4)) - 32));
        }
    } else {
        uint c = sub >> 1, is_hi = sub & 1u;
        uint hmask = 1u << sub;
        float ds = d * float(s_sc[sub]);
        float ms = dmin * float(s_mn[sub]);
        device const uchar* qhp = blk + 16u + e0;
        device const uchar* qp = blk + (KMode == 5u ? 48u : 16u) + c * 32u + e0;
        #pragma unroll
        for (uint j = 0u; j < ECols; ++j) {
            uchar q = qp[j];
            uint qv = is_hi ? (q >> 4) : (q & 0x0Fu);
            if (KMode == 5u) qv += (qhp[j] & hmask) ? 16u : 0u;
            dst[j] = half(ds * float(qv) - ms);
        }
    }
}

template <uint BM, uint BN, uint ECols, uint KMode>
static inline void sg_gemm(
    device const uchar* W, device const float* X, device float* Y, constant MatMulParams& p,
    uint2 tg_id, uint tid, uint lane, uint sg_id,
    threadgroup half (*sa)[SG_SA_STRIDE], threadgroup half (*sb)[SG_SB_STRIDE], threadgroup float (*sc)[64])
{
    // L2-swizzled 4-row M-band: groups up to 4 M-tiles per N-column so M-tiles share W rows in L2/SLC.
    uint gx = (p.N + BN - 1u) / BN;
    uint gy = (p.B + BM - 1u) / BM;
    uint band_y0 = tg_id.y & ~3u;
    uint band_h  = min(4u, gy - band_y0);
    uint in_band = (tg_id.y - band_y0) * gx + tg_id.x;
    uint n0 = (in_band / band_h) * BN;
    uint m0 = (band_y0 + (in_band % band_h)) * BM;
    bool has_m1 = (m0 + 8u < p.B);
    const uint TilesN = BM == 16u ? 1u : BN / 16u;
    simdgroup_float8x8 acc0[TilesN], acc1[TilesN];
    for (uint ni = 0u; ni < TilesN; ++ni) {
        acc0[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint wrow = tid / (32u / ECols), e0 = (tid % (32u / ECols)) * ECols;
    uint grow = n0 + wrow;
    bool valid_row = (grow < p.N);
    const uint BlockK = KMode <= 6u ? 256u : 32u;
    const uint BlockBytes = KMode == 4u ? 144u : KMode == 5u ? 176u : KMode == 6u ? 210u : KMode == 8u ? 34u : 64u;
    uint n_blocks = p.K / BlockK;
    if (KMode == 16u) n_blocks += uint((p.K & 31u) != 0u);
    ulong row_bytes = KMode == 16u ? ulong(p.K) * 2ul : ulong(n_blocks) * BlockBytes;
    device const uchar* rp = valid_row ? W + ulong(grow) * row_bytes : nullptr;

    for (uint ib = 0u; ib < n_blocks; ++ib) {
        device const uchar* blk = valid_row ? rp + ib * BlockBytes : nullptr;
        float d = 0.0f, dmin = 0.0f;
        uchar s_sc[8], s_mn[8];
        if (KMode <= 6u && valid_row) {
            if (KMode == 6u) {
                d = read_f16_aligned(blk + 208u);
            } else {
                half2 dm = *(device const half2*)blk;
                d = float(dm.x);
                dmin = float(dm.y);
                unpack_k4_scales(blk + 4u, s_sc, s_mn);
            }
        }
        for (uint sub = 0u; sub < BlockK / 32u; ++sub) {
            sg_load_x<BM>(X, p, m0, ib * BlockK + sub * 32u, tid, has_m1, sb);
            if (valid_row) {
                if (KMode == 8u) d = read_f16_aligned(blk);
                sg_load_weights<ECols, KMode>(blk, sub, e0, d, dmin, s_sc, s_mn, &sa[wrow][e0]);
            } else {
                for (uint j = 0u; j < ECols; ++j) sa[wrow][e0 + j] = half(0.0h);
            }
            sg_mma_step<BM, BN>(sa, sb, acc0, acc1, sg_id, has_m1);
        }
    }
    sg_store_tiles<BM, BN>(acc0, acc1, sc[sg_id], Y, p, m0, n0, lane, sg_id, has_m1);
}

template <uint BN, uint ECols>
static inline void sg_gemm_f32(
    device const float* W, device const float* X, device float* Y, constant MatMulParams& p,
    uint2 tg_id, uint tid, uint lane, uint sg_id,
    threadgroup half (*sa)[SG_SA_STRIDE], threadgroup half (*sb)[SG_SB_STRIDE], threadgroup float (*sc)[64])
{
    uint gx = (p.N + BN - 1u) / BN;
    uint gy = (p.B + 31u) / 32u;
    uint band_y0 = tg_id.y & ~3u;
    uint band_h  = min(4u, gy - band_y0);
    uint in_band = (tg_id.y - band_y0) * gx + tg_id.x;
    uint n0 = (in_band / band_h) * BN;
    uint m0 = (band_y0 + (in_band % band_h)) * 32u;
    simdgroup_float8x8 acc0[BN / 16u], acc1[BN / 16u];
    for (uint ni = 0u; ni < BN / 16u; ++ni) {
        acc0[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint wrow = tid / (32u / ECols), e0 = (tid % (32u / ECols)) * ECols;
    uint grow = n0 + wrow;
    bool valid_row = (grow < p.N);
    device const float* rp = valid_row ? W + ulong(grow) * ulong(p.K) : nullptr;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        sg_load_x<32u>(X, p, m0, k0, tid, true, sb);
        if (valid_row) {
            device const float* wp = rp + k0 + e0;
            #pragma unroll
            for (uint j = 0u; j < ECols; j += 4u) {
                sg_store_half4(&sa[wrow][e0 + j], *(device const float4*)(wp + j));
            }
        } else {
            for (uint j = 0u; j < ECols; ++j) sa[wrow][e0 + j] = half(0.0h);
        }
        sg_mma_step<32u, BN>(sa, sb, acc0, acc1, sg_id, true);
    }
    sg_store_tiles<32u, BN>(acc0, acc1, sc[sg_id], Y, p, m0, n0, lane, sg_id, true);
}

union SG64Smem {
    struct { half sa[64][72]; half sb[32][72]; } t;
    float sc[4][64];
};

// High-throughput BK=64 single-load half4 dequant GEMM (BM=32, BN=64, BK=64) for Q8_0, Q4_K, Q5_K.
// Halves TG barriers vs BK=32, loads Q4_K/Q5_K packed nibble bytes once via uchar4, and uses native half4 FMA.
template <uint KMode>
static inline void sg_gemm_bk64(
    device const uchar* W, device const float* X, device float* Y, constant MatMulParams& p,
    uint2 tg_id, uint tid, uint lane, uint sg_id, threadgroup SG64Smem& smem)
{

    uint gx = (p.N + 63u) / 64u;
    uint gy = (p.B + 31u) / 32u;
    uint band_y0 = tg_id.y & ~3u;
    uint band_h  = min(4u, gy - band_y0);
    uint in_band = (tg_id.y - band_y0) * gx + tg_id.x;
    uint n0 = (in_band / band_h) * 64u;
    uint m0 = (band_y0 + (in_band % band_h)) * 32u;

    simdgroup_float8x8 acc0[4], acc1[4];
    #pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        acc0[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint xm = tid >> 2;             // 0..31
    uint xc = (tid & 3u) << 4;      // 0, 16, 32, 48
    bool valid_m = (m0 + xm < p.B);
    device const float* x_row = valid_m ? (X + ulong(m0 + xm) * ulong(p.K)) : nullptr;

    uint wrow = tid >> 1;           // 0..63
    uint e0 = (tid & 1u) << 4;      // 0 or 16
    uint grow = n0 + wrow;
    bool valid_row = (grow < p.N);

    const uint BlockK = (KMode == 8u) ? 64u : 256u;
    const uint BlockBytes = (KMode == 4u) ? 144u : (KMode == 5u) ? 176u : 68u;
    uint n_blocks = p.K / BlockK;
    ulong row_bytes = ulong(n_blocks) * ulong(BlockBytes);
    device const uchar* rp = valid_row ? (W + ulong(grow) * row_bytes) : nullptr;

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 32u;

    for (uint ib = 0u; ib < n_blocks; ++ib) {
        device const uchar* blk = valid_row ? (rp + ulong(ib) * ulong(BlockBytes)) : nullptr;
        float d = 0.0f, dmin = 0.0f;
        uchar s_sc[8], s_mn[8];
        if (KMode != 8u && valid_row) {
            half2 dm = *(device const half2*)blk;
            d = float(dm.x);
            dmin = float(dm.y);
            unpack_k4_scales(blk + 4u, s_sc, s_mn);
        }
        const uint n_pairs = (KMode == 8u) ? 1u : 4u;
        for (uint c = 0u; c < n_pairs; ++c) {
            uint k0 = ib * BlockK + c * 64u;
            if (valid_m) {
                device const float4* xp = (device const float4*)(x_row + k0 + xc);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    *(threadgroup half4*)(&smem.t.sb[xm][xc + (j << 2)]) = half4(xp[j]);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    *(threadgroup half4*)(&smem.t.sb[xm][xc + (j << 2)]) = half4(0.0h);
                }
            }

            if (valid_row) {
                if (KMode == 8u) {
                    device const uchar* b0 = blk;
                    device const uchar* b1 = blk + 34u;
                    half d0 = half(read_f16_aligned(b0));
                    half d1 = half(read_f16_aligned(b1));
                    threadgroup half4* dst0 = (threadgroup half4*)(&smem.t.sa[wrow][e0]);
                    threadgroup half4* dst1 = (threadgroup half4*)(&smem.t.sa[wrow][32u + e0]);
                    if ((ulong(b0) & 3ul) == 0ul) {
                        device const uint* q0u = (device const uint*)(b0 + e0);
                        uint w0 = q0u[0], w1 = q0u[1], w2 = q0u[2], w3 = q0u[3], w4 = q0u[4];
                        dst0[0] = half4(as_type<char4>((w0 >> 16) | (w1 << 16))) * d0;
                        dst0[1] = half4(as_type<char4>((w1 >> 16) | (w2 << 16))) * d0;
                        dst0[2] = half4(as_type<char4>((w2 >> 16) | (w3 << 16))) * d0;
                        dst0[3] = half4(as_type<char4>((w3 >> 16) | (w4 << 16))) * d0;
                        device const uint* q1u = (device const uint*)(b0 + 36u + e0);
                        dst1[0] = half4(as_type<char4>(q1u[0])) * d1;
                        dst1[1] = half4(as_type<char4>(q1u[1])) * d1;
                        dst1[2] = half4(as_type<char4>(q1u[2])) * d1;
                        dst1[3] = half4(as_type<char4>(q1u[3])) * d1;
                    } else {
                        device const uchar* q0 = b0 + 2u + e0;
                        device const uchar* q1 = b1 + 2u + e0;
                        #pragma unroll
                        for (uint j = 0u; j < 16u; j += 4u) {
                            dst0[j >> 2] = load_i8x4_h(q0 + j) * d0;
                            dst1[j >> 2] = load_i8x4_h(q1 + j) * d1;
                        }
                    }
                } else if (KMode == 4u) {
                    half ds0 = half(d * float(s_sc[2u * c]));
                    half ms0 = half(dmin * float(s_mn[2u * c]));
                    half ds1 = half(d * float(s_sc[2u * c + 1u]));
                    half ms1 = half(dmin * float(s_mn[2u * c + 1u]));
                    device const uchar* qp = blk + 16u + c * 32u + e0;
                    #pragma unroll
                    for (uint j = 0u; j < 16u; j += 4u) {
                        uchar4 q = *(device const uchar4*)(qp + j);
                        *(threadgroup half4*)(&smem.t.sa[wrow][e0 + j])       = half4(q & 0x0Fu) * ds0 - ms0;
                        *(threadgroup half4*)(&smem.t.sa[wrow][32u + e0 + j]) = half4(q >> 4)    * ds1 - ms1;
                    }
                } else {
                    half ds0 = half(d * float(s_sc[2u * c]));
                    half ms0 = half(dmin * float(s_mn[2u * c]));
                    half ds1 = half(d * float(s_sc[2u * c + 1u]));
                    half ms1 = half(dmin * float(s_mn[2u * c + 1u]));
                    uchar m0b = uchar(1u << (2u * c));
                    uchar m1b = uchar(1u << (2u * c + 1u));
                    device const uchar* qhp = blk + 16u + e0;
                    device const uchar* qp  = blk + 48u + c * 32u + e0;
                    #pragma unroll
                    for (uint j = 0u; j < 16u; j += 4u) {
                        uchar4 q  = *(device const uchar4*)(qp + j);
                        uchar4 qh = *(device const uchar4*)(qhp + j);
                        ushort4 lo = ushort4(q & 0x0Fu) | select(ushort4(0u), ushort4(16u), (qh & m0b) != 0);
                        ushort4 hi = ushort4(q >> 4)    | select(ushort4(0u), ushort4(16u), (qh & m1b) != 0);
                        *(threadgroup half4*)(&smem.t.sa[wrow][e0 + j])       = half4(lo) * ds0 - ms0;
                        *(threadgroup half4*)(&smem.t.sa[wrow][32u + e0 + j]) = half4(hi) * ds1 - ms1;
                    }
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 16u; j += 4u) {
                    *(threadgroup half4*)(&smem.t.sa[wrow][e0 + j])       = half4(0.0h);
                    *(threadgroup half4*)(&smem.t.sa[wrow][32u + e0 + j]) = half4(0.0h);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 ma0, ma1;
                simdgroup_load(ma0, &smem.t.sb[sg_m][kk], 72, ulong2(0, 0), false);
                simdgroup_load(ma1, &smem.t.sb[sg_m + 8u][kk], 72, ulong2(0, 0), false);
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_half8x8 mb;
                    simdgroup_load(mb, &smem.t.sa[sg_n + ni * 8u][kk], 72, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0[ni], ma0, mb, acc0[ni]);
                    simdgroup_multiply_accumulate(acc1[ni], ma1, mb, acc1[ni]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    sg_store_tiles<32u, 64u>(acc0, acc1, smem.sc[sg_id], Y, p, m0, n0, lane, sg_id, true);
}

// Single-pass BK=128 Q6_K GEMM (BM=32, BN=64): reads ql/qh once per 128-elem half-block & cuts barriers 4x.
union SGQ6KSmem {
    struct { half sa[64][136]; half sb[32][136]; } t;
    float sc[4][64];
};

template<bool Indexed>
inline void gemm_sg_q6_k_impl(
    device const uchar* W,
    device const float* X,
    device float* Y,
    constant MatMulParams& p,
    device const uint* row_ids,
    uint2 tg_id, uint tid, uint lane, uint sg_id,
    threadgroup SGQ6KSmem& smem)
{
    uint gx = (p.N + 63u) / 64u;
    uint gy = (p.B + 31u) / 32u;
    uint band_y0 = tg_id.y & ~3u;
    uint band_h  = min(4u, gy - band_y0);
    uint in_band = (tg_id.y - band_y0) * gx + tg_id.x;
    uint n0 = (in_band / band_h) * 64u;
    uint m0 = (band_y0 + (in_band % band_h)) * 32u;

    simdgroup_float8x8 acc0[4], acc1[4];
    #pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        acc0[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint xm = tid >> 2;             // 0..31
    uint xc = (tid & 3u) << 5;      // 0, 32, 64, 96
    bool valid_m = (m0 + xm < p.B);
    device const float* x_row = valid_m ? (X + ulong(m0 + xm) * ulong(p.K)) : nullptr;

    uint wrow = tid >> 1;           // 0..63
    uint e0 = (tid & 1u) << 4;      // 0 or 16
    uint sc_hi = e0 >> 4;           // 0 or 1
    uint grow = n0 + wrow;
    bool valid_row = (grow < p.N);
    uint src_row = (Indexed && valid_row) ? row_ids[grow] : grow;
    uint n_blocks = p.K / 256u;
    device const uchar* rp = valid_row ? (W + ulong(src_row) * ulong(n_blocks) * 210ul) : nullptr;

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 32u;

    for (uint ib = 0u; ib < n_blocks; ++ib) {
        device const uchar* blk = valid_row ? (rp + ulong(ib) * 210ul) : nullptr;
        float d = valid_row ? read_f16_aligned(blk + 208u) : 0.0f;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint k0 = ib * 256u + (half_i << 7);
            if (valid_m) {
                device const float4* xp = (device const float4*)(x_row + k0 + xc);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    *(threadgroup half4*)(&smem.t.sb[xm][xc + (j << 2)]) = half4(xp[j]);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    *(threadgroup half4*)(&smem.t.sb[xm][xc + (j << 2)]) = half4(0.0h);
                }
            }

            if (valid_row) {
                device const uchar* ql0 = blk + half_i * 64u + e0;
                device const uchar* ql1 = blk + half_i * 64u + 32u + e0;
                device const uchar* qhp = blk + 128u + half_i * 32u + e0;
                device const int8_t* scp = (device const int8_t*)(blk + 192u + half_i * 8u);
                half s0 = half(d * float(scp[sc_hi + 0u]));
                half s1 = half(d * float(scp[sc_hi + 2u]));
                half s2 = half(d * float(scp[sc_hi + 4u]));
                half s3 = half(d * float(scp[sc_hi + 6u]));
                #pragma unroll
                for (uint j = 0u; j < 16u; j += 4u) {
                    uchar4 l0 = *(device const uchar4*)(ql0 + j);
                    uchar4 l1 = *(device const uchar4*)(ql1 + j);
                    uchar4 hi = *(device const uchar4*)(qhp + j);
                    short4 q0 = short4((l0 & 0x0Fu) | ((hi & 3u) << 4)) - 32;
                    short4 q1 = short4((l1 & 0x0Fu) | (((hi >> 2) & 3u) << 4)) - 32;
                    short4 q2 = short4((l0 >> 4)    | (((hi >> 4) & 3u) << 4)) - 32;
                    short4 q3 = short4((l1 >> 4)    | (((hi >> 6) & 3u) << 4)) - 32;
                    *(threadgroup half4*)(&smem.t.sa[wrow][e0 + j])       = half4(q0) * s0;
                    *(threadgroup half4*)(&smem.t.sa[wrow][32u + e0 + j]) = half4(q1) * s1;
                    *(threadgroup half4*)(&smem.t.sa[wrow][64u + e0 + j]) = half4(q2) * s2;
                    *(threadgroup half4*)(&smem.t.sa[wrow][96u + e0 + j]) = half4(q3) * s3;
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 16u; j += 4u) {
                    *(threadgroup half4*)(&smem.t.sa[wrow][e0 + j])       = half4(0.0h);
                    *(threadgroup half4*)(&smem.t.sa[wrow][32u + e0 + j]) = half4(0.0h);
                    *(threadgroup half4*)(&smem.t.sa[wrow][64u + e0 + j]) = half4(0.0h);
                    *(threadgroup half4*)(&smem.t.sa[wrow][96u + e0 + j]) = half4(0.0h);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 128u; kk += 8u) {
                simdgroup_half8x8 ma0, ma1;
                simdgroup_load(ma0, &smem.t.sb[sg_m][kk], 136, ulong2(0, 0), false);
                simdgroup_load(ma1, &smem.t.sb[sg_m + 8u][kk], 136, ulong2(0, 0), false);
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_half8x8 mb;
                    simdgroup_load(mb, &smem.t.sa[sg_n + ni * 8u][kk], 136, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0[ni], ma0, mb, acc0[ni]);
                    simdgroup_multiply_accumulate(acc1[ni], ma1, mb, acc1[ni]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    sg_store_tiles<32u, 64u>(acc0, acc1, smem.sc[sg_id], Y, p, m0, n0, lane, sg_id, true);
}

kernel void gemm_sg_q6_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SGQ6KSmem smem;
    gemm_sg_q6_k_impl<false>(W, X, Y, p, nullptr, tg_id, tid, lane, sg_id, smem);
}

kernel void gemm_sg_q6_k_rowidx(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    device const uint* row_ids [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SGQ6KSmem smem;
    gemm_sg_q6_k_impl<true>(W, X, Y, p, row_ids, tg_id, tid, lane, sg_id, smem);
}

kernel void gemm_sg_q8_0(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SG64Smem smem;
    sg_gemm_bk64<8u>(W, X, Y, p, tg_id, tid, lane, sg_id, smem);
}

kernel void gemm_sg_q4_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SG64Smem smem;
    sg_gemm_bk64<4u>(W, X, Y, p, tg_id, tid, lane, sg_id, smem);
}

kernel void gemm_sg_q5_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SG64Smem smem;
    sg_gemm_bk64<5u>(W, X, Y, p, tg_id, tid, lane, sg_id, smem);
}

kernel void gemm_sg_f32(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sa[64][SG_SA_STRIDE];
    threadgroup half sb[32][SG_SB_STRIDE];
    threadgroup float sc[4][64];
    sg_gemm_f32<64u, 16u>(W, X, Y, p, tg_id, tid, lane, sg_id, sa, sb, sc);
}

kernel void gemm_sg_bf16(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sa[64][SG_SA_STRIDE];
    threadgroup half sb[32][SG_SB_STRIDE];
    threadgroup float sc[4][64];
    sg_gemm<32u, 64u, 16u, 16u>(W, X, Y, p, tg_id, tid, lane, sg_id, sa, sb, sc);
}

// Narrow-N simdgroup_matrix GEMMs (BN=16, BM=32, BK=32) for N <= 512 (hc_down_inject, ssm_beta_alpha, moe_router, shexp)
// Grid: ((N + 15) / 16, (B + 31) / 32, 1), TG: (128, 1, 1) -> 4x more TGs on M3 Max 40 cores!
kernel void gemm_sg_q8_0_n16(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sa[16][SG_SA_STRIDE];
    threadgroup half sb[32][SG_SB_STRIDE];
    threadgroup float sc[4][64];
    sg_gemm<32u, 16u, 4u, 8u>(W, X, Y, p, tg_id, tid, lane, sg_id, sa, sb, sc);
}

kernel void gemm_sg_f32_n16(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sa[16][SG_SA_STRIDE];
    threadgroup half sb[32][SG_SB_STRIDE];
    threadgroup float sc[4][64];
    sg_gemm_f32<16u, 4u>(W, X, Y, p, tg_id, tid, lane, sg_id, sa, sb, sc);
}

// ============================================================================
// B=7..8 SPECIALIZED SIMDGROUP-MATRIX GEMMs (BM=8, BN=32, BK=64/128)
// Cuts TG barriers 2x (Q8_0) / 4x (Q6_K), decodes Q6_K 24B once per half-block,
// and writes full B=8 scale==1 tiles directly via simdgroup_store (zero sc scratch).
// Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1)
// ============================================================================
kernel void gemm_sg8_q8_0(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tg_id.x * 32u;
    threadgroup union {
        struct { half sa[32][72]; half sb[8][72]; } t;
        float sc[4][64];
    } smem;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wrow = tid >> 2;               // 0..31
    uint q4 = tid & 3u;                 // 0..3 -> blk_off in {0,1}, e0 in {0,16}
    uint blk_off = q4 >> 1;
    uint e0 = (q4 & 1u) << 4;
    uint wcol = blk_off * 32u + e0;
    uint grow = n0 + wrow;
    bool valid_row = (grow < p.N);

    uint n_blocks = p.K >> 5;
    ulong row_bytes = ulong(n_blocks) * 34ul;
    device const uchar* rp = valid_row ? (W + ulong(grow) * row_bytes) : nullptr;

    uint xm = tid >> 4;                 // 0..7
    uint xc = (tid & 15u) << 2;         // 0, 4, ..., 60
    bool valid_m = (xm < p.B);
    device const float* x_row = valid_m ? (X + ulong(xm) * ulong(p.K)) : nullptr;

    for (uint ib = 0u; ib < n_blocks; ib += 2u) {
        float4 xv = valid_m ? *(device const float4*)(x_row + (ib << 5) + xc) : float4(0.0f);
        *(threadgroup half4*)(&smem.t.sb[xm][xc]) = half4(xv);

        if (valid_row) {
            device const uchar* blk = rp + ulong(ib + blk_off) * 34ul;
            half d = half(read_f16_aligned(blk));
            device const uchar* qp = blk + 2u + e0;
            #pragma unroll
            for (uint j = 0u; j < 16u; j += 4u) {
                *(threadgroup half4*)(&smem.t.sa[wrow][wcol + j]) = load_i8x4_h(qp + j) * d;
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; j += 4u) {
                *(threadgroup half4*)(&smem.t.sa[wrow][wcol + j]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &smem.t.sb[0][kk], 72, ulong2(0, 0), false);
            simdgroup_load(mb, &smem.t.sa[sg_id * 8u][kk], 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint col0 = n0 + sg_id * 8u;
    if (p.B == 8u && col0 + 8u <= p.N && p.scale == 1.0f) {
        simdgroup_store(acc, Y + col0, p.N);
    } else {
        sg_store_tile(acc, smem.sc[sg_id], Y, p, 0u, col0, lane);
    }
}

// Fused B=7..8 SwiGLU (silu(W_gate @ X) * (W_up @ X)) for Q8_0 (SharedExp + DFlash2 MLP).
// Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1)
kernel void gemm_sg8_silu_mul_q8_0(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* H_out [[buffer(3)]],
    constant MatMulParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tg_id.x * 32u;
    threadgroup union {
        struct { half sb[8][72]; half sg[32][72]; half su[32][72]; } t;
        struct { float cg[4][64]; float cu[4][64]; } o;
    } smem;

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wrow = tid >> 2;
    uint q4 = tid & 3u;
    uint blk_off = q4 >> 1;
    uint e0 = (q4 & 1u) << 4;
    uint wcol = blk_off * 32u + e0;
    uint grow = n0 + wrow;
    bool valid_row = (grow < p.N);

    uint n_blocks = p.K >> 5;
    ulong row_bytes = ulong(n_blocks) * 34ul;
    device const uchar* gp = valid_row ? (W_gate + ulong(grow) * row_bytes) : nullptr;
    device const uchar* up = valid_row ? (W_up   + ulong(grow) * row_bytes) : nullptr;

    uint xm = tid >> 4;
    uint xc = (tid & 15u) << 2;
    bool valid_m = (xm < p.B);
    device const float* x_row = valid_m ? (X + ulong(xm) * ulong(p.K)) : nullptr;

    for (uint ib = 0u; ib < n_blocks; ib += 2u) {
        float4 xv = valid_m ? *(device const float4*)(x_row + (ib << 5) + xc) : float4(0.0f);
        *(threadgroup half4*)(&smem.t.sb[xm][xc]) = half4(xv);

        if (valid_row) {
            device const uchar* gb = gp + ulong(ib + blk_off) * 34ul;
            device const uchar* ub = up + ulong(ib + blk_off) * 34ul;
            half dg = half(read_f16_aligned(gb));
            half du = half(read_f16_aligned(ub));
            device const uchar* gq = gb + 2u + e0;
            device const uchar* uq = ub + 2u + e0;
            #pragma unroll
            for (uint j = 0u; j < 16u; j += 4u) {
                *(threadgroup half4*)(&smem.t.sg[wrow][wcol + j]) = load_i8x4_h(gq + j) * dg;
                *(threadgroup half4*)(&smem.t.su[wrow][wcol + j]) = load_i8x4_h(uq + j) * du;
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; j += 4u) {
                *(threadgroup half4*)(&smem.t.sg[wrow][wcol + j]) = half4(0.0h);
                *(threadgroup half4*)(&smem.t.su[wrow][wcol + j]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 ma, mbg, mbu;
            simdgroup_load(ma,  &smem.t.sb[0][kk], 72, ulong2(0, 0), false);
            simdgroup_load(mbg, &smem.t.sg[sg_id * 8u][kk], 72, ulong2(0, 0), true);
            simdgroup_load(mbu, &smem.t.su[sg_id * 8u][kk], 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g, ma, mbg, acc_g);
            simdgroup_multiply_accumulate(acc_u, ma, mbu, acc_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc_g, smem.o.cg[sg_id], 8);
    simdgroup_store(acc_u, smem.o.cu[sg_id], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint gn = n0 + sg_id * 8u + (lane & 7u);
    if (gn < p.N) {
        #pragma unroll
        for (uint i = lane; i < 64u; i += 32u) {
            uint gm = i >> 3;
            if (gm < p.B) {
                H_out[ulong(gm) * ulong(p.N) + gn] = silu_f(smem.o.cg[sg_id][i]) * smem.o.cu[sg_id][i];
            }
        }
    }
}

// Dedicated B=7..8 Q4_K dense GEMM (BM=8, BN=32, BK=64) with uchar4 single-pass unpack.
// Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1)
kernel void gemm_sg8_q4_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tg_id.x * 32u;
    threadgroup union {
        struct { half sa[32][72]; half sb[8][72]; } t;
        float sc[4][64];
    } smem;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wrow = tid >> 2;
    uint col0 = (tid & 3u) << 3;        // 0, 8, 16, 24
    uint grow = n0 + wrow;
    bool valid_row = (grow < p.N);

    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 144ul;
    device const uchar* rp = valid_row ? (W + ulong(grow) * row_bytes) : nullptr;

    uint xm = tid >> 4;
    uint xc = (tid & 15u) << 2;
    bool valid_m = (xm < p.B);
    device const float* x_row = valid_m ? (X + ulong(xm) * ulong(p.K)) : nullptr;

    for (uint ib = 0u; ib < n_blocks; ++ib) {
        MoEKVector<144u> block(valid_row ? (rp + ulong(ib) * 144ul) : W);
        #pragma unroll
        for (uint pair = 0u; pair < 4u; ++pair) {
            uint kbase = (ib << 8) + (pair << 6);
            float4 xv = valid_m ? *(device const float4*)(x_row + kbase + xc) : float4(0.0f);
            *(threadgroup half4*)(&smem.t.sb[xm][xc]) = half4(xv);

            if (valid_row) {
                uint sub0 = pair << 1;
                float2 dm0 = block.factors(sub0, col0), dm1 = block.factors(sub0 + 1u, col0);
                float4 w0, w1;
                block.weights_pair(sub0, col0, dm0, dm1, w0, w1);
                *(threadgroup half4*)(&smem.t.sa[wrow][col0])       = half4(w0);
                *(threadgroup half4*)(&smem.t.sa[wrow][col0 + 32u]) = half4(w1);
                block.weights_pair(sub0, col0 + 4u, dm0, dm1, w0, w1);
                *(threadgroup half4*)(&smem.t.sa[wrow][col0 + 4u])  = half4(w0);
                *(threadgroup half4*)(&smem.t.sa[wrow][col0 + 36u]) = half4(w1);
            } else {
                *(threadgroup half4*)(&smem.t.sa[wrow][col0])       = half4(0.0h);
                *(threadgroup half4*)(&smem.t.sa[wrow][col0 + 4u])  = half4(0.0h);
                *(threadgroup half4*)(&smem.t.sa[wrow][col0 + 32u]) = half4(0.0h);
                *(threadgroup half4*)(&smem.t.sa[wrow][col0 + 36u]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &smem.t.sb[0][kk], 72, ulong2(0, 0), false);
                simdgroup_load(mb, &smem.t.sa[sg_id * 8u][kk], 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint out_c0 = n0 + sg_id * 8u;
    if (p.B == 8u && out_c0 + 8u <= p.N && p.scale == 1.0f) {
        simdgroup_store(acc, Y + out_c0, p.N);
    } else {
        sg_store_tile(acc, smem.sc[sg_id], Y, p, 0u, out_c0, lane);
    }
}

// Fused B=7..8 SwiGLU (silu(W_gate @ X) * (W_up @ X)) for Q4_K (DFlash2 Q4_K MLP).
// Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1)
kernel void gemm_sg8_silu_mul_q4_k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* H_out [[buffer(3)]],
    constant MatMulParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tg_id.x * 32u;
    threadgroup union {
        struct { half sb[8][72]; half sg[32][72]; half su[32][72]; } t;
        struct { float cg[4][64]; float cu[4][64]; } o;
    } smem;

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wrow = tid >> 2;
    uint col0 = (tid & 3u) << 3;
    uint grow = n0 + wrow;
    bool valid_row = (grow < p.N);

    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 144ul;
    device const uchar* gp = valid_row ? (W_gate + ulong(grow) * row_bytes) : nullptr;
    device const uchar* up = valid_row ? (W_up   + ulong(grow) * row_bytes) : nullptr;

    uint xm = tid >> 4;
    uint xc = (tid & 15u) << 2;
    bool valid_m = (xm < p.B);
    device const float* x_row = valid_m ? (X + ulong(xm) * ulong(p.K)) : nullptr;

    for (uint ib = 0u; ib < n_blocks; ++ib) {
        MoEKVector<144u> bg(valid_row ? (gp + ulong(ib) * 144ul) : W_gate);
        MoEKVector<144u> bu(valid_row ? (up + ulong(ib) * 144ul) : W_up);
        #pragma unroll
        for (uint pair = 0u; pair < 4u; ++pair) {
            uint kbase = (ib << 8) + (pair << 6);
            float4 xv = valid_m ? *(device const float4*)(x_row + kbase + xc) : float4(0.0f);
            *(threadgroup half4*)(&smem.t.sb[xm][xc]) = half4(xv);

            if (valid_row) {
                uint sub0 = pair << 1;
                float2 dg0 = bg.factors(sub0, col0), dg1 = bg.factors(sub0 + 1u, col0);
                float2 du0 = bu.factors(sub0, col0), du1 = bu.factors(sub0 + 1u, col0);
                float4 w0, w1;
                bg.weights_pair(sub0, col0, dg0, dg1, w0, w1);
                *(threadgroup half4*)(&smem.t.sg[wrow][col0])       = half4(w0);
                *(threadgroup half4*)(&smem.t.sg[wrow][col0 + 32u]) = half4(w1);
                bg.weights_pair(sub0, col0 + 4u, dg0, dg1, w0, w1);
                *(threadgroup half4*)(&smem.t.sg[wrow][col0 + 4u])  = half4(w0);
                *(threadgroup half4*)(&smem.t.sg[wrow][col0 + 36u]) = half4(w1);

                bu.weights_pair(sub0, col0, du0, du1, w0, w1);
                *(threadgroup half4*)(&smem.t.su[wrow][col0])       = half4(w0);
                *(threadgroup half4*)(&smem.t.su[wrow][col0 + 32u]) = half4(w1);
                bu.weights_pair(sub0, col0 + 4u, du0, du1, w0, w1);
                *(threadgroup half4*)(&smem.t.su[wrow][col0 + 4u])  = half4(w0);
                *(threadgroup half4*)(&smem.t.su[wrow][col0 + 36u]) = half4(w1);
            } else {
                *(threadgroup half4*)(&smem.t.sg[wrow][col0])       = half4(0.0h);
                *(threadgroup half4*)(&smem.t.sg[wrow][col0 + 4u])  = half4(0.0h);
                *(threadgroup half4*)(&smem.t.sg[wrow][col0 + 32u]) = half4(0.0h);
                *(threadgroup half4*)(&smem.t.sg[wrow][col0 + 36u]) = half4(0.0h);
                *(threadgroup half4*)(&smem.t.su[wrow][col0])       = half4(0.0h);
                *(threadgroup half4*)(&smem.t.su[wrow][col0 + 4u])  = half4(0.0h);
                *(threadgroup half4*)(&smem.t.su[wrow][col0 + 32u]) = half4(0.0h);
                *(threadgroup half4*)(&smem.t.su[wrow][col0 + 36u]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 ma, mbg, mbu;
                simdgroup_load(ma,  &smem.t.sb[0][kk], 72, ulong2(0, 0), false);
                simdgroup_load(mbg, &smem.t.sg[sg_id * 8u][kk], 72, ulong2(0, 0), true);
                simdgroup_load(mbu, &smem.t.su[sg_id * 8u][kk], 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_g, ma, mbg, acc_g);
                simdgroup_multiply_accumulate(acc_u, ma, mbu, acc_u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(acc_g, smem.o.cg[sg_id], 8);
    simdgroup_store(acc_u, smem.o.cu[sg_id], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint gn = n0 + sg_id * 8u + (lane & 7u);
    if (gn < p.N) {
        #pragma unroll
        for (uint i = lane; i < 64u; i += 32u) {
            uint gm = i >> 3;
            if (gm < p.B) {
                H_out[ulong(gm) * ulong(p.N) + gn] = silu_f(smem.o.cg[sg_id][i]) * smem.o.cu[sg_id][i];
            }
        }
    }
}

// Fused HC up-projection (K=256) + sigmoid gate + 4-stream mean via simdgroup_half8x8 MMA.
// One TG covers 8 output channels across all 4 HC streams (1 SG per stream) x 8 tokens.
// Eliminates buf_hc_gate DRAM traffic and 2x W_up re-reads for B >= 7.
// Grid: ((n_embd + 7) / 8, (B + 7) / 8, 1), TG: (128, 1, 1)
kernel void gemm_sg8_hc_up_gm_q6_k(
    device const uchar* W_up [[buffer(0)]],
    device const float* lo [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device float* mixed [[buffer(3)]],
    constant uint& n_embd [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint i0 = tg_id.x * 8u;
    uint b0 = tg_id.y * 8u;
    threadgroup union {
        struct { half sl[8][136]; half sw[32][136]; } t;
        float sc[4][64];
    } smem;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wrow = tid >> 2;               // 0..31 -> c = wrow >> 3, r = wrow & 7
    uint c_load = wrow >> 3;
    uint gi_load = i0 + (wrow & 7u);
    bool valid_row = (gi_load < n_embd);
    uint q4 = tid & 3u;
    uint e0 = q4 << 3;
    uint sc_hi = e0 >> 4;
    device const uchar* blk = valid_row ? (W_up + ulong(c_load * n_embd + gi_load) * 210ul) : nullptr;
    float d = valid_row ? read_f16_aligned(blk + 208u) : 0.0f;

    uint xm = tid >> 4;                 // 0..7
    uint xc = (tid & 15u) << 3;         // 0, 8, ..., 120
    bool valid_m = (b0 + xm < B);
    device const float* l_row = valid_m ? (lo + ulong(b0 + xm) * 256ul) : nullptr;

    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        if (valid_m) {
            device const float4* lp = (device const float4*)(l_row + (half_i << 7) + xc);
            *(threadgroup half4*)(&smem.t.sl[xm][xc])      = half4(lp[0]);
            *(threadgroup half4*)(&smem.t.sl[xm][xc + 4u]) = half4(lp[1]);
        } else {
            *(threadgroup half4*)(&smem.t.sl[xm][xc])      = half4(0.0h);
            *(threadgroup half4*)(&smem.t.sl[xm][xc + 4u]) = half4(0.0h);
        }

        if (valid_row) {
            device const uchar* ql0 = blk + half_i * 64u + e0;
            device const uchar* ql1 = blk + half_i * 64u + 32u + e0;
            device const uchar* qhp = blk + 128u + half_i * 32u + e0;
            device const int8_t* scp = (device const int8_t*)(blk + 192u + half_i * 8u);
            float s0 = d * float(scp[sc_hi + 0u]);
            float s1 = d * float(scp[sc_hi + 2u]);
            float s2 = d * float(scp[sc_hi + 4u]);
            float s3 = d * float(scp[sc_hi + 6u]);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uchar l0 = ql0[j], l1 = ql1[j], hi = qhp[j];
                uint q0 = (l0 & 0x0Fu) | ((hi & 3u) << 4);
                uint q1 = (l1 & 0x0Fu) | (((hi >> 2) & 3u) << 4);
                uint q2 = (l0 >> 4)    | (((hi >> 4) & 3u) << 4);
                uint q3 = (l1 >> 4)    | (((hi >> 6) & 3u) << 4);
                smem.t.sw[wrow][e0 + j]       = half(s0 * float(int(q0) - 32));
                smem.t.sw[wrow][32u + e0 + j] = half(s1 * float(int(q1) - 32));
                smem.t.sw[wrow][64u + e0 + j] = half(s2 * float(int(q2) - 32));
                smem.t.sw[wrow][96u + e0 + j] = half(s3 * float(int(q3) - 32));
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                smem.t.sw[wrow][e0 + j]       = half(0.0h);
                smem.t.sw[wrow][32u + e0 + j] = half(0.0h);
                smem.t.sw[wrow][64u + e0 + j] = half(0.0h);
                smem.t.sw[wrow][96u + e0 + j] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &smem.t.sl[0][kk], 136, ulong2(0, 0), false);
            simdgroup_load(mb, &smem.t.sw[sg_id * 8u][kk], 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, smem.sc[sg_id], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint bm = tid >> 3, ri = tid & 7u;
        uint gb = b0 + bm, gi = i0 + ri;
        if (gb < B && gi < n_embd) {
            float sum = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                sum += xn[(ulong(gb) * 4ul + c) * n_embd + gi] * sigmoid_f(smem.sc[c][tid]);
            }
            mixed[ulong(gb) * n_embd + gi] = sum * 0.25f;
        }
    }
}

kernel void gemm_sg8_hc_up_gm_q8_0(
    device const uchar* W_up [[buffer(0)]],
    device const float* lo [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device float* mixed [[buffer(3)]],
    constant uint& n_embd [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint i0 = tg_id.x * 8u;
    uint b0 = tg_id.y * 8u;
    threadgroup union {
        struct { half sl[8][72]; half sw[32][72]; } t;
        float sc[4][64];
    } smem;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wrow = tid >> 2;
    uint c_load = wrow >> 3;
    uint gi_load = i0 + (wrow & 7u);
    bool valid_row = (gi_load < n_embd);
    uint q4 = tid & 3u;
    uint blk_off = q4 >> 1;
    uint e0 = (q4 & 1u) << 4;
    uint wcol = blk_off * 32u + e0;
    device const uchar* rp = valid_row ? (W_up + ulong(c_load * n_embd + gi_load) * 272ul) : nullptr;

    uint xm = tid >> 4;
    uint xc = (tid & 15u) << 2;
    bool valid_m = (b0 + xm < B);
    device const float* l_row = valid_m ? (lo + ulong(b0 + xm) * 256ul) : nullptr;

    for (uint ib = 0u; ib < 8u; ib += 2u) {
        float4 xv = valid_m ? *(device const float4*)(l_row + (ib << 5) + xc) : float4(0.0f);
        *(threadgroup half4*)(&smem.t.sl[xm][xc]) = half4(xv);

        if (valid_row) {
            device const uchar* blk = rp + ulong(ib + blk_off) * 34ul;
            half d = half(read_f16_aligned(blk));
            device const uchar* qp = blk + 2u + e0;
            #pragma unroll
            for (uint j = 0u; j < 16u; j += 4u) {
                *(threadgroup half4*)(&smem.t.sw[wrow][wcol + j]) = load_i8x4_h(qp + j) * d;
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; j += 4u) {
                *(threadgroup half4*)(&smem.t.sw[wrow][wcol + j]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &smem.t.sl[0][kk], 72, ulong2(0, 0), false);
            simdgroup_load(mb, &smem.t.sw[sg_id * 8u][kk], 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, smem.sc[sg_id], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint bm = tid >> 3, ri = tid & 7u;
        uint gb = b0 + bm, gi = i0 + ri;
        if (gb < B && gi < n_embd) {
            float sum = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                sum += xn[(ulong(gb) * 4ul + c) * n_embd + gi] * sigmoid_f(smem.sc[c][tid]);
            }
            mixed[ulong(gb) * n_embd + gi] = sum * 0.25f;
        }
    }
}

// Fused B>=17 HC up-projection (K=256) + sigmoid gate + 4-stream mean via simdgroup_half8x8 MMA.
// One TG covers 32 tokens x 8 output channels across all 4 HC streams (1 SG per stream).
// Eliminates buf_hc_gate DRAM traffic (640-960 MB/pass at B=128) and 80 extra dispatches/barriers.
// Grid: ((n_embd + 7) / 8, (B + 31) / 32, 1), TG: (128, 1, 1)
kernel void gemm_sg32_hc_up_gm_q6_k(
    device const uchar* W_up [[buffer(0)]],
    device const float* lo [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device float* mixed [[buffer(3)]],
    constant uint& n_embd [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint i0 = tg_id.x * 8u;
    uint b0 = tg_id.y * 32u;
    threadgroup union {
        struct { half sl[32][136]; half sw[32][136]; } t;
        float sc[4][64];
    } smem;

    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint mt = 0u; mt < 4u; ++mt) acc[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wrow = tid >> 2;               // 0..31 -> c = wrow >> 3, r = wrow & 7
    uint c_load = wrow >> 3;
    uint gi_load = i0 + (wrow & 7u);
    bool valid_row = (gi_load < n_embd);
    uint q4 = tid & 3u;
    uint e0 = q4 << 3;
    uint sc_hi = e0 >> 4;
    device const uchar* blk = valid_row ? (W_up + ulong(c_load * n_embd + gi_load) * 210ul) : nullptr;
    float d = valid_row ? read_f16_aligned(blk + 208u) : 0.0f;

    uint xm = tid >> 2;                 // 0..31
    uint xc = (tid & 3u) << 5;          // 0, 32, 64, 96
    bool valid_m = (b0 + xm < B);
    device const float* l_row = valid_m ? (lo + ulong(b0 + xm) * 256ul) : nullptr;

    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        if (valid_m) {
            device const float4* lp = (device const float4*)(l_row + (half_i << 7) + xc);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                *(threadgroup half4*)(&smem.t.sl[xm][xc + (j << 2)]) = half4(lp[j]);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                *(threadgroup half4*)(&smem.t.sl[xm][xc + (j << 2)]) = half4(0.0h);
            }
        }

        if (valid_row) {
            device const uchar* ql0 = blk + half_i * 64u + e0;
            device const uchar* ql1 = blk + half_i * 64u + 32u + e0;
            device const uchar* qhp = blk + 128u + half_i * 32u + e0;
            device const int8_t* scp = (device const int8_t*)(blk + 192u + half_i * 8u);
            float s0 = d * float(scp[sc_hi + 0u]);
            float s1 = d * float(scp[sc_hi + 2u]);
            float s2 = d * float(scp[sc_hi + 4u]);
            float s3 = d * float(scp[sc_hi + 6u]);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uchar l0 = ql0[j], l1 = ql1[j], hi = qhp[j];
                uint q0 = (l0 & 0x0Fu) | ((hi & 3u) << 4);
                uint q1 = (l1 & 0x0Fu) | (((hi >> 2) & 3u) << 4);
                uint q2 = (l0 >> 4)    | (((hi >> 4) & 3u) << 4);
                uint q3 = (l1 >> 4)    | (((hi >> 6) & 3u) << 4);
                smem.t.sw[wrow][e0 + j]       = half(s0 * float(int(q0) - 32));
                smem.t.sw[wrow][32u + e0 + j] = half(s1 * float(int(q1) - 32));
                smem.t.sw[wrow][64u + e0 + j] = half(s2 * float(int(q2) - 32));
                smem.t.sw[wrow][96u + e0 + j] = half(s3 * float(int(q3) - 32));
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                smem.t.sw[wrow][e0 + j]       = half(0.0h);
                smem.t.sw[wrow][32u + e0 + j] = half(0.0h);
                smem.t.sw[wrow][64u + e0 + j] = half(0.0h);
                smem.t.sw[wrow][96u + e0 + j] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 mb;
            simdgroup_load(mb, &smem.t.sw[sg_id * 8u][kk], 136, ulong2(0, 0), true);
            #pragma unroll
            for (uint mt = 0u; mt < 4u; ++mt) {
                simdgroup_half8x8 ma;
                simdgroup_load(ma, &smem.t.sl[mt * 8u][kk], 136, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[mt], ma, mb, acc[mt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint mt = 0u; mt < 4u; ++mt) {
        simdgroup_store(acc[mt], smem.sc[sg_id], 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            uint bm = tid >> 3, ri = tid & 7u;
            uint gb = b0 + mt * 8u + bm, gi = i0 + ri;
            if (gb < B && gi < n_embd) {
                float sum = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    sum += xn[(ulong(gb) * 4ul + c) * n_embd + gi] * sigmoid_f(smem.sc[c][tid]);
                }
                mixed[ulong(gb) * n_embd + gi] = sum * 0.25f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gemm_sg32_hc_up_gm_q8_0(
    device const uchar* W_up [[buffer(0)]],
    device const float* lo [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device float* mixed [[buffer(3)]],
    constant uint& n_embd [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint i0 = tg_id.x * 8u;
    uint b0 = tg_id.y * 32u;
    threadgroup union {
        struct { half sl[32][72]; half sw[32][72]; } t;
        float sc[4][64];
    } smem;

    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint mt = 0u; mt < 4u; ++mt) acc[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wrow = tid >> 2;
    uint c_load = wrow >> 3;
    uint gi_load = i0 + (wrow & 7u);
    bool valid_row = (gi_load < n_embd);
    uint q4 = tid & 3u;
    uint blk_off = q4 >> 1;
    uint e0 = (q4 & 1u) << 4;
    uint wcol = blk_off * 32u + e0;
    device const uchar* rp = valid_row ? (W_up + ulong(c_load * n_embd + gi_load) * 272ul) : nullptr;

    uint xm = tid >> 2;                 // 0..31
    uint xc = (tid & 3u) << 4;          // 0, 16, 32, 48
    bool valid_m = (b0 + xm < B);
    device const float* l_row = valid_m ? (lo + ulong(b0 + xm) * 256ul) : nullptr;

    for (uint ib = 0u; ib < 8u; ib += 2u) {
        if (valid_m) {
            device const float4* lp = (device const float4*)(l_row + (ib << 5) + xc);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                *(threadgroup half4*)(&smem.t.sl[xm][xc + (j << 2)]) = half4(lp[j]);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                *(threadgroup half4*)(&smem.t.sl[xm][xc + (j << 2)]) = half4(0.0h);
            }
        }

        if (valid_row) {
            device const uchar* blk = rp + ulong(ib + blk_off) * 34ul;
            half d = half(read_f16_aligned(blk));
            device const uchar* qp = blk + 2u + e0;
            #pragma unroll
            for (uint j = 0u; j < 16u; j += 4u) {
                *(threadgroup half4*)(&smem.t.sw[wrow][wcol + j]) = load_i8x4_h(qp + j) * d;
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; j += 4u) {
                *(threadgroup half4*)(&smem.t.sw[wrow][wcol + j]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mb;
            simdgroup_load(mb, &smem.t.sw[sg_id * 8u][kk], 72, ulong2(0, 0), true);
            #pragma unroll
            for (uint mt = 0u; mt < 4u; ++mt) {
                simdgroup_half8x8 ma;
                simdgroup_load(ma, &smem.t.sl[mt * 8u][kk], 72, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[mt], ma, mb, acc[mt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint mt = 0u; mt < 4u; ++mt) {
        simdgroup_store(acc[mt], smem.sc[sg_id], 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            uint bm = tid >> 3, ri = tid & 7u;
            uint gb = b0 + mt * 8u + bm, gi = i0 + ri;
            if (gb < B && gi < n_embd) {
                float sum = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    sum += xn[(ulong(gb) * 4ul + c) * n_embd + gi] * sigmoid_f(smem.sc[c][tid]);
                }
                mixed[ulong(gb) * n_embd + gi] = sum * 0.25f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// B=7..31 HC down-projection + SiLU + inject split via 4-SG K-split MMA (zero cross-SG barriers in K loop).
// Grid: ((260 + 7) / 8 = 33, (B + 7) / 8, 1), TG: (128, 1, 1) -> saturates 33 cores at B=8 with 1x W read.
kernel void gemm_sg8_hc_down_q8_0(
    device const uchar* weights [[buffer(0)]], device const float* x [[buffer(1)]],
    device float* lo [[buffer(2)]], device float* inj [[buffer(3)]],
    constant uint& B [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup union {
        struct { half a[4][8][72]; half w[4][8][72]; } t;
        float sc[4][64];
    } smem;

    uint b0 = group.y * 8u;
    uint n0 = group.x * 8u;
    uint row = lane >> 2;               // 0..7
    uint acol = (lane & 3u) << 4;       // 0, 16, 32, 48
    uint blk_off = (lane >> 1) & 1u;    // 0 or 1 (32-elem Q8_0 block)
    uint e0 = (lane & 1u) << 4;         // 0 or 16
    uint wcol = blk_off * 32u + e0;
    uint gm_load = b0 + row;
    uint gn_load = min(n0 + row, 259u);
    bool valid_m = (gm_load < B);
    device const float* x_row = valid_m ? (x + ulong(gm_load) * 8192ul) : nullptr;
    device const uchar* w_row = weights + ulong(gn_load) * (256ul * 34ul);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint k_start = sg * 2048u;
    uint k_end = k_start + 2048u;

    for (uint k = k_start; k < k_end; k += 64u) {
        if (valid_m) {
            device const float4* xp = (device const float4*)(x_row + k + acol);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                *(threadgroup half4*)(&smem.t.a[sg][row][acol + (j << 2)]) = half4(xp[j]);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                *(threadgroup half4*)(&smem.t.a[sg][row][acol + (j << 2)]) = half4(0.0h);
            }
        }
        device const uchar* blk = w_row + ulong((k >> 5) + blk_off) * 34ul;
        half scale = half(read_f16_aligned(blk));
        device const uchar* qp = blk + 2u + e0;
        #pragma unroll
        for (uint j = 0u; j < 16u; j += 4u) {
            *(threadgroup half4*)(&smem.t.w[sg][row][wcol + j]) = load_i8x4_h(qp + j) * scale;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 ma, mw;
            simdgroup_load(ma, &smem.t.a[sg][0][kk], 72, ulong2(0), false);
            simdgroup_load(mw, &smem.t.w[sg][0][kk], 72, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mw, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, smem.sc[sg], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint gm = b0 + (tid >> 3);
        uint gn = n0 + (tid & 7u);
        if (gm < B && gn < 260u) {
            float v = (smem.sc[0][tid] + smem.sc[1][tid] + smem.sc[2][tid] + smem.sc[3][tid]) * 0.25f;
            if (gn < 256u) lo[ulong(gm) * 256ul + gn] = silu_f(v);
            else inj[ulong(gm) * 4ul + (gn - 256u)] = v;
        }
    }
}

// Wide BM=32 x BN=16 HC down-projection for B>=32 (halves w_down_inj reads vs BM=16).
// Grid: (17, (B + 31) / 32, 1), TG: (128, 1, 1)
kernel void gemm_hc_down_q8_0(
    device const uchar* weights [[buffer(0)]], device const float* x [[buffer(1)]],
    device float* lo [[buffer(2)]], device float* inj [[buffer(3)]],
    constant uint& B [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half a[32][72], w[16][72];
    threadgroup float result[4][64];
    uint am = tid >> 2, acol = (tid & 3u) << 4;         // 32 rows x 4 chunks of 16
    uint wn = tid >> 3, wcol = (tid & 7u) << 3;         // 16 rows x 8 chunks of 8
    uint gm_load = group.y * 32u + am;
    uint gn_load = min(group.x * 16u + wn, 259u);
    bool valid_m = (gm_load < B);
    device const float* x_row = valid_m ? (x + ulong(gm_load) * 8192ul) : nullptr;
    device const uchar* w_row = weights + ulong(gn_load) * (256ul * 34ul);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 8u;

    for (uint k = 0; k < 8192u; k += 64u) {
        if (valid_m) {
            device const float4* xp = (device const float4*)(x_row + k + acol);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                *(threadgroup half4*)(&a[am][acol + (j << 2)]) = half4(xp[j]);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                *(threadgroup half4*)(&a[am][acol + (j << 2)]) = half4(0.0h);
            }
        }
        device const uchar* block = w_row + ulong((k + wcol) >> 5) * 34ul;
        half scale = half(read_f16_aligned(block));
        device const uchar* qp = block + 2u + (wcol & 31u);
        *(threadgroup half4*)(&w[wn][wcol])      = load_i8x4_h(qp) * scale;
        *(threadgroup half4*)(&w[wn][wcol + 4u]) = load_i8x4_h(qp + 4u) * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0; j < 64u; j += 8u) {
            simdgroup_half8x8 mw, ma0, ma1;
            simdgroup_load(mw, &w[sg_n][j], 72, ulong2(0), true);
            simdgroup_load(ma0, &a[sg_m][j], 72);
            simdgroup_load(ma1, &a[sg_m + 8u][j], 72);
            simdgroup_multiply_accumulate(acc0, ma0, mw, acc0);
            simdgroup_multiply_accumulate(acc1, ma1, mw, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint gn = group.x * 16u + sg_n + (lane & 7u);
    simdgroup_store(acc0, result[sg], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64u; i += 32u) {
        uint gm = group.y * 32u + sg_m + (i >> 3);
        if (gm < B && gn < 260u) {
            float v = result[sg][i] * 0.25f;
            if (gn < 256u) lo[ulong(gm) * 256ul + gn] = silu_f(v);
            else inj[ulong(gm) * 4ul + (gn - 256u)] = v;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc1, result[sg], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64u; i += 32u) {
        uint gm = group.y * 32u + sg_m + 8u + (i >> 3);
        if (gm < B && gn < 260u) {
            float v = result[sg][i] * 0.25f;
            if (gn < 256u) lo[ulong(gm) * 256ul + gn] = silu_f(v);
            else inj[ulong(gm) * 4ul + (gn - 256u)] = v;
        }
    }
}

union SG8Q6KSmem {
    struct { half sa[32][136]; half sb[8][136]; } t;
    float sc[4][64];
};

template<bool Indexed>
inline void gemm_sg8_q6_k_impl(
    device const uchar* W,
    device const float* X,
    device float* Y,
    constant MatMulParams& p,
    device const uint* row_ids,
    uint2 tg_id, uint tid, uint lane, uint sg_id,
    threadgroup SG8Q6KSmem& smem)
{
    uint n0 = tg_id.x * 32u;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wrow = tid >> 2;               // 0..31
    uint q4 = tid & 3u;                 // 0..3 -> 8 elements per sub-group
    uint e0 = q4 << 3;                  // 0, 8, 16, 24
    uint sc_hi = e0 >> 4;               // 0 for q4=0,1; 1 for q4=2,3
    uint grow = n0 + wrow;
    bool valid_row = (grow < p.N);
    uint src_row = (Indexed && valid_row) ? row_ids[grow] : grow;

    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 210ul;
    device const uchar* rp = valid_row ? (W + ulong(src_row) * row_bytes) : nullptr;

    uint xm = tid >> 4;                 // 0..7
    uint xc = (tid & 15u) << 3;         // 0, 8, ..., 120 (2 float4s per thread)
    bool valid_m = (xm < p.B);
    device const float* x_row = valid_m ? (X + ulong(xm) * ulong(p.K)) : nullptr;

    for (uint ib = 0u; ib < n_blocks; ++ib) {
        device const uchar* blk = valid_row ? (rp + ulong(ib) * 210ul) : nullptr;
        float d = valid_row ? read_f16_aligned(blk + 208u) : 0.0f;

        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint k0 = (ib << 8) + (half_i << 7);
            if (valid_m) {
                device const float4* xp = (device const float4*)(x_row + k0 + xc);
                *(threadgroup half4*)(&smem.t.sb[xm][xc])      = half4(xp[0]);
                *(threadgroup half4*)(&smem.t.sb[xm][xc + 4u]) = half4(xp[1]);
            } else {
                *(threadgroup half4*)(&smem.t.sb[xm][xc])      = half4(0.0h);
                *(threadgroup half4*)(&smem.t.sb[xm][xc + 4u]) = half4(0.0h);
            }

            if (valid_row) {
                device const uchar* ql0 = blk + half_i * 64u + e0;
                device const uchar* ql1 = blk + half_i * 64u + 32u + e0;
                device const uchar* qhp = blk + 128u + half_i * 32u + e0;
                device const int8_t* scp = (device const int8_t*)(blk + 192u + half_i * 8u);
                half s0 = half(d * float(scp[sc_hi + 0u]));
                half s1 = half(d * float(scp[sc_hi + 2u]));
                half s2 = half(d * float(scp[sc_hi + 4u]));
                half s3 = half(d * float(scp[sc_hi + 6u]));
                #pragma unroll
                for (uint j = 0u; j < 8u; j += 4u) {
                    uchar4 l0 = as_type<uchar4>(ushort2(*(device const ushort*)(ql0 + j), *(device const ushort*)(ql0 + j + 2u)));
                    uchar4 l1 = as_type<uchar4>(ushort2(*(device const ushort*)(ql1 + j), *(device const ushort*)(ql1 + j + 2u)));
                    uchar4 hi = as_type<uchar4>(ushort2(*(device const ushort*)(qhp + j), *(device const ushort*)(qhp + j + 2u)));
                    short4 q0 = short4((l0 & 0x0Fu) | ((hi & 3u) << 4)) - 32;
                    short4 q1 = short4((l1 & 0x0Fu) | (((hi >> 2) & 3u) << 4)) - 32;
                    short4 q2 = short4((l0 >> 4)    | (((hi >> 4) & 3u) << 4)) - 32;
                    short4 q3 = short4((l1 >> 4)    | (((hi >> 6) & 3u) << 4)) - 32;
                    *(threadgroup half4*)(&smem.t.sa[wrow][e0 + j])       = half4(q0) * s0;
                    *(threadgroup half4*)(&smem.t.sa[wrow][32u + e0 + j]) = half4(q1) * s1;
                    *(threadgroup half4*)(&smem.t.sa[wrow][64u + e0 + j]) = half4(q2) * s2;
                    *(threadgroup half4*)(&smem.t.sa[wrow][96u + e0 + j]) = half4(q3) * s3;
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; j += 4u) {
                    *(threadgroup half4*)(&smem.t.sa[wrow][e0 + j])       = half4(0.0h);
                    *(threadgroup half4*)(&smem.t.sa[wrow][32u + e0 + j]) = half4(0.0h);
                    *(threadgroup half4*)(&smem.t.sa[wrow][64u + e0 + j]) = half4(0.0h);
                    *(threadgroup half4*)(&smem.t.sa[wrow][96u + e0 + j]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 128u; kk += 8u) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &smem.t.sb[0][kk], 136, ulong2(0, 0), false);
                simdgroup_load(mb, &smem.t.sa[sg_id * 8u][kk], 136, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint col0 = n0 + sg_id * 8u;
    if (p.B == 8u && col0 + 8u <= p.N && p.scale == 1.0f) {
        simdgroup_store(acc, Y + col0, p.N);
    } else {
        sg_store_tile(acc, smem.sc[sg_id], Y, p, 0u, col0, lane);
    }
}

kernel void gemm_sg8_q6_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SG8Q6KSmem smem;
    gemm_sg8_q6_k_impl<false>(W, X, Y, p, nullptr, tg_id, tid, lane, sg_id, smem);
}

kernel void gemm_sg8_q6_k_rowidx(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    device const uint* row_ids [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SG8Q6KSmem smem;
    gemm_sg8_q6_k_impl<true>(W, X, Y, p, row_ids, tg_id, tid, lane, sg_id, smem);
}

// ============================================================================
// MEDIUM-BATCH SIMDGROUP-MATRIX GEMMs (BM=16, BN=32, BK=32) for B=7..16
// 4 SGs split BN=32 (8 cols/SG), 1-2 accumulators/SG, 4 threads/weight row,
// ~4.8 KB TG mem, 2x more TGs than BM=32/BN=64, 100% active SGs at B=8!
// ============================================================================
kernel void gemm_sg16_q8_0(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sa[32][SG_SA_STRIDE];
    threadgroup half sb[16][SG_SB_STRIDE];
    threadgroup float sc[4][64];
    sg_gemm<16u, 32u, 8u, 8u>(W, X, Y, p, tg_id, tid, lane, sg_id, sa, sb, sc);
}

kernel void gemm_sg16_q4_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sa[32][SG_SA_STRIDE];
    threadgroup half sb[16][SG_SB_STRIDE];
    threadgroup float sc[4][64];
    sg_gemm<16u, 32u, 8u, 4u>(W, X, Y, p, tg_id, tid, lane, sg_id, sa, sb, sc);
}

kernel void gemm_sg16_q5_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sa[32][SG_SA_STRIDE];
    threadgroup half sb[16][SG_SB_STRIDE];
    threadgroup float sc[4][64];
    sg_gemm<16u, 32u, 8u, 5u>(W, X, Y, p, tg_id, tid, lane, sg_id, sa, sb, sc);
}

kernel void gemm_sg16_q6_k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sa[32][SG_SA_STRIDE];
    threadgroup half sb[16][SG_SB_STRIDE];
    threadgroup float sc[4][64];
    sg_gemm<16u, 32u, 8u, 6u>(W, X, Y, p, tg_id, tid, lane, sg_id, sa, sb, sc);
}

kernel void gemm_sg16_bf16(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sa[32][SG_SA_STRIDE];
    threadgroup half sb[16][SG_SB_STRIDE];
    threadgroup float sc[4][64];
    sg_gemm<16u, 32u, 8u, 16u>(W, X, Y, p, tg_id, tid, lane, sg_id, sa, sb, sc);
}

// ============================================================================
// CSR-BUCKETED SIMDGROUP-MATRIX MoE FOR PREFILL (ANY B, UP TO 16 TOKENS/TILE!)
// ============================================================================
struct MoETileCSR {
    uint eid;
    uint start;
    uint cnt;   // 1..16
};

kernel void moe_bucket_csr(
    device const uint* top_ids [[buffer(0)]],
    device uint* sorted_bk [[buffer(1)]],
    device MoETileCSR* tiles [[buffer(2)]],
    device uint* indirect_gu [[buffer(3)]],
    device uint* indirect_dn [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    constant uint& n_ff_exp [[buffer(6)]],
    constant uint& n_embd [[buffer(7)]],
    constant uint& split [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint total = B * 8u;
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_sums[8];
    threadgroup atomic_uint tg_tiles, vec;
    if (!tid) atomic_store_explicit(&vec, 0u, memory_order_relaxed);

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&tg_tiles, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        uint e = top_ids[i];
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    uint local_off = simd_prefix_exclusive_sum(cnt);
    uint sg_tot = simd_sum(cnt);
    if (lane == 0u) sg_sums[sg_id] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    for (uint s = 0u; s < sg_id; ++s) sg_base += sg_sums[s];
    uint my_off = sg_base + local_off;
    // A short final tile uses vector arithmetic. Keep its membership independent of GPU scheduling.
    bool ordered = cnt > 16u && (cnt & 15u) > 0u && (cnt & 15u) <= 4u;
    atomic_store_explicit(&cursors[tid], ordered ? 0x80000000u : my_off, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        uint e = top_ids[i];
        uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        if (dst < total) sorted_bk[dst] = i;
    }
    if (ordered) {
        uint dst = my_off;
        for (uint i = 0u; i < total; ++i) {
            if (top_ids[i] == tid) sorted_bk[dst++] = i;
        }
    }

    if (cnt > 0u) {
        uint n_my = (cnt + 15u) >> 4;
        for (uint t = 0u; t < n_my; ++t) {
            MoETileCSR tile;
            tile.eid = tid;
            tile.start = my_off + t * 16u;
            tile.cnt = min(16u, cnt - t * 16u);
            // At most one short tile per expert fits after the B * 8 regular slots.
            if (split && tile.cnt <= 4u) tiles[total + atomic_fetch_add_explicit(&vec, 1u, memory_order_relaxed)] = tile;
            else tiles[atomic_fetch_add_explicit(&tg_tiles, 1u, memory_order_relaxed)] = tile;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint n_tiles = atomic_load_explicit(&tg_tiles, memory_order_relaxed);
        indirect_gu[0] = (n_ff_exp + 31u) >> 5;
        indirect_gu[1] = n_tiles;
        indirect_gu[2] = 1u;
        indirect_dn[0] = (n_embd + 63u) >> 6;
        indirect_dn[1] = n_tiles;
        indirect_dn[2] = 1u;
        indirect_gu[4] = indirect_gu[0];
        indirect_dn[4] = indirect_dn[0];
        indirect_gu[5] = indirect_dn[5] = atomic_load_explicit(&vec, memory_order_relaxed);
        indirect_gu[6] = indirect_dn[6] = 1u;
    }
}

// CSR MoE Gate+Up+SiLU (IQ4_XS) using simdgroup_matrix: BN=32, BM=16, BK=32
// Indirect grid: (n_ff_exp/32 = 16, n_tiles, 1), TG: (32, 4, 1) = 128 threads
kernel void moe_gate_up_csr_iq4xs(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const uint* sorted_bk [[buffer(3)]],
    device const MoETileCSR* tiles [[buffer(4)]],
    device float* H_out [[buffer(5)]],
    constant MoEParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MoETileCSR tile = tiles[tg_id.y];
    uint n0 = tg_id.x * 32u;
    uint eid = tile.eid;
    uint cnt = tile.cnt;

    // Zero-barrier 2-row/SIMD scalar fast path for single-token experts (dominant at B=8..32!)
    if (cnt == 1u) {
        uint bk0 = sorted_bk[tile.start];
        uint n_blocks = p.K >> 8;
        ulong row_bytes = ulong(n_blocks) * 136ul;
        ulong exp_bytes = ulong(p.N) * row_bytes;
        device const uchar* w_gate_e = W_gate + ulong(eid) * exp_bytes;
        device const uchar* w_up_e   = W_up   + ulong(eid) * exp_bytes;
        device const float* x0 = X + ulong(bk0 >> 3) * ulong(p.K);
        for (uint r = 0u; r < 8u; r += 2u) {
            uint row0 = n0 + sg_id * 8u + r;
            if (row0 >= p.N) break;
            bool has_r1 = (row0 + 1u) < p.N;
            device const uchar* gp0 = w_gate_e + ulong(row0) * row_bytes;
            device const uchar* up0 = w_up_e   + ulong(row0) * row_bytes;
            device const uchar* gp1 = has_r1 ? (gp0 + row_bytes) : gp0;
            device const uchar* up1 = has_r1 ? (up0 + row_bytes) : up0;
            moe_iq4xs_gu_single_row_pair(gp0, up0, gp1, up1, x0,
                                         H_out + ulong(bk0) * ulong(p.N) + row0, n_blocks, has_r1, lane);
        }
        return;
    }

    threadgroup uint bk_tg[16];
    if (tid < cnt) bk_tg[tid] = sorted_bk[tile.start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half sx[16][SG_SB_STRIDE];
    threadgroup half sg_w[32][SG_SA_STRIDE];
    threadgroup half su_w[32][SG_SA_STRIDE];
    threadgroup float sc_g[4][64];
    threadgroup float sc_u[4][64];

    simdgroup_float8x8 ag0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ag1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wrow = tid >> 2;  // 0..31
    uint q4 = tid & 3u;    // 0..3 (4 bytes -> 8 elems per thread)
    uint j0 = q4 << 2;     // 0, 4, 8, 12
    uint grow = n0 + wrow;
    bool valid_row = (grow < p.N);

    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 136ul;
    ulong exp_bytes = ulong(p.N) * row_bytes;
    device const uchar* gp = valid_row ? (W_gate + ulong(eid) * exp_bytes + ulong(grow) * row_bytes) : nullptr;
    device const uchar* up = valid_row ? (W_up   + ulong(eid) * exp_bytes + ulong(grow) * row_bytes) : nullptr;

    uint xm = tid >> 3;        // 0..15
    uint xc = (tid & 7u) << 2; // 0,4,8,...,28
    bool valid_m = (xm < cnt);
    device const float* x_row = valid_m ? (X + ulong(bk_tg[xm] >> 3) * ulong(p.K)) : nullptr;

    for (uint ib = 0u; ib < n_blocks; ++ib) {
        device const uchar* gb = valid_row ? (gp + ib * 136u) : nullptr;
        device const uchar* ub = valid_row ? (up + ib * 136u) : nullptr;
        float dg = 0.0f, du = 0.0f;
        ushort shg = 0u, shu = 0u;
        uint slg = 0u, slu = 0u;
        if (valid_row) {
            dg = read_f16_aligned(gb); du = read_f16_aligned(ub);
            shg = *(device const ushort*)(gb + 2u); shu = *(device const ushort*)(ub + 2u);
            slg = *(device const uint*)(gb + 4u);   slu = *(device const uint*)(ub + 4u);
        }

        for (uint sb = 0u; sb < 8u; ++sb) {
            uint k0 = (ib << 8) + (sb << 5);
            if (valid_m) {
                float4 xv = *(device const float4*)(x_row + k0 + xc);
                sx[xm][xc + 0u] = half(xv.x); sx[xm][xc + 1u] = half(xv.y);
                sx[xm][xc + 2u] = half(xv.z); sx[xm][xc + 3u] = half(xv.w);
            } else {
                sx[xm][xc + 0u] = half(0.0h); sx[xm][xc + 1u] = half(0.0h);
                sx[xm][xc + 2u] = half(0.0h); sx[xm][xc + 3u] = half(0.0h);
            }

            if (valid_row) {
                uint lsg = ((slg >> (4u * sb)) & 0x0Fu) | (((shg >> (2u * sb)) & 3u) << 4);
                uint lsu = ((slu >> (4u * sb)) & 0x0Fu) | (((shu >> (2u * sb)) & 3u) << 4);
                float dlg = dg * float(int(lsg) - 32);
                float dlu = du * float(int(lsu) - 32);
                device const uchar* qgp = gb + 8u + sb * 16u + j0;
                device const uchar* qup = ub + 8u + sb * 16u + j0;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    uchar qg = qgp[k], qu = qup[k];
                    sg_w[wrow][j0 + k]       = half(dlg * float(KVALUES_IQ4NL[qg & 0x0Fu]));
                    sg_w[wrow][16u + j0 + k] = half(dlg * float(KVALUES_IQ4NL[qg >> 4]));
                    su_w[wrow][j0 + k]       = half(dlu * float(KVALUES_IQ4NL[qu & 0x0Fu]));
                    su_w[wrow][16u + j0 + k] = half(dlu * float(KVALUES_IQ4NL[qu >> 4]));
                }
            } else {
                for (uint k = 0u; k < 4u; ++k) {
                    sg_w[wrow][j0 + k] = half(0.0h); sg_w[wrow][16u + j0 + k] = half(0.0h);
                    su_w[wrow][j0 + k] = half(0.0h); su_w[wrow][16u + j0 + k] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 ma0, ma1, mbg, mbu;
                simdgroup_load(ma0, &sx[0][kk], SG_SB_STRIDE, ulong2(0, 0), false);
                simdgroup_load(mbg, &sg_w[sg_id * 8u][kk], SG_SA_STRIDE, ulong2(0, 0), true);
                simdgroup_load(mbu, &su_w[sg_id * 8u][kk], SG_SA_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ag0, ma0, mbg, ag0);
                simdgroup_multiply_accumulate(au0, ma0, mbu, au0);
                if (cnt > 8u) {
                    simdgroup_load(ma1, &sx[8][kk], SG_SB_STRIDE, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(ag1, ma1, mbg, ag1);
                    simdgroup_multiply_accumulate(au1, ma1, mbu, au1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint r0 = lane >> 3, c0 = lane & 7u;
    uint r1 = (lane + 32u) >> 3;
    uint gn = n0 + sg_id * 8u + c0;

    simdgroup_store(ag0, &sc_g[sg_id][0], 8);
    simdgroup_store(au0, &sc_u[sg_id][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (gn < p.N) {
        if (r0 < cnt) H_out[ulong(bk_tg[r0]) * ulong(p.N) + gn] = silu_f(sc_g[sg_id][lane]) * sc_u[sg_id][lane];
        if (r1 < cnt) H_out[ulong(bk_tg[r1]) * ulong(p.N) + gn] = silu_f(sc_g[sg_id][lane + 32u]) * sc_u[sg_id][lane + 32u];
    }
    if (cnt > 8u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(ag1, &sc_g[sg_id][0], 8);
        simdgroup_store(au1, &sc_u[sg_id][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (gn < p.N) {
            if (8u + r0 < cnt) H_out[ulong(bk_tg[8u + r0]) * ulong(p.N) + gn] = silu_f(sc_g[sg_id][lane]) * sc_u[sg_id][lane];
            if (8u + r1 < cnt) H_out[ulong(bk_tg[8u + r1]) * ulong(p.N) + gn] = silu_f(sc_g[sg_id][lane + 32u]) * sc_u[sg_id][lane + 32u];
        }
    }
}

// CSR MoE Down (Q4_K) using simdgroup_matrix: BN=64, BM=16, BK=32
// Indirect grid: (n_embd/64 = 32, n_tiles, 1), TG: (32, 4, 1) = 128 threads
kernel void moe_down_csr_q4k(
    device const uchar* W_down [[buffer(0)]],
    device const float* H_in [[buffer(1)]],
    device const uint* sorted_bk [[buffer(2)]],
    device const MoETileCSR* tiles [[buffer(3)]],
    device float* Y_part [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MoETileCSR tile = tiles[tg_id.y];
    uint n0 = tg_id.x * 64u;
    uint eid = tile.eid;
    uint cnt = tile.cnt;

    // Zero-barrier 2-row/SIMD scalar fast path for single-token experts (dominant at B=8..32!)
    if (cnt == 1u) {
        uint bk0 = sorted_bk[tile.start];
        uint n_blocks = p.K >> 8;
        ulong row_bytes = ulong(n_blocks) * 144ul;
        ulong exp_bytes = ulong(p.N) * row_bytes;
        device const uchar* w_dn_e = W_down + ulong(eid) * exp_bytes;
        device const float* h0 = H_in + ulong(bk0) * ulong(p.K);
        for (uint r = 0u; r < 16u; r += 2u) {
            uint row0 = n0 + sg_id * 16u + r;
            if (row0 >= p.N) break;
            bool has_r1 = (row0 + 1u) < p.N;
            device const uchar* rp0 = w_dn_e + ulong(row0) * row_bytes;
            device const uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint ib = 0u; ib < n_blocks; ++ib) {
                device const uchar* blk0 = rp0 + ib * 144u;
                device const uchar* blk1 = rp1 + ib * 144u;
                half2 dm0 = *(device const half2*)blk0;
                half2 dm1 = *(device const half2*)blk1;
                float d0 = float(dm0.x), dmin0 = float(dm0.y);
                float d1 = float(dm1.x), dmin1 = float(dm1.y);
                uchar sc0[8], mn0[8], sc1[8], mn1[8];
                unpack_k4_scales(blk0 + 4, sc0, mn0);
                unpack_k4_scales(blk1 + 4, sc1, mn1);
                device const uchar* qs0 = blk0 + 16;
                device const uchar* qs1 = blk1 + 16;
                uint base = ib << 8;
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    uint col = base + c * 64u + lane;
                    float hv0 = h0[col], hv1 = h0[col + 32u];
                    uchar q0 = qs0[c * 32u + lane];
                    uchar q1 = qs1[c * 32u + lane];
                    a0 += (d0 * float(sc0[c * 2u])     * float(q0 & 0x0Fu) - dmin0 * float(mn0[c * 2u]))     * hv0
                        + (d0 * float(sc0[c * 2u + 1]) * float(q0 >> 4)    - dmin0 * float(mn0[c * 2u + 1])) * hv1;
                    a1 += (d1 * float(sc1[c * 2u])     * float(q1 & 0x0Fu) - dmin1 * float(mn1[c * 2u]))     * hv0
                        + (d1 * float(sc1[c * 2u + 1]) * float(q1 >> 4)    - dmin1 * float(mn1[c * 2u + 1])) * hv1;
                }
            }
            a0 = simd_sum(a0);
            a1 = simd_sum(a1);
            if (lane == 0u) {
                Y_part[ulong(bk0) * ulong(p.N) + row0] = a0;
                if (has_r1) Y_part[ulong(bk0) * ulong(p.N) + row0 + 1u] = a1;
            }
        }
        return;
    }

    threadgroup uint bk_tg[16];
    if (tid < cnt) bk_tg[tid] = sorted_bk[tile.start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half sh[16][SG_SB_STRIDE];
    threadgroup half sw[64][SG_SA_STRIDE];
    threadgroup float sc[4][64];

    simdgroup_float8x8 acc0[2], acc1[2];
    for (uint ni = 0u; ni < 2u; ++ni) {
        acc0[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint wrow = tid >> 1;  // 0..63
    uint hside = tid & 1u; // 0..1
    uint e0 = hside << 4;
    uint grow = n0 + wrow;
    bool valid_row = (grow < p.N);

    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * 144ul;
    ulong exp_bytes = ulong(p.N) * row_bytes;
    device const uchar* rp = valid_row ? (W_down + ulong(eid) * exp_bytes + ulong(grow) * row_bytes) : nullptr;

    uint xm = tid >> 3;
    uint xc = (tid & 7u) << 2;
    bool valid_m = (xm < cnt);
    device const float* h_row = valid_m ? (H_in + ulong(bk_tg[xm]) * ulong(p.K)) : nullptr;

    for (uint ib = 0u; ib < n_blocks; ++ib) {
        device const uchar* blk = valid_row ? (rp + ib * 144u) : nullptr;
        float d = 0.0f, dmin = 0.0f;
        uchar s_sc[8], s_mn[8];
        if (valid_row) {
            half2 dm = *(device const half2*)blk;
            d = float(dm.x); dmin = float(dm.y);
            unpack_k4_scales(blk + 4u, s_sc, s_mn);
        }
        for (uint sub = 0u; sub < 8u; ++sub) {
            uint k0 = (ib << 8) + (sub << 5);
            if (valid_m) {
                float4 hv = *(device const float4*)(h_row + k0 + xc);
                sh[xm][xc + 0u] = half(hv.x); sh[xm][xc + 1u] = half(hv.y);
                sh[xm][xc + 2u] = half(hv.z); sh[xm][xc + 3u] = half(hv.w);
            } else {
                sh[xm][xc + 0u] = half(0.0h); sh[xm][xc + 1u] = half(0.0h);
                sh[xm][xc + 2u] = half(0.0h); sh[xm][xc + 3u] = half(0.0h);
            }
            if (valid_row) {
                uint c = sub >> 1;
                uint is_hi = sub & 1u;
                float ds = d * float(s_sc[sub]);
                float ms = dmin * float(s_mn[sub]);
                device const uchar* qp = blk + 16u + c * 32u + e0;
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    uchar q = qp[j];
                    uint qv = is_hi ? (q >> 4) : (q & 0x0Fu);
                    sw[wrow][e0 + j] = half(ds * float(qv) - ms);
                }
            } else {
                for (uint j = 0u; j < 16u; ++j) sw[wrow][e0 + j] = half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 ma0, ma1;
                simdgroup_load(ma0, &sh[0][kk], SG_SB_STRIDE, ulong2(0, 0), false);
                if (cnt > 8u) simdgroup_load(ma1, &sh[8][kk], SG_SB_STRIDE, ulong2(0, 0), false);
                #pragma unroll
                for (uint ni = 0u; ni < 2u; ++ni) {
                    simdgroup_half8x8 mb;
                    simdgroup_load(mb, &sw[sg_id * 16u + ni * 8u][kk], SG_SA_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0[ni], ma0, mb, acc0[ni]);
                    if (cnt > 8u) simdgroup_multiply_accumulate(acc1[ni], ma1, mb, acc1[ni]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint r0 = lane >> 3, c0 = lane & 7u;
    uint r1 = (lane + 32u) >> 3;
    for (uint ni = 0u; ni < 2u; ++ni) {
        uint gn = n0 + sg_id * 16u + ni * 8u + c0;
        simdgroup_store(acc0[ni], &sc[sg_id][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (gn < p.N) {
            if (r0 < cnt) Y_part[ulong(bk_tg[r0]) * ulong(p.N) + gn] = sc[sg_id][lane];
            if (r1 < cnt) Y_part[ulong(bk_tg[r1]) * ulong(p.N) + gn] = sc[sg_id][lane + 32u];
        }
        if (cnt > 8u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(acc1[ni], &sc[sg_id][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (gn < p.N) {
                if (8u + r0 < cnt) Y_part[ulong(bk_tg[8u + r0]) * ulong(p.N) + gn] = sc[sg_id][lane];
                if (8u + r1 < cnt) Y_part[ulong(bk_tg[8u + r1]) * ulong(p.N) + gn] = sc[sg_id][lane + 32u];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// BM=16, BK=64. The gate/up TG covers 32 output rows; down covers 64.
// Stages FP16 tiles in threadgroup memory (2x MMA throughput, 2x fewer TG barriers, 1x packed load).
constant uint MOE_K_CSR_STRIDE = 72u;

template <uint BlockBytes, bool GateUp>
inline void moe_k_csr(device const uchar* W, device const uchar* W_up,
                      device const float* X, device const uint* sorted_bk,
                      MoETileCSR tile, device float* out, constant MoEParams& p,
                      uint2 tg_id, uint tid, uint lane, uint sg_id,
                      threadgroup uint* bk_tg, threadgroup half* sx,
                      threadgroup half* sw, threadgroup half* su,
                      threadgroup float* sc, threadgroup float* sc_up)
{
    constexpr uint RowsPerSIMD = GateUp ? 8u : 16u;
    constexpr uint WeightLanes = GateUp ? 4u : 2u;
    constexpr uint WeightCols = 32u / WeightLanes;
    constexpr uint NTiles = RowsPerSIMD / 8u;

    uint n0 = tg_id.x * (4u * RowsPerSIMD);
    uint n_blocks = p.K >> 8;
    ulong row_bytes = ulong(n_blocks) * BlockBytes;
    ulong expert_offset = ulong(tile.eid) * p.N * row_bytes;
    device const uchar* w_expert = W + expert_offset;
    device const uchar* up_expert = GateUp ? W_up + expert_offset : w_expert;
    uint cnt = tile.cnt;

    if (cnt <= 4u) {
        device const uint* entries = sorted_bk + tile.start;
        uint4 bk(entries[0], entries[min(1u, cnt - 1u)], entries[min(2u, cnt - 1u)], entries[cnt - 1u]);
        moe_k_vector_rows<BlockBytes, GateUp>(w_expert, up_expert, X, bk, cnt, out, p,
                                             n0 + sg_id * RowsPerSIMD, RowsPerSIMD, n_blocks, lane);
        return;
    }

    if (tid < cnt) bk_tg[tid] = sorted_bk[tile.start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint wrow = tid / WeightLanes;
    uint first_col = (tid % WeightLanes) * WeightCols;
    uint grow = n0 + wrow;
    bool valid_row = grow < p.N;
    device const uchar* wp = w_expert + ulong(valid_row ? grow : 0u) * row_bytes;
    device const uchar* up = up_expert + ulong(valid_row ? grow : 0u) * row_bytes;

    uint xm = tid >> 3, xc = (tid & 7u) << 2;
    bool valid_m = xm < cnt;
    uint bk = valid_m ? bk_tg[xm] : 0u;
    uint input_row = GateUp ? bk >> 3 : bk;
    device const float* x = X + ulong(input_row) * p.K;
    uint m_tiles = cnt > 8u ? 2u : 1u;

    simdgroup_float8x8 acc[2][NTiles], acc_up[2];
    for (uint mi = 0u; mi < 2u; ++mi) {
        for (uint ni = 0u; ni < NTiles; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        if (GateUp) acc_up[mi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint ib = 0u; ib < n_blocks; ++ib) {
        MoEKVector<BlockBytes> block(wp + ib * BlockBytes);
        MoEKVector<BlockBytes> up_block(up + ib * BlockBytes);
        for (uint pair = 0u; pair < 4u; ++pair) {
            uint sub0 = BlockBytes == 210u ? ((pair >> 1) << 2) + (pair & 1u) : (pair << 1);
            uint sub1 = sub0 + (BlockBytes == 210u ? 2u : 1u);
            uint k0 = (ib << 8) + (sub0 << 5);
            uint k1 = (ib << 8) + (sub1 << 5);
            float4 xv0 = valid_m ? *(device const float4*)(x + k0 + xc) : float4(0.0f);
            float4 xv1 = valid_m ? *(device const float4*)(x + k1 + xc) : float4(0.0f);
            *(threadgroup half4*)(sx + xm * MOE_K_CSR_STRIDE + xc)       = half4(xv0);
            *(threadgroup half4*)(sx + xm * MOE_K_CSR_STRIDE + 32u + xc) = half4(xv1);

            float2 dm0 = block.factors(sub0, first_col);
            float2 dm1 = block.factors(sub1, first_col);
            float2 um0 = GateUp ? up_block.factors(sub0, first_col) : float2(0.0f);
            float2 um1 = GateUp ? up_block.factors(sub1, first_col) : float2(0.0f);
            #pragma unroll
            for (uint j = 0u; j < WeightCols; j += 4u) {
                uint col = first_col + j;
                uint i = wrow * MOE_K_CSR_STRIDE + col;
                half4 w0, w1;
                block.weights_pair_h(sub0, col, dm0, dm1, w0, w1);
                *(threadgroup half4*)(sw + i)       = w0;
                *(threadgroup half4*)(sw + i + 32u) = w1;
                if (GateUp) {
                    half4 u0, u1;
                    up_block.weights_pair_h(sub0, col, um0, um1, u0, u1);
                    *(threadgroup half4*)(su + i)       = u0;
                    *(threadgroup half4*)(su + i + 32u) = u1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 ma[2];
                simdgroup_load(ma[0], sx + kk, MOE_K_CSR_STRIDE, ulong2(0, 0), false);
                if (m_tiles == 2u) {
                    simdgroup_load(ma[1], sx + 8u * MOE_K_CSR_STRIDE + kk, MOE_K_CSR_STRIDE, ulong2(0, 0), false);
                }
                #pragma unroll
                for (uint ni = 0u; ni < NTiles; ++ni) {
                    uint offset = (sg_id * RowsPerSIMD + ni * 8u) * MOE_K_CSR_STRIDE + kk;
                    simdgroup_half8x8 mb;
                    simdgroup_load(mb, sw + offset, MOE_K_CSR_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][ni], ma[0], mb, acc[0][ni]);
                    if (m_tiles == 2u) simdgroup_multiply_accumulate(acc[1][ni], ma[1], mb, acc[1][ni]);
                    if (GateUp) {
                        simdgroup_load(mb, su + offset, MOE_K_CSR_STRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc_up[0], ma[0], mb, acc_up[0]);
                        if (m_tiles == 2u) simdgroup_multiply_accumulate(acc_up[1], ma[1], mb, acc_up[1]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    sc += sg_id * 64u;
    sc_up += sg_id * 64u;
    #pragma unroll
    for (uint ni = 0u; ni < NTiles; ++ni) {
        uint gn = n0 + sg_id * RowsPerSIMD + ni * 8u + (lane & 7u);
        #pragma unroll
        for (uint mi = 0u; mi < 2u; ++mi) {
            if (mi >= m_tiles) break;
            simdgroup_store(acc[mi][ni], sc, 8);
            if (GateUp) simdgroup_store(acc_up[mi], sc_up, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = lane; i < 64u; i += 32u) {
                uint token = mi * 8u + (i >> 3);
                if (gn < p.N && token < cnt) {
                    float value = sc[i];
                    if (GateUp) value = silu_f(value) * sc_up[i];
                    out[ulong(bk_tg[token]) * p.N + gn] = value;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void moe_gate_up_vec_q4k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const uint* sorted_bk [[buffer(3)]],
    device const MoETileCSR* tiles [[buffer(4)]],
    device float* H_out [[buffer(5)]],
    constant MoEParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MoETileCSR tile = tiles[p.B * 8u + tg_id.y];
    device const uint* entries = sorted_bk + tile.start;
    uint cnt = tile.cnt;
    uint4 bk(entries[0], entries[min(1u, cnt - 1u)], entries[min(2u, cnt - 1u)], entries[cnt - 1u]);
    ulong offset = ulong(tile.eid) * p.N * (p.K >> 8) * 144u;
    moe_k_vector_rows<144u, true>(W_gate + offset, W_up + offset, X, bk, cnt, H_out, p,
        (tg_id.x * 4u + sg_id) * 8u, 8u, p.K >> 8, lane);
}

kernel void moe_gate_up_csr_q4k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const uint* sorted_bk [[buffer(3)]],
    device const MoETileCSR* tiles [[buffer(4)]],
    device float* H_out [[buffer(5)]],
    constant MoEParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint bk[16];
    threadgroup union {
        struct { half sx[16 * MOE_K_CSR_STRIDE]; half sg[32 * MOE_K_CSR_STRIDE]; half su[32 * MOE_K_CSR_STRIDE]; } t;
        struct { float cg[4 * 64]; float cu[4 * 64]; } o;
    } smem;
    moe_k_csr<144u, true>(W_gate, W_up, X, sorted_bk, tiles[tg_id.y], H_out, p,
                          tg_id, tid, lane, sg_id, bk, smem.t.sx, smem.t.sg, smem.t.su, smem.o.cg, smem.o.cu);
}

kernel void moe_gate_up_vec_q5k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const uint* sorted_bk [[buffer(3)]],
    device const MoETileCSR* tiles [[buffer(4)]],
    device float* H_out [[buffer(5)]],
    constant MoEParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MoETileCSR tile = tiles[p.B * 8u + tg_id.y];
    device const uint* entries = sorted_bk + tile.start;
    uint cnt = tile.cnt;
    uint4 bk(entries[0], entries[min(1u, cnt - 1u)], entries[min(2u, cnt - 1u)], entries[cnt - 1u]);
    ulong offset = ulong(tile.eid) * p.N * (p.K >> 8) * 176u;
    moe_k_vector_rows<176u, true>(W_gate + offset, W_up + offset, X, bk, cnt, H_out, p,
        (tg_id.x * 4u + sg_id) * 8u, 8u, p.K >> 8, lane);
}

kernel void moe_gate_up_csr_q5k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const uint* sorted_bk [[buffer(3)]],
    device const MoETileCSR* tiles [[buffer(4)]],
    device float* H_out [[buffer(5)]],
    constant MoEParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint bk[16];
    threadgroup union {
        struct { half sx[16 * MOE_K_CSR_STRIDE]; half sg[32 * MOE_K_CSR_STRIDE]; half su[32 * MOE_K_CSR_STRIDE]; } t;
        struct { float cg[4 * 64]; float cu[4 * 64]; } o;
    } smem;
    moe_k_csr<176u, true>(W_gate, W_up, X, sorted_bk, tiles[tg_id.y], H_out, p,
                          tg_id, tid, lane, sg_id, bk, smem.t.sx, smem.t.sg, smem.t.su, smem.o.cg, smem.o.cu);
}

kernel void moe_gate_up_vec_q6k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const uint* sorted_bk [[buffer(3)]],
    device const MoETileCSR* tiles [[buffer(4)]],
    device float* H_out [[buffer(5)]],
    constant MoEParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MoETileCSR tile = tiles[p.B * 8u + tg_id.y];
    device const uint* entries = sorted_bk + tile.start;
    uint cnt = tile.cnt;
    uint4 bk(entries[0], entries[min(1u, cnt - 1u)], entries[min(2u, cnt - 1u)], entries[cnt - 1u]);
    ulong offset = ulong(tile.eid) * p.N * (p.K >> 8) * 210u;
    moe_k_vector_rows<210u, true>(W_gate + offset, W_up + offset, X, bk, cnt, H_out, p,
        (tg_id.x * 4u + sg_id) * 8u, 8u, p.K >> 8, lane);
}

kernel void moe_gate_up_csr_q6k(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device const uint* sorted_bk [[buffer(3)]],
    device const MoETileCSR* tiles [[buffer(4)]],
    device float* H_out [[buffer(5)]],
    constant MoEParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint bk[16];
    threadgroup union {
        struct { half sx[16 * MOE_K_CSR_STRIDE]; half sg[32 * MOE_K_CSR_STRIDE]; half su[32 * MOE_K_CSR_STRIDE]; } t;
        struct { float cg[4 * 64]; float cu[4 * 64]; } o;
    } smem;
    moe_k_csr<210u, true>(W_gate, W_up, X, sorted_bk, tiles[tg_id.y], H_out, p,
                          tg_id, tid, lane, sg_id, bk, smem.t.sx, smem.t.sg, smem.t.su, smem.o.cg, smem.o.cu);
}

kernel void moe_down_vec_q5k(
    device const uchar* W_down [[buffer(0)]],
    device const float* H_in [[buffer(1)]],
    device const uint* sorted_bk [[buffer(2)]],
    device const MoETileCSR* tiles [[buffer(3)]],
    device float* Y_part [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MoETileCSR tile = tiles[p.B * 8u + tg_id.y];
    device const uint* entries = sorted_bk + tile.start;
    uint cnt = tile.cnt;
    uint4 bk(entries[0], entries[min(1u, cnt - 1u)], entries[min(2u, cnt - 1u)], entries[cnt - 1u]);
    ulong offset = ulong(tile.eid) * p.N * (p.K >> 8) * 176u;
    moe_k_vector_rows<176u, false>(W_down + offset, W_down + offset, H_in, bk, cnt, Y_part, p,
        (tg_id.x * 4u + sg_id) * 16u, 16u, p.K >> 8, lane);
}

kernel void moe_down_csr_q5k(
    device const uchar* W_down [[buffer(0)]],
    device const float* H_in [[buffer(1)]],
    device const uint* sorted_bk [[buffer(2)]],
    device const MoETileCSR* tiles [[buffer(3)]],
    device float* Y_part [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint bk[16];
    threadgroup union {
        struct { half sh[16 * MOE_K_CSR_STRIDE]; half sw[64 * MOE_K_CSR_STRIDE]; } t;
        float sc[4 * 64];
    } smem;
    moe_k_csr<176u, false>(W_down, W_down, H_in, sorted_bk, tiles[tg_id.y], Y_part, p,
                           tg_id, tid, lane, sg_id, bk, smem.t.sh, smem.t.sw, smem.t.sw, smem.sc, smem.sc);
}

kernel void moe_down_vec_q6k(
    device const uchar* W_down [[buffer(0)]],
    device const float* H_in [[buffer(1)]],
    device const uint* sorted_bk [[buffer(2)]],
    device const MoETileCSR* tiles [[buffer(3)]],
    device float* Y_part [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    MoETileCSR tile = tiles[p.B * 8u + tg_id.y];
    device const uint* entries = sorted_bk + tile.start;
    uint cnt = tile.cnt;
    uint4 bk(entries[0], entries[min(1u, cnt - 1u)], entries[min(2u, cnt - 1u)], entries[cnt - 1u]);
    ulong offset = ulong(tile.eid) * p.N * (p.K >> 8) * 210u;
    moe_k_vector_rows<210u, false>(W_down + offset, W_down + offset, H_in, bk, cnt, Y_part, p,
        (tg_id.x * 4u + sg_id) * 16u, 16u, p.K >> 8, lane);
}

kernel void moe_down_csr_q6k(
    device const uchar* W_down [[buffer(0)]],
    device const float* H_in [[buffer(1)]],
    device const uint* sorted_bk [[buffer(2)]],
    device const MoETileCSR* tiles [[buffer(3)]],
    device float* Y_part [[buffer(4)]],
    constant MoEParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint bk[16];
    threadgroup union {
        struct { half sh[16 * MOE_K_CSR_STRIDE]; half sw[64 * MOE_K_CSR_STRIDE]; } t;
        float sc[4 * 64];
    } smem;
    moe_k_csr<210u, false>(W_down, W_down, H_in, sorted_bk, tiles[tg_id.y], Y_part, p,
                           tg_id, tid, lane, sg_id, bk, smem.t.sh, smem.t.sw, smem.t.sw, smem.sc, smem.sc);
}

// ============================================================================
// REGISTER-TILED GATED DELTANET PREFILL & MTP VERIFY (S_h stays in registers!)
// Grid: (n_v_heads=32, 8 row-tiles) = 256 TGs, TG: (32, 4, 1) = 128 threads
// Stages up to 8 tokens per barrier; contiguous float4/half4 loads & FP16 snaps.
// ============================================================================
// Phase 60: Deferred GDN state tape + lazy replay fold (eliminates 90-210 MB/step FP16 snap writes on B<=8 verify).
// Tape layout per layer (49,664 floats = 194 KB for up to 8 slots):
//   [0 .. 16383]       : kv[8, 16, 128]
//   [16384 .. 49151]   : v[8, 32, 128]
//   [49152 .. 49663]   : ba_eff[8, 64] where [0..31]=beta, [32..63]=decay
kernel void gdn_recurrent_prefill(
    device const float* conv_out [[buffer(0)]],
    device const float* ba [[buffer(1)]],
    device const float* ssm_dt [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device float* state [[buffer(4)]],
    device float* y_raw [[buffer(5)]],
    device half* state_snaps [[buffer(6)]],
    constant GDNParams& p [[buffer(7)]],
    device const float* tape_in [[buffer(8)]],
    device float* tape_out [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg_id.x;
    const uint j_base = tg_id.y * 16u;
    const uint kh = h % p.n_k_heads;
    const float q_scale = rsqrt(float(p.head_dim));
    const float dt_b = ssm_dt[h], a_val = ssm_a[h];

    device float* S_h = state + ulong(h) * 128ul * 128ul;
    const uint j0 = j_base + sg_id * 4u;
    const uint col4 = lane << 2;

    // Each lane owns the same four columns when reading and overwriting state.
    uint offset = j0 * 128u + col4;
    float4 r0, r1, r2, r3;
    if (p.restore_slot >= 0) {
        device const half4* s = (device const half4*)(state_snaps +
            (uint(p.restore_slot) * 32u + h) * 16384u + offset);
        r0 = float4(s[0]); r1 = float4(s[32]); r2 = float4(s[64]); r3 = float4(s[96]);
    } else {
        device const float4* s = (device const float4*)(S_h + offset);
        r0 = s[0]; r1 = s[32]; r2 = s[64]; r3 = s[96];
    }

    // Lazy FP32 replay of previous verify window's winning path directly from compact tape.
    if (p.replay_count > 0u) {
        for (uint rk = 0u; rk < p.replay_count; ++rk) {
            uint slot = (p.replay_path >> (4u * rk)) & 0xFu;
            float4 kv = *(device const float4*)(tape_in + (slot * 16u + kh) * 128u + col4);
            float4 v  = *(device const float4*)(tape_in + 16384u + (slot * 32u + h) * 128u + j0);
            float beta  = tape_in[49152u + slot * 64u + h];
            float decay = tape_in[49152u + slot * 64u + 32u + h];
            r0 *= decay; r0 += ((v.x - simd_sum(dot(r0, kv))) * beta) * kv;
            r1 *= decay; r1 += ((v.y - simd_sum(dot(r1, kv))) * beta) * kv;
            r2 *= decay; r2 += ((v.z - simd_sum(dot(r2, kv))) * beta) * kv;
            r3 *= decay; r3 += ((v.w - simd_sum(dot(r3, kv))) * beta) * kv;
        }
        if (p.tape_write != 0u) {
            // Commit S_0 back to S_h so tree branch replays and the next step read exact committed S_0.
            *(device float4*)(S_h + (j0 + 0u) * 128u + col4) = r0;
            *(device float4*)(S_h + (j0 + 1u) * 128u + col4) = r1;
            *(device float4*)(S_h + (j0 + 2u) * 128u + col4) = r2;
            *(device float4*)(S_h + (j0 + 3u) * 128u + col4) = r3;
        }
    }

    for (uint t = 0u; t < p.B; ++t) {
        if (p.tree_parents != 0u && t > 0u) {
            int par = tree_parent_of(p.tree_parents, int(t));
            if (par != int(t) - 1) {
                if (p.tape_write != 0u) {
                    uint anc[8];
                    uint n_anc = 0u;
                    int cur = par;
                    while (cur >= 0 && n_anc < 8u) {
                        anc[n_anc++] = uint(cur);
                        cur = tree_parent_of(p.tree_parents, cur);
                    }
                    device const float4* sb = (device const float4*)(S_h + offset);
                    r0 = sb[0]; r1 = sb[32]; r2 = sb[64]; r3 = sb[96];
                    for (int ai = int(n_anc) - 1; ai >= 0; --ai) {
                        uint at = anc[ai];
                        device const float* c_a = conv_out + ulong(at) * ulong(p.conv_dim);
                        float4 akv = *(device const float4*)(c_a + 2048u + kh * 128u + col4);
                        float4 av  = *(device const float4*)(c_a + 4096u + h * 128u + j0);
                        float abeta  = sigmoid_f(ba[at * 64u + h]);
                        float adecay = exp(softplus_f(ba[at * 64u + 32u + h] + dt_b) * a_val);
                        r0 *= adecay; r0 += ((av.x - simd_sum(dot(r0, akv))) * abeta) * akv;
                        r1 *= adecay; r1 += ((av.y - simd_sum(dot(r1, akv))) * abeta) * akv;
                        r2 *= adecay; r2 += ((av.z - simd_sum(dot(r2, akv))) * abeta) * akv;
                        r3 *= adecay; r3 += ((av.w - simd_sum(dot(r3, akv))) * abeta) * akv;
                    }
                } else {
                    device const half4* s = (device const half4*)(state_snaps +
                        (uint(par) * 32u + h) * 16384u + offset);
                    r0 = float4(s[0]); r1 = float4(s[32]); r2 = float4(s[64]); r3 = float4(s[96]);
                }
            }
        }
        device const float* c_t = conv_out + ulong(t) * ulong(p.conv_dim);
        float4 qv = *(device const float4*)(c_t + kh * 128u + col4);
        float4 kv = *(device const float4*)(c_t + 2048u + kh * 128u + col4);
        float4 v = *(device const float4*)(c_t + 4096u + h * 128u + j0);

        float beta = sigmoid_f(ba[t * 64u + h]);
        float decay = exp(softplus_f(ba[t * 64u + 32u + h] + dt_b) * a_val);

        if (p.tape_write != 0u) {
            if (tg_id.y == 0u && sg_id == 0u && h < p.n_k_heads) {
                *(device float4*)(tape_out + (t * 16u + h) * 128u + col4) = kv;
            }
            if (lane == 0u) {
                *(device float4*)(tape_out + 16384u + (t * 32u + h) * 128u + j0) = v;
            }
            if (tg_id.y == 0u && sg_id == 0u && lane == 0u) {
                tape_out[49152u + t * 64u + h] = beta;
                tape_out[49152u + t * 64u + 32u + h] = decay;
            }
        }

        r0 *= decay; r0 += ((v.x - simd_sum(dot(r0, kv))) * beta) * kv;
        float y0 = simd_sum(dot(r0, qv)) * q_scale;

        r1 *= decay; r1 += ((v.y - simd_sum(dot(r1, kv))) * beta) * kv;
        float y1 = simd_sum(dot(r1, qv)) * q_scale;

        r2 *= decay; r2 += ((v.z - simd_sum(dot(r2, kv))) * beta) * kv;
        float y2 = simd_sum(dot(r2, qv)) * q_scale;

        r3 *= decay; r3 += ((v.w - simd_sum(dot(r3, kv))) * beta) * kv;
        float y3 = simd_sum(dot(r3, qv)) * q_scale;

        if (p.tape_write == 0u && p.save_snaps > 0u && t + 1u < p.B && t % p.save_snaps == 0u) {
            ulong slot = ulong(t / p.save_snaps);
            device half* snap_h = state_snaps + (slot * 32ul + ulong(h)) * 128ul * 128ul;
            *(device half4*)(snap_h + (j0 + 0u) * 128u + col4) = half4(r0);
            *(device half4*)(snap_h + (j0 + 1u) * 128u + col4) = half4(r1);
            *(device half4*)(snap_h + (j0 + 2u) * 128u + col4) = half4(r2);
            *(device half4*)(snap_h + (j0 + 3u) * 128u + col4) = half4(r3);
        }
        if (lane == 0u) {
            device float* yp = y_raw + ulong(t) * 4096ul + ulong(h) * 128ul + j0;
            yp[0] = y0; yp[1] = y1; yp[2] = y2; yp[3] = y3;
        }
    }

    if (p.tape_write == 0u) {
        *(device float4*)(S_h + (j0 + 0u) * 128u + col4) = r0;
        *(device float4*)(S_h + (j0 + 1u) * 128u + col4) = r1;
        *(device float4*)(S_h + (j0 + 2u) * 128u + col4) = r2;
        *(device float4*)(S_h + (j0 + 3u) * 128u + col4) = r3;
    }
}

// Phase 60: Explicit end-of-turn fold of deferred GDN tape onto gdn_ssm_states.
kernel void gdn_tape_fold(
    device float* state [[buffer(0)]],
    device const float* tape_in [[buffer(1)]],
    constant uint2& replay_info [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg_id.x;
    const uint j0 = tg_id.y * 16u + sg_id * 4u;
    const uint kh = h & 15u;
    const uint col4 = lane << 2;
    device float* S_h = state + ulong(h) * 128ul * 128ul;
    uint offset = j0 * 128u + col4;
    device const float4* s = (device const float4*)(S_h + offset);
    float4 r0 = s[0], r1 = s[32], r2 = s[64], r3 = s[96];

    const uint cnt = replay_info.x;
    const uint path = replay_info.y;
    for (uint rk = 0u; rk < cnt; ++rk) {
        uint slot = (path >> (4u * rk)) & 0xFu;
        float4 kv = *(device const float4*)(tape_in + (slot * 16u + kh) * 128u + col4);
        float4 v  = *(device const float4*)(tape_in + 16384u + (slot * 32u + h) * 128u + j0);
        float beta  = tape_in[49152u + slot * 64u + h];
        float decay = tape_in[49152u + slot * 64u + 32u + h];
        r0 *= decay; r0 += ((v.x - simd_sum(dot(r0, kv))) * beta) * kv;
        r1 *= decay; r1 += ((v.y - simd_sum(dot(r1, kv))) * beta) * kv;
        r2 *= decay; r2 += ((v.z - simd_sum(dot(r2, kv))) * beta) * kv;
        r3 *= decay; r3 += ((v.w - simd_sum(dot(r3, kv))) * beta) * kv;
    }

    *(device float4*)(S_h + (j0 + 0u) * 128u + col4) = r0;
    *(device float4*)(S_h + (j0 + 1u) * 128u + col4) = r1;
    *(device float4*)(S_h + (j0 + 2u) * 128u + col4) = r2;
    *(device float4*)(S_h + (j0 + 3u) * 128u + col4) = r3;
}

// Phase 55: IA-DeltaNet (arXiv:2611.34985) — diagonal past-key covariance preconditioned write direction.
kernel void gdn_recurrent_prefill_ia(
    device const float* conv_out [[buffer(0)]],
    device const float* ba [[buffer(1)]],
    device const float* ssm_dt [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device float* state [[buffer(4)]],
    device float* y_raw [[buffer(5)]],
    device half* state_snaps [[buffer(6)]],
    constant GDNParams& p [[buffer(7)]],
    device float* ia_diag [[buffer(8)]],
    constant float& ia_lambda [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg_id.x;
    const uint j_base = tg_id.y * 16u;
    const uint kh = h % p.n_k_heads;
    const float q_scale = rsqrt(float(p.head_dim));
    const float dt_b = ssm_dt[h], a_val = ssm_a[h];

    device float* S_h = state + ulong(h) * 128ul * 128ul;
    const uint j0 = j_base + sg_id * 4u;
    const uint col4 = lane << 2;

    uint offset = j0 * 128u + col4;
    float4 r0, r1, r2, r3;
    if (p.restore_slot >= 0) {
        device const half4* s = (device const half4*)(state_snaps +
            (uint(p.restore_slot) * 32u + h) * 16384u + offset);
        r0 = float4(s[0]); r1 = float4(s[32]); r2 = float4(s[64]); r3 = float4(s[96]);
    } else {
        device const float4* s = (device const float4*)(S_h + offset);
        r0 = s[0]; r1 = s[32]; r2 = s[64]; r3 = s[96];
    }
    float4 d_diag = *(device const float4*)(ia_diag + ulong(h) * 128ul + col4);

    for (uint t = 0u; t < p.B; ++t) {
        if (p.tree_parents != 0u && t > 0u) {
            int par = tree_parent_of(p.tree_parents, int(t));
            if (par != int(t) - 1) {
                device const half4* s = (device const half4*)(state_snaps +
                    (uint(par) * 32u + h) * 16384u + offset);
                r0 = float4(s[0]); r1 = float4(s[32]); r2 = float4(s[64]); r3 = float4(s[96]);
            }
        }
        device const float* c_t = conv_out + ulong(t) * ulong(p.conv_dim);
        float4 qv = *(device const float4*)(c_t + kh * 128u + col4);
        float4 kv = *(device const float4*)(c_t + 2048u + kh * 128u + col4);
        float4 v = *(device const float4*)(c_t + 4096u + h * 128u + j0);

        float beta = sigmoid_f(ba[t * 64u + h]);
        float decay = exp(softplus_f(ba[t * 64u + 32u + h] + dt_b) * a_val);

        float4 wv = kv / (d_diag + ia_lambda);
        float kw = max(simd_sum(dot(kv, wv)), 1e-6f);
        float4 k_write = wv / kw;

        r0 *= decay; r0 += ((v.x - simd_sum(dot(r0, kv))) * beta) * k_write;
        float y0 = simd_sum(dot(r0, qv)) * q_scale;

        r1 *= decay; r1 += ((v.y - simd_sum(dot(r1, kv))) * beta) * k_write;
        float y1 = simd_sum(dot(r1, qv)) * q_scale;

        r2 *= decay; r2 += ((v.z - simd_sum(dot(r2, kv))) * beta) * k_write;
        float y2 = simd_sum(dot(r2, qv)) * q_scale;

        r3 *= decay; r3 += ((v.w - simd_sum(dot(r3, kv))) * beta) * k_write;
        float y3 = simd_sum(dot(r3, qv)) * q_scale;

        d_diag = d_diag * decay + kv * kv;

        if (p.save_snaps > 0u && t + 1u < p.B && t % p.save_snaps == 0u) {
            ulong slot = ulong(t / p.save_snaps);
            device half* snap_h = state_snaps + (slot * 32ul + ulong(h)) * 128ul * 128ul;
            *(device half4*)(snap_h + (j0 + 0u) * 128u + col4) = half4(r0);
            *(device half4*)(snap_h + (j0 + 1u) * 128u + col4) = half4(r1);
            *(device half4*)(snap_h + (j0 + 2u) * 128u + col4) = half4(r2);
            *(device half4*)(snap_h + (j0 + 3u) * 128u + col4) = half4(r3);
        }
        if (lane == 0u) {
            device float* yp = y_raw + ulong(t) * 4096ul + ulong(h) * 128ul + j0;
            yp[0] = y0; yp[1] = y1; yp[2] = y2; yp[3] = y3;
        }
    }

    *(device float4*)(S_h + (j0 + 0u) * 128u + col4) = r0;
    *(device float4*)(S_h + (j0 + 1u) * 128u + col4) = r1;
    *(device float4*)(S_h + (j0 + 2u) * 128u + col4) = r2;
    *(device float4*)(S_h + (j0 + 3u) * 128u + col4) = r3;
    if (tg_id.y == 0u && sg_id == 0u) {
        *(device float4*)(ia_diag + ulong(h) * 128ul + col4) = d_diag;
    }
}

// Per-head RMSNorm + sigmoid(z) gate for GDN prefill output (in-place on buf_gdn_out)
// Grid: (32, B, 1), TG: (128, 1, 1)
kernel void gdn_norm_gate(
    device float* y_io [[buffer(0)]],
    device const float* qkvz [[buffer(1)]],
    device const float* ssm_norm [[buffer(2)]],
    constant GDNParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, t = tg_id.y;
    uint qkvz_stride = p.conv_dim + p.n_v_heads * p.head_dim;
    device float* yp = y_io + ulong(t) * 4096ul + ulong(h) * 128ul;
    float yv = yp[tid];
    float ss = simd_sum(yv * yv);
    threadgroup float rbuf[4];
    if (lane == 0u) rbuf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum(lane < 4u ? rbuf[lane] : 0.0f);
        if (lane == 0u) rbuf[0] = rsqrt(tot / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z_val = qkvz[ulong(t) * ulong(qkvz_stride) + ulong(p.conv_dim) + ulong(h) * 128ul + tid];
    yp[tid] = yv * rbuf[0] * ssm_norm[tid] * sigmoid_f(z_val);
}

// Phase 54 (OXIL Decay-Sparse Affine GDN Composition + Fail-Closed DriftGuard)
// Accumulate per-head cumulative log-decay across a prefill chunk (only active when --stitch-cache is on).
// Grid: (1, 1, 1), TG: (32, 1, 1)
kernel void gdn_accum_log_decay(
    device const float* ba [[buffer(0)]],
    device const float* ssm_dt [[buffer(1)]],
    device const float* ssm_a [[buffer(2)]],
    device float* cum_log_decay [[buffer(3)]],
    constant uint& B [[buffer(4)]],
    uint h [[thread_index_in_threadgroup]])
{
    float dt_b = ssm_dt[h], a_val = ssm_a[h];
    float acc = 0.0f;
    for (uint t = 0u; t < B; ++t) {
        acc += softplus_f(ba[t * 64u + 32u + h] + dt_b) * a_val;
    }
    cum_log_decay[h] += acc;
}

// Probe relative L2 drift of gamma_h * (S_new(a0) - S_old(a0)) vs S_old(a1) per head.
// Grid: (32, 1, 1), TG: (128, 1, 1)
kernel void gdn_drift_probe(
    device const float* s_new [[buffer(0)]],
    device const half* s_old0 [[buffer(1)]],
    device const half* s_old1 [[buffer(2)]],
    device const float* gamma [[buffer(3)]],
    device float2* drift_out [[buffer(4)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    const ulong base = ulong(h) * 16384ul;
    const float g = gamma[h];
    float num = 0.0f, den = 0.0f;
    for (uint i = tid * 4u; i < 16384u; i += 512u) {
        float4 sn = *(device const float4*)(s_new + base + i);
        float4 so0 = float4(*(device const half4*)(s_old0 + base + i));
        float4 so1 = float4(*(device const half4*)(s_old1 + base + i));
        float4 gd = (sn - so0) * g;
        num += dot(gd, gd);
        den += dot(so1, so1);
    }
    num = simd_sum(num);
    den = simd_sum(den);
    threadgroup float sn_buf[4], sd_buf[4];
    if (lane == 0u) { sn_buf[sg_id] = num; sd_buf[sg_id] = den; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tn = simd_sum(lane < 4u ? sn_buf[lane] : 0.0f);
        float td = simd_sum(lane < 4u ? sd_buf[lane] : 0.0f);
        if (lane == 0u) drift_out[h] = float2(tn, td);
    }
}

// In-place decay-sparse affine GDN composition: S_new(a1) = S_old(a1) + gamma_h * (S_new(a0) - S_old(a0)).
// Grid: (32, 32, 1), TG: (128, 1, 1) -> each thread handles 1 float4 across 16384 elements/head.
kernel void gdn_affine_compose(
    device float* s_io [[buffer(0)]],
    device const half* s_old0 [[buffer(1)]],
    device const half* s_old1 [[buffer(2)]],
    device const float* gamma [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg_id.x;
    const uint idx4 = tg_id.y * 128u + tid;
    const ulong off = ulong(h) * 16384ul + ulong(idx4) * 4ul;
    const float g = gamma[h];
    float4 so1 = float4(*(device const half4*)(s_old1 + off));
    if (g > 0.0f) {
        float4 sn = *(device const float4*)(s_io + off);
        float4 so0 = float4(*(device const half4*)(s_old0 + off));
        *(device float4*)(s_io + off) = so1 + (sn - so0) * g;
    } else {
        *(device float4*)(s_io + off) = so1;
    }
}

// ============================================================================
// FP16 STATE PACK / UNPACK KERNELS FOR PREFIX CHECKPOINTS (~33 MB / slot!)
// ============================================================================
kernel void copy_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint i = gid * 4u;
    if (i + 3u < N) {
        float4 v = *(device const float4*)(src + i);
        *(device half4*)(dst + i) = half4(v);
    }
}

kernel void copy_f16_to_f32(
    device const half* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint i = gid * 4u;
    if (i + 3u < N) {
        half4 v = *(device const half4*)(src + i);
        *(device float4*)(dst + i) = float4(v);
    }
}

struct SteerParams { uint n_embd; float alpha; };

kernel void add_steer_vec_f4(
    device float* Y [[buffer(0)]],
    device const float* vec [[buffer(1)]],
    constant SteerParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x * 4u, b = gid.y;
    if (i + 3u < p.n_embd) {
        float4 y = *(device const float4*)(Y + b * p.n_embd + i);
        float4 v = *(device const float4*)(vec + i);
        *(device float4*)(Y + b * p.n_embd + i) = y + p.alpha * v;
    }
}

// ============================================================================
// DFLASH2 BLOCK-DIFFUSION SPECULATIVE DRAFTER KERNELS (ZERO-COPY BF16)
// ============================================================================
struct DFlashTapParams { uint B, n_embd, n_taps, tap_idx; };

kernel void dflash_capture_tap(
    device const float* mixed [[buffer(0)]],
    device float* taps [[buffer(1)]],
    constant DFlashTapParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x * 4u, b = gid.y;
    if (b < p.B && i + 3u < p.n_embd) {
        ulong dst_off = (ulong(b) * ulong(p.n_taps) + ulong(p.tap_idx)) * ulong(p.n_embd) + ulong(i);
        *(device float4*)(taps + dst_off) = *(device const float4*)(mixed + ulong(b) * ulong(p.n_embd) + ulong(i));
    }
}

kernel void rms_norm_bf16(
    device const float* X [[buffer(0)]],
    device const uchar* W_bf16 [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RMSParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.n_rows) return;
    device const float* xp = X + ulong(row) * ulong(p.dim);
    device float* yp = Y + ulong(row) * ulong(p.dim);
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = xp[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float s_ss[8];
    if (lane == 0u) s_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum(lane < 8u ? s_ss[lane] : 0.0f);
        if (lane == 0u) s_ss[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_ss[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        yp[i] = xp[i] * inv * read_bf16_aligned(W_bf16 + ulong(i) * 2ul);
    }
}

struct DFlashConvParams { uint B, H, num_groups, side, has_res; };

// 2-tap grouped causal dynamic convolution:
// y[t, c] = (has_res ? res[t, c] : 0) + sum_{j=0..1, t>=j} (base[side, j, c] + proj[t, side, j, c/16]) * x[t-j, c]
// Grid: (H / 128, B, 1), TG: (128, 1, 1)
kernel void dflash_grouped_conv(
    device const float* X [[buffer(0)]],
    device const float* proj [[buffer(1)]],      // [B, 2 * 2 * num_groups]
    device const uchar* base_bf16 [[buffer(2)]], // [2, 2, H] BF16
    device const float* res [[buffer(3)]],       // [B, H] (ignored if !has_res)
    device float* Y [[buffer(4)]],               // [B, H]
    constant DFlashConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, t = gid.y;
    if (c >= p.H || t >= p.B) return;
    uint g = c >> 4; // conv_group_size = 16
    uint proj_stride = 4u * p.num_groups;
    uint p_base = t * proj_stride + (p.side * 2u) * p.num_groups + g;
    uint b0_idx = (p.side * 2u) * p.H + c;
    uint b1_idx = (p.side * 2u + 1u) * p.H + c;
    float w0 = read_bf16_aligned(base_bf16 + ulong(b0_idx) * 2ul) + proj[p_base];
    float acc = w0 * X[ulong(t) * ulong(p.H) + c];
    if (t > 0u) {
        float w1 = read_bf16_aligned(base_bf16 + ulong(b1_idx) * 2ul) + proj[p_base + p.num_groups];
        acc += w1 * X[ulong(t - 1u) * ulong(p.H) + c];
    }
    if (p.has_res != 0u) acc += res[ulong(t) * ulong(p.H) + c];
    Y[ulong(t) * ulong(p.H) + c] = acc;
}

struct DFlashKVParams {
    uint N, n_q, n_kv, head_dim, start_pos, write_head, max_ctx;
    float rope_theta, eps;
};

// Context KV norm + NeoX RoPE (full head_dim=128) + circular ring store in FP16.
// Grid: (n_kv, N, 1), TG: (128, 1, 1)
kernel void dflash_ctx_kv_store(
    device const float* k_raw [[buffer(0)]],
    device const float* v_raw [[buffer(1)]],
    device const uchar* k_norm_bf16 [[buffer(2)]],
    device half* ring_k [[buffer(3)]], // [n_kv, max_ctx, 128]
    device half* ring_v [[buffer(4)]], // [n_kv, max_ctx, 128]
    constant DFlashKVParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, t = tg_id.y;
    if (h >= p.n_kv || t >= p.N) return;
    ulong src_off = (ulong(t) * ulong(p.n_kv) + ulong(h)) * 128ul + ulong(tid);
    float kv = k_raw[src_off];
    float vv = v_raw[src_off];

    float ss = simd_sum(kv * kv);
    threadgroup float s_ss[4], s_kn[128];
    if (lane == 0u) s_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum(lane < 4u ? s_ss[lane] : 0.0f);
        if (lane == 0u) s_ss[0] = rsqrt(tot / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_kn[tid] = kv * s_ss[0] * read_bf16_aligned(k_norm_bf16 + ulong(tid) * 2ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // NeoX RoPE on full head_dim=128 (pairs: i and i+64)
    uint pair = tid & 63u;
    float pos = float(p.start_pos + t);
    float inv_freq = 1.0f / pow(p.rope_theta, float(2u * pair) / 128.0f);
    float ang = pos * inv_freq;
    float cs = cos(ang), sn = sin(ang);
    float x0 = s_kn[pair], x1 = s_kn[pair + 64u];
    float k_rot = (tid < 64u) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);

    uint slot = (p.write_head + t) % p.max_ctx;
    ulong dst_off = (ulong(h) * ulong(p.max_ctx) + ulong(slot)) * 128ul + ulong(tid);
    ring_k[dst_off] = half(k_rot);
    ring_v[dst_off] = half(vv);
}

// Block Q/K norm + NeoX RoPE (full head_dim=128) + block K/V FP16 pack in ONE dispatch.
// Grid: (n_q + n_kv, B, 1), TG: (128, 1, 1)
kernel void dflash_block_qkv_prep(
    device const float* q_raw [[buffer(0)]],
    device const float* k_raw [[buffer(1)]],
    device const float* v_raw [[buffer(2)]],
    device const uchar* q_norm_bf16 [[buffer(3)]],
    device const uchar* k_norm_bf16 [[buffer(4)]],
    device float* q_rot_out [[buffer(5)]], // [B, n_q, 128]
    device half* k_blk_out [[buffer(6)]],  // [n_kv, B, 128]
    device half* v_blk_out [[buffer(7)]],  // [n_kv, B, 128]
    constant DFlashKVParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint idx = tg_id.x, t = tg_id.y;
    if (t >= p.N) return;
    bool is_q = (idx < p.n_q);
    uint h = is_q ? idx : (idx - p.n_q);
    float val = is_q ? q_raw[(ulong(t) * ulong(p.n_q) + ulong(h)) * 128ul + ulong(tid)]
                     : k_raw[(ulong(t) * ulong(p.n_kv) + ulong(h)) * 128ul + ulong(tid)];
    device const uchar* w_norm = is_q ? q_norm_bf16 : k_norm_bf16;

    float ss = simd_sum(val * val);
    threadgroup float s_ss[4], s_buf[128];
    if (lane == 0u) s_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum(lane < 4u ? s_ss[lane] : 0.0f);
        if (lane == 0u) s_ss[0] = rsqrt(tot / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_buf[tid] = val * s_ss[0] * read_bf16_aligned(w_norm + ulong(tid) * 2ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pair = tid & 63u;
    float pos = float(p.start_pos + t);
    float inv_freq = 1.0f / pow(p.rope_theta, float(2u * pair) / 128.0f);
    float ang = pos * inv_freq;
    float cs = cos(ang), sn = sin(ang);
    float x0 = s_buf[pair], x1 = s_buf[pair + 64u];
    float rot = (tid < 64u) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);

    if (is_q) {
        q_rot_out[(ulong(t) * ulong(p.n_q) + ulong(h)) * 128ul + ulong(tid)] = rot;
    } else {
        ulong dst = (ulong(h) * ulong(p.N) + ulong(t)) * 128ul + ulong(tid);
        k_blk_out[dst] = half(rot);
        v_blk_out[dst] = half(v_raw[(ulong(t) * ulong(p.n_kv) + ulong(h)) * 128ul + ulong(tid)]);
    }
}

struct DFlashAttnParams { uint B, n_head, n_kv, ctx_len, max_ctx; float kq_scale; };

// Barrier-free 8-SIMD split-KV causal sliding-window GQA attention (16 Q / 2 KV, head_dim=128).
// Grid: (n_head, B, 1), TG: (32, 8, 1)
kernel void dflash_ring_attn(
    device const float* q_rot [[buffer(0)]],  // [B, n_head, 128]
    device const half* ring_k [[buffer(1)]],  // [n_kv, max_ctx, 128]
    device const half* ring_v [[buffer(2)]],  // [n_kv, max_ctx, 128]
    device const half* k_blk [[buffer(3)]],   // [n_kv, B, 128]
    device const half* v_blk [[buffer(4)]],   // [n_kv, B, 128]
    device float* out [[buffer(5)]],          // [B, n_head * 128]
    constant DFlashAttnParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, b = tg_id.y;
    uint kv_h = h / (p.n_head / p.n_kv);
    device const float4* qp = (device const float4*)(q_rot + (ulong(b) * ulong(p.n_head) + ulong(h)) * 128ul);
    float4 qv = qp[lane] * p.kq_scale;

    float m_i = -INFINITY, l_i = 0.0f;
    float4 acc = float4(0.0f);

    device const half* rk_base = ring_k + ulong(kv_h) * ulong(p.max_ctx) * 128ul;
    device const half* rv_base = ring_v + ulong(kv_h) * ulong(p.max_ctx) * 128ul;
    for (uint t = sg_id; t < p.ctx_len; t += 8u) {
        half4 kv = ((device const half4*)(rk_base + ulong(t) * 128ul))[lane];
        half4 vv = ((device const half4*)(rv_base + ulong(t) * 128ul))[lane];
        float sc = simd_sum(dot(qv, float4(kv)));
        float m_new = max(m_i, sc);
        float alpha = exp(m_i - m_new);
        float w = exp(sc - m_new);
        acc = acc * alpha + w * float4(vv);
        l_i = l_i * alpha + w;
        m_i = m_new;
    }

    device const half* bk_base = k_blk + ulong(kv_h) * ulong(p.B) * 128ul;
    device const half* bv_base = v_blk + ulong(kv_h) * ulong(p.B) * 128ul;
    for (uint t = sg_id; t <= b; t += 8u) {
        half4 kv = ((device const half4*)(bk_base + ulong(t) * 128ul))[lane];
        half4 vv = ((device const half4*)(bv_base + ulong(t) * 128ul))[lane];
        float sc = simd_sum(dot(qv, float4(kv)));
        float m_new = max(m_i, sc);
        float alpha = exp(m_i - m_new);
        float w = exp(sc - m_new);
        acc = acc * alpha + w * float4(vv);
        l_i = l_i * alpha + w;
        m_i = m_new;
    }

    threadgroup float s_m[8], s_l[8], s_acc[8][128];
    if (lane == 0u) { s_m[sg_id] = m_i; s_l[sg_id] = l_i; }
    uint base_d = lane << 2;
    s_acc[sg_id][base_d + 0u] = acc.x;
    s_acc[sg_id][base_d + 1u] = acc.y;
    s_acc[sg_id][base_d + 2u] = acc.z;
    s_acc[sg_id][base_d + 3u] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < 4u) {
        uint dim = sg_id * 32u + lane;
        float gmax = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gmax = max(gmax, s_m[s]);
        float gsum = 0.0f, gacc = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            if (s_l[s] > 0.0f) {
                float sc = exp(s_m[s] - gmax);
                gsum += s_l[s] * sc;
                gacc += s_acc[s][dim] * sc;
            }
        }
        out[(ulong(b) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(dim)] = (gsum > 0.0f) ? (gacc / gsum) : 0.0f;
    }
}

// Keep the first 20 bytes in place; bind 24 bytes and use n_extra = 0 for the two-range scan.
struct DFlashTopKParams { uint S, V_main, V_tail, tail_start; float out_mul; uint n_extra; };

// Stage-1 Top-16 over 64 threadgroups per slot, one read per logit (up to 16 logits per thread).
// Grid: (64, S, 1), TG: (256, 1, 1)
kernel void dflash_topk16_part(
    device const float* logits_main [[buffer(0)]],
    device const float* logits_tail [[buffer(1)]],
    device float* part_val [[buffer(2)]], // [S, 64, 16]
    device uint* part_idx [[buffer(3)]],  // [S, 64, 16]
    constant DFlashTopKParams& p [[buffer(4)]],
    device const float* extra_logits [[buffer(5)]], // [S, n_extra]
    device const uint* extra_ids [[buffer(6)]], // distinct IDs outside main and tail
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint g = tg_id.x, s = tg_id.y;
    float lv[16];
    uint li[16];
    uint n_loc = 0u;
    uint tail_end = p.V_main + p.V_tail;
    uint start, end;
    if (p.n_extra == 0u && p.V_tail > 0u && g == 63u) {
        start = p.V_main;
        end = tail_end;
    } else {
        uint count = p.n_extra == 0u ? p.V_main : tail_end + p.n_extra;
        uint groups = (p.n_extra == 0u && p.V_tail > 0u) ? 63u : 64u;
        start = uint(ulong(count) * g / groups);
        end = uint(ulong(count) * (g + 1u) / groups);
    }

    for (uint idx = start + tid; idx < end && n_loc < 16u; idx += 256u) {
        float logit;
        uint id;
        if (idx < p.V_main) {
            logit = logits_main[ulong(s) * p.V_main + idx];
            id = idx;
        } else if (idx < tail_end) {
            uint j = idx - p.V_main;
            logit = logits_tail[ulong(s) * p.V_tail + j];
            id = p.tail_start + j;
        } else {
            uint e = idx - tail_end;
            logit = extra_logits[ulong(s) * p.n_extra + e];
            id = extra_ids[e];
        }
        lv[n_loc] = logit * p.out_mul;
        li[n_loc++] = id;
    }

    threadgroup float s_v[8];
    threadgroup uint s_i[8];
    threadgroup float g_bv;
    threadgroup uint g_bi;

    ulong out_base = (ulong(s) * 64ul + ulong(g)) * 16ul;
    for (uint k = 0u; k < 16u; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        uint bk = 0u;
        for (uint j = 0u; j < n_loc; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; bk = j; }
        }
        float sm = simd_max(bv);
        uint w_id;
        if (p.n_extra > 0u) {
            w_id = simd_min(bv == sm ? bi : 0xFFFFFFFFu);
        } else {
            uint wl = simd_min(bv == sm ? lane : 32u);
            w_id = simd_broadcast(bi, wl & 31u);
        }
        if (lane == 0u) { s_v[sg_id] = sm; s_i[sg_id] = w_id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float mv = (lane < 8u) ? s_v[lane] : -INFINITY;
            uint mi = (lane < 8u) ? s_i[lane] : 0xFFFFFFFFu;
            float gm = simd_max(mv);
            bool gwin = (mv == gm && lane < 8u);
            uint g_id = simd_min(gwin ? mi : 0xFFFFFFFFu);
            if (lane == 0u) { g_bv = gm; g_bi = g_id; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            part_val[out_base + k] = g_bv;
            part_idx[out_base + k] = g_bi;
        }
        if (n_loc > 0u && li[bk] == g_bi && lv[bk] == g_bv) {
            lv[bk] = -INFINITY;
            if (p.n_extra > 0u) li[bk] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Exact Stage-2 Top-16 merge over 64 * 16 = 1024 partial candidates -> globally sorted Top-16.
// Grid: (S, 1, 1), TG: (256, 1, 1)
kernel void dflash_topk16_final(
    device const float* part_val [[buffer(0)]], // [S, 1024]
    device const uint* part_idx [[buffer(1)]],  // [S, 1024]
    device uint* out_ids [[buffer(2)]],         // [S, 16]
    device float* out_vals [[buffer(3)]],       // [S, 16]
    constant DFlashTopKParams& p [[buffer(4)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    ulong in_base = ulong(s) * 1024ul;
    float lv[4];
    uint li[4];
    for (uint j = 0u; j < 4u; ++j) {
        lv[j] = part_val[in_base + j * 256u + tid];
        li[j] = part_idx[in_base + j * 256u + tid];
    }

    threadgroup float s_v[8];
    threadgroup uint s_i[8];
    threadgroup float g_bv;
    threadgroup uint g_bi;

    ulong out_base = ulong(s) * 16ul;
    for (uint k = 0u; k < 16u; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        uint bk = 0u;
        for (uint j = 0u; j < 4u; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; bk = j; }
        }
        float sm = simd_max(bv);
        bool win = (bv == sm);
        uint wl = simd_min(win ? lane : 32u);
        uint w_id = simd_broadcast(bi, wl & 31u);
        if (lane == 0u) { s_v[sg_id] = sm; s_i[sg_id] = w_id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float mv = (lane < 8u) ? s_v[lane] : -INFINITY;
            uint mi = (lane < 8u) ? s_i[lane] : 0xFFFFFFFFu;
            float gm = simd_max(mv);
            bool gwin = (mv == gm && lane < 8u);
            uint g_id = simd_min(gwin ? mi : 0xFFFFFFFFu);
            if (lane == 0u) { g_bv = gm; g_bi = g_id; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            out_ids[out_base + k] = g_bi;
            out_vals[out_base + k] = g_bv;
        }
        if (li[bk] == g_bi && lv[bk] == g_bv) {
            lv[bk] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct DFlashBilinearParams { uint S, top_k, rank, anchor_id; };

// Low-rank bilinear transition scorer: pair[s, i, j] = dot(pred_cb[pred_id] * h_proj[s], succ_cb[cand[s, j]])
// Grid: (16, S, 1), TG: (32, 4, 1)
kernel void dflash_bilinear_pair(
    device const uint* cand_ids [[buffer(0)]],      // [S, 16]
    device const float* h_proj [[buffer(1)]],       // [S, rank=256]
    device const uchar* pred_cb_bf16 [[buffer(2)]], // [V, 256] BF16
    device const uchar* succ_cb_bf16 [[buffer(3)]], // [V, 256] BF16
    device float* pair_out [[buffer(4)]],           // [S, 16, 16]
    constant DFlashBilinearParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint i = tg_id.x, s = tg_id.y;
    if (s >= p.S || i >= p.top_k) return;
    if (s == 0u && i > 0u) return; // slot 0 always transitions from anchor (prev_idx == 0)

    uint pred_id = (s == 0u) ? p.anchor_id : cand_ids[(s - 1u) * p.top_k + i];
    device const uchar* pred_row = pred_cb_bf16 + ulong(pred_id) * ulong(p.rank) * 2ul;
    device const float* hp = h_proj + ulong(s) * ulong(p.rank);

    threadgroup float pred_h[256];
    for (uint r = tid; r < p.rank; r += 128u) {
        pred_h[r] = read_bf16_aligned(pred_row + ulong(r) * 2ul) * hp[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 simdgroups each score 4 of the 16 successor candidates
    for (uint m = 0u; m < 4u; ++m) {
        uint j = sg_id * 4u + m;
        if (j >= p.top_k) break;
        uint succ_id = cand_ids[s * p.top_k + j];
        device const uchar* succ_row = succ_cb_bf16 + ulong(succ_id) * ulong(p.rank) * 2ul;
        float acc = 0.0f;
        for (uint r = lane; r < p.rank; r += 32u) {
            acc += pred_h[r] * read_bf16_aligned(succ_row + ulong(r) * 2ul);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            pair_out[(s * p.top_k + i) * p.top_k + j] = acc;
        }
    }
}
