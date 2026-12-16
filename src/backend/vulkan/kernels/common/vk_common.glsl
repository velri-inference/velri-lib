#ifndef VELRI_VK_COMMON_GLSL
#define VELRI_VK_COMMON_GLSL

/*
 * Shared Vulkan GLSL 460 BDA load/store helpers, capability-gated extensions,
 * F16/BF16 pack/unpack, INT8 quantization, Hadamard, RoPE, and tile swizzling.
 *
 * Capability hygiene: callers define ONLY the VK_NEED_* macros they require
 * BEFORE `#include "vk_common.glsl"` so baseline F32 shaders emit zero extra
 * SPIR-V capabilities.
 */

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_ARB_gpu_shader_int64 : require

#if defined(VK_NEED_F16) || defined(VK_NEED_INT16)
#extension GL_EXT_shader_16bit_storage : require
#endif
#ifdef VK_NEED_F16
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#endif
#ifdef VK_NEED_INT16
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#endif
#ifdef VK_NEED_INT8
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#endif
#ifdef VK_NEED_INT_DOT
#extension GL_EXT_integer_dot_product : require
#endif
#ifdef VK_NEED_COOPMAT
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#endif
#ifdef VK_NEED_BF16
#extension GL_EXT_bfloat16 : require
#endif
#if defined(VK_NEED_SUBGROUP_SMEM_BARRIER) && !defined(VK_NEED_COOPMAT)
#extension GL_KHR_memory_scope_semantics : require
#endif
#if defined(VK_NEED_SUBGROUP) || defined(VK_NEED_SUBGROUP_ARITH) ||                                \
    defined(VK_NEED_SUBGROUP_SHUFFLE) || defined(VK_NEED_SUBGROUP_VOTE)
#extension GL_KHR_shader_subgroup_basic : require
#endif
#ifdef VK_NEED_SUBGROUP_ARITH
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif
#ifdef VK_NEED_SUBGROUP_SHUFFLE
#extension GL_KHR_shader_subgroup_shuffle : require
#endif
#ifdef VK_NEED_SUBGROUP_VOTE
#extension GL_KHR_shader_subgroup_vote : require
#endif

#include "math_constants.h"
#include "vk_constants.h"
#include "vk_abi_types.h"

const uint kRowWgSize = 256u;
const uint kRowRegCacheMaxDim = 4096u;
const uint kGemvWgSize = 128u;

/* ---- Typed BDA Buffer References ---- */

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer PtrF32RO { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer PtrF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer PtrF32v4RO { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PtrF32v4 { vec4 v[]; };

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer PtrU32RO { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer PtrU32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer PtrI32RO { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer PtrI32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer PtrU32v2RO { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer PtrU32v2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer PtrU32v4RO { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PtrU32v4 { uvec4 v[]; };

#ifdef VK_NEED_INT16
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer PtrU16RO { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer PtrU16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer PtrU16v4RO { u16vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer PtrU16v4 { u16vec4 v[]; };
#endif

#ifdef VK_NEED_F16
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer PtrF16RO { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer PtrF16 { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer PtrF16v4RO { f16vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer PtrF16v4 { f16vec4 v[]; };
#endif

#ifdef VK_NEED_INT8
layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer PtrI8RO { int8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer PtrI8 { int8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer PtrU8RO { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer PtrU8 { uint8_t v[]; };
#endif

/* ---- Synchronization ---- */

void wg_barrier() {
    memoryBarrierShared();
    barrier();
}

#if defined(VK_NEED_SUBGROUP_SMEM_BARRIER) || defined(VK_NEED_COOPMAT)
void subgroup_smem_barrier() {
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                   gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
}
#endif

/* ---- Alignment & 128-Bit Coalesced Load/Store Helpers ---- */

bool is_ptr_aligned16(uint64_t addr) {
    return (uint(addr) & 15u) == 0u;
}

bool is_ptr_aligned8(uint64_t addr) {
    return (uint(addr) & 7u) == 0u;
}

bool is_ptr_aligned4(uint64_t addr) {
    return (uint(addr) & 3u) == 0u;
}

vec4 load_f32x4_a16(uint64_t addr) {
    return PtrF32v4RO(addr).v[0];
}

void store_f32x4_a16(uint64_t addr, vec4 val) {
    PtrF32v4(addr).v[0] = val;
}

uvec4 load_u32x4_a16(uint64_t addr) {
    return PtrU32v4RO(addr).v[0];
}

void store_u32x4_a16(uint64_t addr, uvec4 val) {
    PtrU32v4(addr).v[0] = val;
}

vec4 load_f32x4_maybe_a16(uint64_t addr) {
    if (is_ptr_aligned16(addr)) {
        return PtrF32v4RO(addr).v[0];
    }
    PtrF32RO p = PtrF32RO(addr);
    return vec4(p.v[0], p.v[1], p.v[2], p.v[3]);
}

void store_f32x4_maybe_a16(uint64_t addr, vec4 val) {
    if (is_ptr_aligned16(addr)) {
        PtrF32v4(addr).v[0] = val;
    } else {
        PtrF32 p = PtrF32(addr);
        p.v[0] = val.x;
        p.v[1] = val.y;
        p.v[2] = val.z;
        p.v[3] = val.w;
    }
}

void copy_f32_chunk4(uint64_t src, uint64_t dst, uint chunk_idx, uint dim) {
    uint base = chunk_idx << 2u;
    if (base + 4u <= dim && is_ptr_aligned16(src) && is_ptr_aligned16(dst)) {
        PtrF32v4(dst).v[chunk_idx] = PtrF32v4RO(src).v[chunk_idx];
    } else {
        uint end = min(base + 4u, dim);
        PtrF32RO sp = PtrF32RO(src);
        PtrF32 dp = PtrF32(dst);
        for (uint c = base; c < end; ++c) {
            dp.v[c] = sp.v[c];
        }
    }
}

void zero_f32_chunk4(uint64_t dst, uint chunk_idx, uint dim) {
    uint base = chunk_idx << 2u;
    if (base + 4u <= dim && is_ptr_aligned16(dst)) {
        PtrF32v4(dst).v[chunk_idx] = vec4(0.0f);
    } else {
        uint end = min(base + 4u, dim);
        PtrF32 dp = PtrF32(dst);
        for (uint c = base; c < end; ++c) {
            dp.v[c] = 0.0f;
        }
    }
}

/* ---- Captured-Graph Step-Parameter Safe Uniform Loads ---- */

uint step_word_or(uint64_t step_addr, uint index, uint fallback, uint64_t read_only_f32_addr) {
    uint64_t word_addr =
        (step_addr != 0ul) ? (step_addr + uint64_t(index) * 4ul) : read_only_f32_addr;
    uint value = PtrU32RO(word_addr).v[0];
    return (step_addr != 0ul) ? value : fallback;
}

#ifdef VK_NEED_INT16
uint step_word_or_u16(uint64_t step_addr, uint index, uint fallback, uint64_t read_only_u16_addr) {
    uint64_t lo_addr =
        (step_addr != 0ul) ? (step_addr + uint64_t(index << 1u) * 2ul) : read_only_u16_addr;
    uint64_t hi_addr =
        (step_addr != 0ul) ? (step_addr + uint64_t((index << 1u) + 1u) * 2ul) : read_only_u16_addr;
    uint lo = uint(PtrU16RO(lo_addr).v[0]);
    uint hi = uint(PtrU16RO(hi_addr).v[0]);
    return (step_addr != 0ul) ? (lo | (hi << 16u)) : fallback;
}
#endif

/* ---- Capability-Free F16 / BF16 Pack & Unpack ---- */

float bf16_to_f32(uint h) {
    return uintBitsToFloat(h << 16u);
}

uint f32_to_bf16_u32(float x) {
    uint bits = floatBitsToUint(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;
    }
    uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return (bits + rounding) >> 16u;
}

void unpack_bf16x8_u4(uvec4 r, out vec4 lo, out vec4 hi) {
    lo = vec4(uintBitsToFloat((r.x & 0xFFFFu) << 16u), uintBitsToFloat(r.x & 0xFFFF0000u),
              uintBitsToFloat((r.y & 0xFFFFu) << 16u), uintBitsToFloat(r.y & 0xFFFF0000u));
    hi = vec4(uintBitsToFloat((r.z & 0xFFFFu) << 16u), uintBitsToFloat(r.z & 0xFFFF0000u),
              uintBitsToFloat((r.w & 0xFFFFu) << 16u), uintBitsToFloat(r.w & 0xFFFF0000u));
}

uvec4 pack_bf16x8_u4(vec4 lo, vec4 hi) {
    uint x = f32_to_bf16_u32(lo.x) | (f32_to_bf16_u32(lo.y) << 16u);
    uint y = f32_to_bf16_u32(lo.z) | (f32_to_bf16_u32(lo.w) << 16u);
    uint z = f32_to_bf16_u32(hi.x) | (f32_to_bf16_u32(hi.y) << 16u);
    uint w = f32_to_bf16_u32(hi.z) | (f32_to_bf16_u32(hi.w) << 16u);
    return uvec4(x, y, z, w);
}

void unpack_f16x8_u4(uvec4 r, out vec4 lo, out vec4 hi) {
    lo = vec4(unpackHalf2x16(r.x), unpackHalf2x16(r.y));
    hi = vec4(unpackHalf2x16(r.z), unpackHalf2x16(r.w));
}

uvec4 pack_f16x8_u4(vec4 lo, vec4 hi) {
    return uvec4(packHalf2x16(lo.xy), packHalf2x16(lo.zw),
                 packHalf2x16(hi.xy), packHalf2x16(hi.zw));
}

float f16_bits_to_f32(uint h) {
    return unpackHalf2x16(h).x;
}

uint f32_to_f16_bits(float x) {
    return packHalf2x16(vec2(x, 0.0f)) & 0xFFFFu;
}

vec4 load_w4_typed(uint64_t row_bytes, uint i4, uint w_fmt) {
    if (w_fmt == 0u) {
        return PtrF32v4RO(row_bytes).v[i4];
    }
    uvec2 raw = PtrU32v2RO(row_bytes).v[i4];
    if (w_fmt == 1u) {
        return vec4(unpackHalf2x16(raw.x), unpackHalf2x16(raw.y));
    }
    return vec4(uintBitsToFloat((raw.x & 0xFFFFu) << 16u), uintBitsToFloat(raw.x & 0xFFFF0000u),
                uintBitsToFloat((raw.y & 0xFFFFu) << 16u), uintBitsToFloat(raw.y & 0xFFFF0000u));
}

/* ---- Symmetric INT8 Quantization & Packed Dot Product ---- */

float max4(vec4 v) {
    return max(max(v.x, v.y), max(v.z, v.w));
}

void compute_sym_i8_scale(float amax, out float scale, out float inv_scale) {
    if (amax >= VELRI_MATH_SYM_I8_EPS) {
        scale = amax / VELRI_MATH_SYM_I8_MAX_Q;
        inv_scale = VELRI_MATH_SYM_I8_MAX_Q / amax;
    } else if (amax > 0.0f) {
        scale = max(amax / VELRI_MATH_SYM_I8_MAX_Q, VELRI_MATH_SYM_I8_MIN_SCALE);
        inv_scale = 1.0f / scale;
    } else {
        scale = 1.0f;
        inv_scale = 0.0f;
    }
}

#ifdef VK_NEED_INT8
int8_t quantize_sym_i8(float v, float inv_scale) {
    float r = roundEven(v * inv_scale);
    float t = (r < -VELRI_MATH_SYM_I8_MAX_Q) ? -VELRI_MATH_SYM_I8_MAX_Q : r;
    float c = (t > VELRI_MATH_SYM_I8_MAX_Q) ? VELRI_MATH_SYM_I8_MAX_Q : t;
    return int8_t(int(c));
}
#endif

uint pack_i8x4_scaled(vec4 scaled) {
    vec4 s = clamp(roundEven(scaled), vec4(-VELRI_MATH_SYM_I8_MAX_Q), vec4(VELRI_MATH_SYM_I8_MAX_Q));
    uint b0 = uint(int(s.x)) & 0xFFu;
    uint b1 = uint(int(s.y)) & 0xFFu;
    uint b2 = uint(int(s.z)) & 0xFFu;
    uint b3 = uint(int(s.w)) & 0xFFu;
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

#ifdef VK_NEED_INT_DOT
int dot_i8x16(uvec4 x, uvec4 w, int acc) {
    acc += dotPacked4x8EXT(int(x.x), int(w.x));
    acc += dotPacked4x8EXT(int(x.y), int(w.y));
    acc += dotPacked4x8EXT(int(x.z), int(w.z));
    return acc + dotPacked4x8EXT(int(x.w), int(w.w));
}
#endif

/* ---- Hadamard, RoPE, and Tile Swizzle Primitives ---- */

vec4 hadamard4(vec4 v) {
    float t0 = v.x + v.y;
    float t1 = v.x - v.y;
    float t2 = v.z + v.w;
    float t3 = v.z - v.w;
    return vec4(t0 + t2, t1 + t3, t0 - t2, t1 - t3);
}

void rope_rotate_pair(float x0, float x1, float c, float s, out float y0, out float y1) {
    y0 = x0 * c - x1 * s;
    y1 = x1 * c + x0 * s;
}

void rope_rotate_pair4(vec4 x0, vec4 x1, vec4 c, vec4 s, out vec4 y0, out vec4 y1) {
    y0 = x0 * c - x1 * s;
    y1 = x1 * c + x0 * s;
}

/* Evaluate RoPE (cos, sin) either from precomputed [max_ctx, half_rot] tables (`!freq_mode`)
 * or on the fly (`freq_mode`) from split turns [2, half_rot] (12-bit exact hi + 24-bit lo)
 * + meta [1, 2] ({af, shift}). Splitting integer `p_u` into two 12-bit integers makes
 * `p_hi * hi` and `p_lo * hi` exact 24-bit F32 products even without hardware FMA (e.g.
 * llvmpipe / mobile GPUs), keeping abs error < 3e-5 at 1M+ tokens in pure F32. */
void vk_rope_eval_cs(uint64_t cos_base, uint64_t sin_base, uint64_t tok_pos, uint half_rot,
                     uint pair, bool freq_mode, out float c, out float s) {
    if (!freq_mode) {
        uint64_t off = tok_pos * uint64_t(half_rot) * 4ul;
        c = PtrF32RO(cos_base + off).v[pair];
        s = PtrF32RO(sin_base + off).v[pair];
    } else {
        PtrF32RO meta = PtrF32RO(sin_base);
        float af = meta.v[0];
        uint64_t shift = uint64_t(max(meta.v[1], 0.0f));
        uint p_u = uint((tok_pos >= shift) ? (tok_pos - shift) : 0ul);
        PtrF32RO fp = PtrF32RO(cos_base);
        float hi = fp.v[pair];
        float lo = fp.v[half_rot + pair];
        float p_lo = float(p_u & 4095u);
        float p_hi = float(p_u & ~4095u);
        float t1 = p_hi * hi;
        t1 -= round(t1);
        float t2 = p_lo * hi;
        t2 -= round(t2);
        float t3 = float(p_u) * lo;
        t3 -= round(t3);
        float frac = t1 + t2 + t3;
        frac -= round(frac);
        float angle = frac * 6.283185307179586f;
        c = cos(angle) * af;
        s = sin(angle) * af;
    }
}

uvec2 swizzle_tile_rows(uvec3 gid, uint grid_x, uint grid_y, uint swiz) {
    uint linear = gid.y * grid_x + gid.x;
    uint tiles_per_grp = swiz * grid_x;
    uint grp = linear / tiles_per_grp;
    uint rem = linear - grp * tiles_per_grp;
    uint first_y = grp * swiz;
    uint grp_h = min(swiz, grid_y - first_y);
    return uvec2(rem / grp_h, first_y + (rem % grp_h));
}

uvec2 swizzle_tile_2d(uvec3 gid, uint grid_x, uint grid_y) {
    return swizzle_tile_rows(gid, grid_x, grid_y, 8u);
}

#endif /* VELRI_VK_COMMON_GLSL */
