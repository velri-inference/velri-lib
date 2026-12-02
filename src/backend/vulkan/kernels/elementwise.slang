// Pure MatOp Vulkan Elementwise kernels: Activations, Axpby, Mul, Mask, Softmax, FWHT, QuantizeRow.
import numeric;
import activations;
import reductions;
import vk_common;

struct ActivationArgs {
    Ptr<float, Access.Read> x;
    Ptr<float> y;
    uint count;
    float clamp_limit;
    uint grid_x;
    uint pad;
};

void activation_gpu_impl<A : IActivation>(ActivationArgs a, uint tid) {
    uint n4 = (a.count + 3u) >> 2u;
    uint stride = (a.grid_x > 0u ? a.grid_x : 1u) * kRowWgSize;
    bool aligned = is_ptr_aligned16(a.x) && is_ptr_aligned16(a.y);
    for (uint t = tid; t < n4; t += stride) {
        uint base = t << 2u;
        if (base + 4u <= a.count && aligned) {
            float4 v = apply_symmetric_clamp4(load_a16(Ptr<float4, Access.Read>(a.x) + t), a.clamp_limit);
            store_a16(Ptr<float4>(a.y) + t, apply_act4<A>(v));
        } else {
            uint end = min(base + 4u, a.count);
            for (uint i = base; i < end; ++i) a.y[i] = A::apply(apply_symmetric_clamp(a.x[i], a.clamp_limit));
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_activation_silu_f32(uniform ActivationArgs a, uint3 tid : SV_DispatchThreadID) {
    activation_gpu_impl<ActSiLU>(a, tid.x);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_activation_gelu_f32(uniform ActivationArgs a, uint3 tid : SV_DispatchThreadID) {
    activation_gpu_impl<ActGeluTanh>(a, tid.x);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_activation_gelu_exact_f32(uniform ActivationArgs a, uint3 tid : SV_DispatchThreadID) {
    activation_gpu_impl<ActGeluExact>(a, tid.x);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_activation_relu_f32(uniform ActivationArgs a, uint3 tid : SV_DispatchThreadID) {
    activation_gpu_impl<ActReLU>(a, tid.x);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_activation_relu2_f32(uniform ActivationArgs a, uint3 tid : SV_DispatchThreadID) {
    activation_gpu_impl<ActReLU2>(a, tid.x);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_activation_identity_f32(uniform ActivationArgs a, uint3 tid : SV_DispatchThreadID) {
    activation_gpu_impl<ActIdentity>(a, tid.x);
}

struct VecAxpbyArgs {
    Ptr<float, Access.Read> a;
    Ptr<float, Access.Read> b;
    Ptr<float> y;
    uint count;
    float alpha;
    float beta;
    uint has_b;
    uint grid_x;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_vec_axpby_f32(uniform VecAxpbyArgs p, uint3 tid : SV_DispatchThreadID) {
    uint n4 = (p.count + 3u) >> 2u;
    uint stride = (p.grid_x > 0u ? p.grid_x : 1u) * kRowWgSize;
    bool aligned = is_ptr_aligned16(p.a) && is_ptr_aligned16(p.y) &&
                   ((p.has_b == 0u) || is_ptr_aligned16(p.b));
    for (uint t = tid.x; t < n4; t += stride) {
        uint base = t << 2u;
        if (base + 4u <= p.count && aligned) {
            float4 outv = float4(p.alpha) * load_a16(Ptr<float4, Access.Read>(p.a) + t);
            if (p.has_b != 0u) outv = fma(float4(p.beta), load_a16(Ptr<float4, Access.Read>(p.b) + t), outv);
            store_a16(Ptr<float4>(p.y) + t, outv);
        } else {
            uint end = min(base + 4u, p.count);
            for (uint i = base; i < end; ++i) {
                float v = p.alpha * p.a[i];
                if (p.has_b != 0u) v = fma(p.beta, p.b[i], v);
                p.y[i] = v;
            }
        }
    }
}

struct VecMulArgs {
    Ptr<float, Access.Read> a;
    Ptr<float, Access.Read> b;
    Ptr<float> y;
    uint count;
    uint grid_x;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_vec_mul_f32(uniform VecMulArgs p, uint3 tid : SV_DispatchThreadID) {
    uint n4 = (p.count + 3u) >> 2u;
    uint stride = (p.grid_x > 0u ? p.grid_x : 1u) * kRowWgSize;
    bool aligned = is_ptr_aligned16(p.a) && is_ptr_aligned16(p.b) && is_ptr_aligned16(p.y);
    for (uint t = tid.x; t < n4; t += stride) {
        uint base = t << 2u;
        if (base + 4u <= p.count && aligned) {
            float4 av = load_a16(Ptr<float4, Access.Read>(p.a) + t);
            float4 bv = load_a16(Ptr<float4, Access.Read>(p.b) + t);
            store_a16(Ptr<float4>(p.y) + t, av * bv);
        } else {
            uint end = min(base + 4u, p.count);
            for (uint i = base; i < end; ++i) p.y[i] = p.a[i] * p.b[i];
        }
    }
}

struct MaskArgs {
    Ptr<float, Access.Read> x;
    Ptr<float> y;
    uint active_t;
    uint n_heads;
    uint kv_end;
    uint kv_pos;
    uint sliding_window;
    uint causal;
    uint x_t_stride;
    uint x_h_stride;
    uint y_t_stride;
    uint y_h_stride;
    uint grid_x;
    uint pad;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_mask_f32(uniform MaskArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint h = gid.y;
    uint t = gid.z;
    if (h >= a.n_heads || t >= a.active_t) return;
    uint stride = (a.grid_x > 0u ? a.grid_x : 1u) * kRowWgSize;
    uint is_causal = a.causal & 1u;
    uint is_ring = a.causal & 2u;
    uint total_kv = (is_ring != 0u) ? (a.kv_pos + a.active_t) : a.kv_end;
    uint q_pos = a.kv_pos + t;
    uint max_j = (is_causal != 0u)
                     ? uint(min(uint64_t(q_pos) + 1ull, uint64_t(total_kv)))
                     : total_kv;
    uint min_j = (a.sliding_window > 0u && max_j > a.sliding_window)
                     ? (max_j - a.sliding_window)
                     : 0u;
    uint64_t x_row = uint64_t(t) * uint64_t(a.x_t_stride) + uint64_t(h) * uint64_t(a.x_h_stride);
    uint64_t y_row = uint64_t(t) * uint64_t(a.y_t_stride) + uint64_t(h) * uint64_t(a.y_h_stride);
    for (uint k = gid.x * kRowWgSize + gtid.x; k < a.kv_end; k += stride) {
        uint logical_k = k;
        if (is_ring != 0u && total_kv > a.kv_end) {
            uint rem = total_kv % a.kv_end;
            uint base = total_kv - rem;
            logical_k = (k < rem) ? (base + k) : (base - a.kv_end + k);
        }
        bool masked = (logical_k < min_j) || (logical_k >= max_j);
        a.y[y_row + uint64_t(k)] = masked ? kNegInfSentinel : a.x[x_row + uint64_t(k)];
    }
}

struct SoftmaxArgs {
    Ptr<float, Access.Read> x;
    Ptr<float> y;
    uint rows;
    uint cols;
    uint x_stride;
    uint y_stride;
    uint t_count;
    uint x_t_stride;
    uint y_t_stride;
    uint grid_x;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_softmax_f32(uniform SoftmaxArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint t = gid.y;
    uint tid = gtid.x;
    if (t >= a.t_count) return;
    uint step = a.grid_x > 0u ? a.grid_x : a.rows;
    for (uint row = gid.x; row < a.rows; row += step) {
        Ptr<float, Access.Read> xr = a.x + uint64_t(t) * uint64_t(a.x_t_stride) + uint64_t(row) * uint64_t(a.x_stride);
        Ptr<float> yr = a.y + uint64_t(t) * uint64_t(a.y_t_stride) + uint64_t(row) * uint64_t(a.y_stride);

        bool aligned = ((a.cols & 3u) == 0u) && is_ptr_aligned16(xr) && is_ptr_aligned16(yr);
        if (aligned) {
            uint n4 = a.cols >> 2u;
            Ptr<float4, Access.Read> xr4 = Ptr<float4, Access.Read>(xr);
            Ptr<float4> yr4 = Ptr<float4>(yr);

            if (a.cols <= kRowRegCacheMaxDim) {
                float4 reg[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
                float local_max = kNegInfSentinel;
                [ForceUnroll] for (uint s = 0u; s < 4u; ++s) {
                    uint idx = s * kRowWgSize + tid;
                    if (idx < n4) {
                        float4 v = load_a16(xr4 + idx);
                        reg[s] = v;
                        local_max = max(local_max, max(max(v.x, v.y), max(v.z, v.w)));
                    }
                }
                float row_max = wg_reduce_max(local_max, tid, kRowWgSize);
                if (!(row_max > kNegInfCutoff)) {
                    [ForceUnroll] for (uint s = 0u; s < 4u; ++s) {
                        uint idx = s * kRowWgSize + tid;
                        if (idx < n4) store_a16(yr4 + idx, float4(0.0f));
                    }
                    continue;
                }

                float local_sum = 0.0f;
                [ForceUnroll] for (uint s = 0u; s < 4u; ++s) {
                    uint idx = s * kRowWgSize + tid;
                    if (idx < n4) {
                        float4 v = reg[s];
                        float4 e = float4(
                            (v.x > kNegInfCutoff) ? fast_expf(v.x - row_max) : 0.0f,
                            (v.y > kNegInfCutoff) ? fast_expf(v.y - row_max) : 0.0f,
                            (v.z > kNegInfCutoff) ? fast_expf(v.z - row_max) : 0.0f,
                            (v.w > kNegInfCutoff) ? fast_expf(v.w - row_max) : 0.0f);
                        reg[s] = e;
                        local_sum += e.x + e.y + e.z + e.w;
                    }
                }
                float total_sum = wg_reduce_sum(local_sum, tid, kRowWgSize);
                float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;

                [ForceUnroll] for (uint s = 0u; s < 4u; ++s) {
                    uint idx = s * kRowWgSize + tid;
                    if (idx < n4) store_a16(yr4 + idx, reg[s] * inv_sum);
                }
                continue;
            }

            // Vectorized 128-bit 3-pass path for cols > 4096 (e.g. 128k/152k/262k vocab).
            float local_max = kNegInfSentinel;
            for (uint idx = tid; idx < n4; idx += kRowWgSize) {
                float4 v = load_a16(xr4 + idx);
                local_max = max(local_max, max(max(v.x, v.y), max(v.z, v.w)));
            }
            float row_max = wg_reduce_max(local_max, tid, kRowWgSize);
            if (!(row_max > kNegInfCutoff)) {
                for (uint idx = tid; idx < n4; idx += kRowWgSize) store_a16(yr4 + idx, float4(0.0f));
                continue;
            }
            float local_sum = 0.0f;
            for (uint idx = tid; idx < n4; idx += kRowWgSize) {
                float4 v = load_a16(xr4 + idx);
                float4 e = float4(
                    (v.x > kNegInfCutoff) ? fast_expf(v.x - row_max) : 0.0f,
                    (v.y > kNegInfCutoff) ? fast_expf(v.y - row_max) : 0.0f,
                    (v.z > kNegInfCutoff) ? fast_expf(v.z - row_max) : 0.0f,
                    (v.w > kNegInfCutoff) ? fast_expf(v.w - row_max) : 0.0f);
                store_a16(yr4 + idx, e);
                local_sum += e.x + e.y + e.z + e.w;
            }
            float total_sum = wg_reduce_sum(local_sum, tid, kRowWgSize);
            float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
            Ptr<float4, Access.Read> yr4_r = Ptr<float4, Access.Read>(yr);
            for (uint idx = tid; idx < n4; idx += kRowWgSize) {
                store_a16(yr4 + idx, load_a16(yr4_r + idx) * inv_sum);
            }
            continue;
        }

        float local_max = kNegInfSentinel;
        for (uint c = tid; c < a.cols; c += kRowWgSize) {
            local_max = max(local_max, xr[c]);
        }
        float row_max = wg_reduce_max(local_max, tid, kRowWgSize);
        if (!(row_max > kNegInfCutoff)) {
            for (uint c = tid; c < a.cols; c += kRowWgSize) yr[c] = 0.0f;
            continue;
        }

        float local_sum = 0.0f;
        for (uint c = tid; c < a.cols; c += kRowWgSize) {
            float v = xr[c];
            float e = (v > kNegInfCutoff) ? fast_expf(v - row_max) : 0.0f;
            yr[c] = e;
            local_sum += e;
        }
        float total_sum = wg_reduce_sum(local_sum, tid, kRowWgSize);
        float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
        for (uint c = tid; c < a.cols; c += kRowWgSize) {
            yr[c] *= inv_sum;
        }
    }
}

// ============================================================================
// Normalized FWHT (subgroup-size agnostic: works on SIMD8/16, Wave32, Wave64)
// ============================================================================
struct FwhtArgs {
    Ptr<float, Access.Read> x;
    Ptr<uint8_t, Access.Read> suh;
    Ptr<float> y;
    uint rows;
    uint cols;
    uint block_size;
    uint x_stride;
    uint y_stride;
    uint suh_mode; // 0=none, 1=f32, 2=f16
    float inv_sqrt_b;
    uint pad;
};

groupshared float4 s_fwht[kRowWgSize];

float4 fwht_stage(float4 v, uint tid, uint lane, uint lane_cnt, uint bit) {
    if (bit < lane_cnt) {
        float4 p = WaveReadLaneAt(v, lane ^ bit);
        return ((lane & bit) == 0u) ? (v + p) : (p - v);
    }
    s_fwht[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    float4 p = s_fwht[tid ^ bit];
    GroupMemoryBarrierWithGroupSync();
    return ((tid & bit) == 0u) ? (v + p) : (p - v);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_fwht_f32(uniform FwhtArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint row = gid.y;
    uint tid = gtid.x;
    if (row >= a.rows) return;
    uint elem0 = gid.x * (kRowWgSize * 4u) + tid * 4u;
    Ptr<float, Access.Read> xr = a.x + uint64_t(row) * uint64_t(a.x_stride);
    Ptr<float> yr = a.y + uint64_t(row) * uint64_t(a.y_stride);

    float4 v = float4(0.0f);
    bool active = (elem0 < a.cols);
    if (active) {
        v = load_f32x4_maybe_a16(xr + elem0);
        if (a.suh_mode == 1u) {
            Ptr<float, Access.Read> sf = Ptr<float, Access.Read>(a.suh);
            v *= load_f32x4_maybe_a16(sf + elem0);
        } else if (a.suh_mode == 2u) {
            Ptr<half, Access.Read> sh = Ptr<half, Access.Read>(a.suh);
            v *= float4(float(sh[elem0]), float(sh[elem0 + 1u]), float(sh[elem0 + 2u]), float(sh[elem0 + 3u]));
        }
        v = hadamard4(v);
    }

    uint lane = WaveGetLaneIndex();
    uint lane_cnt = WaveGetLaneCount();
    v = fwht_stage(v, tid, lane, lane_cnt, 1u);
    v = fwht_stage(v, tid, lane, lane_cnt, 2u);
    if (a.block_size >= 32u)  v = fwht_stage(v, tid, lane, lane_cnt, 4u);
    if (a.block_size >= 64u)  v = fwht_stage(v, tid, lane, lane_cnt, 8u);
    if (a.block_size >= 128u) v = fwht_stage(v, tid, lane, lane_cnt, 16u);
    if (a.block_size >= 256u) v = fwht_stage(v, tid, lane, lane_cnt, 32u);

    if (active) {
        store_f32x4_maybe_a16(yr + elem0, v * a.inv_sqrt_b);
    }
}

// ============================================================================
// Parallel Dynamic Symmetric Row Quantization (F32 -> I8)
// ============================================================================
struct QuantizeRowArgs {
    Ptr<float, Access.Read> x;
    Ptr<int8_t> x_i8;
    Ptr<float> scale_out;
    uint rows;
    uint k;
    uint x_stride;
    uint xi8_stride;
    uint grid_x;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_quantize_row_f32_i8(uniform QuantizeRowArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint tid = gtid.x;
    uint step = a.grid_x > 0u ? a.grid_x : a.rows;
    for (uint row = gid.x; row < a.rows; row += step) {
        Ptr<float, Access.Read> xr = a.x + uint64_t(row) * uint64_t(a.x_stride);
        Ptr<int8_t> qr = a.x_i8 + uint64_t(row) * uint64_t(a.xi8_stride);

        bool aligned = ((a.k & 3u) == 0u) && is_ptr_aligned16(xr) && is_ptr_aligned4(qr);
        // Cache up to 6144 elements in registers (covers 2048 & 5632) with a single WG barrier.
        static const uint chunks = 6u;
        if (aligned) {
            uint n4 = a.k >> 2u;
            Ptr<float4, Access.Read> xr4 = Ptr<float4, Access.Read>(xr);
            Ptr<uint> qr4 = Ptr<uint>(qr);
            if (n4 <= chunks * kRowWgSize) {
                float4 reg[chunks];
                [ForceUnroll] for (uint s = 0u; s < chunks; ++s) reg[s] = float4(0.0f);
                float local_max = 0.0f;
                [ForceUnroll] for (uint s = 0u; s < chunks; ++s) {
                    uint idx = s * kRowWgSize + tid;
                    if (idx < n4) {
                        float4 v = load_a16(xr4 + idx);
                        reg[s] = v;
                        float4 av = abs(v);
                        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
                    }
                }
                float amax = wg_reduce_max(local_max, tid, kRowWgSize);
                float scale, inv_scale;
                compute_sym_i8_scale(amax, scale, inv_scale);
                if (tid == 0u) a.scale_out[row] = scale;
                [ForceUnroll] for (uint s = 0u; s < chunks; ++s) {
                    uint idx = s * kRowWgSize + tid;
                    if (idx < n4) qr4[idx] = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(reg[s] * inv_scale);
                }
                continue;
            }
            float local_max = 0.0f;
            for (uint idx = tid; idx < n4; idx += kRowWgSize) {
                float4 av = abs(load_a16(xr4 + idx));
                local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
            }
            float amax = wg_reduce_max(local_max, tid, kRowWgSize);
            float scale, inv_scale;
            compute_sym_i8_scale(amax, scale, inv_scale);
            if (tid == 0u) a.scale_out[row] = scale;
            for (uint idx = tid; idx < n4; idx += kRowWgSize) {
                qr4[idx] = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(load_a16(xr4 + idx) * inv_scale);
            }
            continue;
        }

        float local_max = 0.0f;
        for (uint c = tid; c < a.k; c += kRowWgSize) {
            local_max = max(local_max, abs(xr[c]));
        }
        float amax = wg_reduce_max(local_max, tid, kRowWgSize);
        float scale, inv_scale;
        compute_sym_i8_scale(amax, scale, inv_scale);
        if (tid == 0u) a.scale_out[row] = scale;
        if (inv_scale == 0.0f) {
            for (uint c = tid; c < a.k; c += kRowWgSize) qr[c] = int8_t(0);
        } else {
            for (uint c = tid; c < a.k; c += kRowWgSize) qr[c] = quantize_sym_i8(xr[c], inv_scale);
        }
    }
}

// ============================================================================
// Device-Side 2-Stage Greedy Argmax (Exact NaN/+INF/-INF & Lowest-Index Ties)
// ============================================================================
struct ArgmaxArgs {
    Ptr<float, Access.Read> x;
    Ptr<uint> out_buf; // 4 uints per entry: [val_bits, index, bad_flag, pad]
    uint count;
    uint stage;        // 0 = raw float[count] -> gx partials; 1 = reduce count partials -> 1 final
    uint grid_x;
    uint pad;
};

groupshared float s_am_val[kRowWgSize];
groupshared uint s_am_idx[kRowWgSize];
groupshared uint s_am_bad[kRowWgSize];

void argmax_consider(float v, uint idx, inout float best_val, inout uint best_idx, inout uint bad) {
    uint bits = asuint(v);
    uint abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u || bits == 0x7F800000u) {
        bad = 1u;
        return;
    }
    if (v > best_val || (v == best_val && idx < best_idx)) {
        best_val = v;
        best_idx = idx;
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_argmax_f32(uniform ArgmaxArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint tid = gtid.x;
    float neg_inf = asfloat(0xFF800000u);
    float best_val = neg_inf;
    uint best_idx = 0xFFFFFFFFu;
    uint bad = 0u;

    if (a.stage == 0u) {
        uint gx = a.grid_x > 0u ? a.grid_x : 1u;
        uint n4 = a.count >> 2u;
        if (is_ptr_aligned16(a.x) && n4 > 0u) {
            Ptr<float4, Access.Read> x4 = Ptr<float4, Access.Read>(a.x);
            uint stride4 = gx * kRowWgSize;
            for (uint t = gid.x * kRowWgSize + tid; t < n4; t += stride4) {
                float4 v = load_a16(x4 + t);
                uint b = t << 2u;
                argmax_consider(v.x, b + 0u, best_val, best_idx, bad);
                argmax_consider(v.y, b + 1u, best_val, best_idx, bad);
                argmax_consider(v.z, b + 2u, best_val, best_idx, bad);
                argmax_consider(v.w, b + 3u, best_val, best_idx, bad);
            }
            if (gid.x == 0u) {
                uint tail = (n4 << 2u) + tid;
                if (tail < a.count) {
                    argmax_consider(a.x[tail], tail, best_val, best_idx, bad);
                }
            }
        } else {
            uint stride = gx * kRowWgSize;
            for (uint i = gid.x * kRowWgSize + tid; i < a.count; i += stride) {
                argmax_consider(a.x[i], i, best_val, best_idx, bad);
            }
        }
    } else {
        Ptr<uint, Access.Read> in_u = Ptr<uint, Access.Read>(a.x);
        for (uint i = tid; i < a.count; i += kRowWgSize) {
            uint b = i * 4u;
            uint pb = in_u[b + 2u];
            if (pb != 0u) {
                bad = 1u;
            } else {
                argmax_consider(asfloat(in_u[b + 0u]), in_u[b + 1u], best_val, best_idx, bad);
            }
        }
    }

    s_am_val[tid] = best_val;
    s_am_idx[tid] = best_idx;
    s_am_bad[tid] = bad;
    GroupMemoryBarrierWithGroupSync();

    [ForceUnroll] for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            uint ob = s_am_bad[tid + off];
            s_am_bad[tid] |= ob;
            float ov = s_am_val[tid + off];
            uint oi = s_am_idx[tid + off];
            float cv = s_am_val[tid];
            uint ci = s_am_idx[tid];
            if (ov > cv || (ov == cv && oi < ci)) {
                s_am_val[tid] = ov;
                s_am_idx[tid] = oi;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u) {
        uint dst = (a.stage == 0u ? gid.x : 0u) * 4u;
        a.out_buf[dst + 0u] = asuint(s_am_val[0]);
        a.out_buf[dst + 1u] = s_am_idx[0];
        a.out_buf[dst + 2u] = s_am_bad[0];
        a.out_buf[dst + 3u] = 0u;
    }
}
