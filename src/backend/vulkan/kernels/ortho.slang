// Vulkan 1.3 Generalized Orthogonal Transform Kernels:
//   - Full Kronecker Inner-DCT `R_K = H_{2^a} (x) DCT-II_q` (forward & inverse, with suh & zero-pad)
//   - Padded / inverse / block_size==1 block FWHT
//   - Strided Hadamard stage 2 for large `p2 > 4096` (`H_{b1} (x) H_{b2}`)
import numeric;
import vk_common;

static const uint kOrthoWgSize = 256u;
static const uint kOrthoMaxSmem = 4096u;
static const float kPi = 3.14159265358979323846f;

struct OrthoDctFwhtArgs {
    Ptr<float, Access.Read> x;
    Ptr<uint8_t, Access.Read> suh;
    Ptr<float> y;
    uint rows;
    uint x_cols;
    uint y_cols;
    uint p2;         // inner Hadamard size (<= 4096) for Inner-DCT, or outer b1 for strided pass
    uint q;          // odd DCT factor (1..512)
    uint b_stride;   // number of outer blocks b1 in stage 0 (1 when single-pass), or b2 in stage 1
    uint x_stride;
    uint y_stride;
    uint suh_mode;   // 0=none, 1=f32, 2=f16
    uint flags;      // bit 0: inverse, bit 1: block_mode, bit 2: defer_inv_suh
    uint block_size; // block size when block_mode != 0 (1, 16, 32, 64, 128, 256)
    float inv_sqrt;  // 1/sqrt(p2) or 1/sqrt(block_size)
    uint pad;
};

groupshared float s_ortho[kOrthoMaxSmem];
groupshared float s_dct_w[kFwhtMaxOddQ];

float ortho_load_suh(Ptr<uint8_t, Access.Read> suh, uint suh_mode, uint idx) {
    if (suh_mode == kFwhtSuhF32) {
        return Ptr<float, Access.Read>(suh)[idx];
    }
    if (suh_mode == kFwhtSuhF16) {
        return float(Ptr<half, Access.Read>(suh)[idx]);
    }
    return 1.0f;
}

void ortho_hadamard_smem(uint n_pow2, uint tid) {
    uint half_n = n_pow2 >> 1u;
    uint s = 0u;
    for (uint h = 1u; h < n_pow2; h <<= 1u, ++s) {
        uint mask = h - 1u;
        for (uint idx = tid; idx < half_n; idx += kOrthoWgSize) {
            uint blk = idx >> s;
            uint rem = idx & mask;
            uint i0 = (blk << (s + 1u)) + rem;
            uint i1 = i0 + h;
            float a = s_ortho[i0];
            float b = s_ortho[i1];
            s_ortho[i0] = a + b;
            s_ortho[i1] = a - b;
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_ortho_dct_fwht_f32(uniform OrthoDctFwhtArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint row = gid.y;
    uint tid = gtid.x;
    if (row >= a.rows) return;

    Ptr<float, Access.Read> xr = a.x + uint64_t(row) * uint64_t(a.x_stride);
    Ptr<float> yr = a.y + uint64_t(row) * uint64_t(a.y_stride);
    bool inverse = (a.flags & 1u) != 0u;
    bool block_mode = (a.flags & 2u) != 0u;
    bool defer_inv_suh = (a.flags & 4u) != 0u;

    if (block_mode) {
        // Handles block_size == 1 (suh scale + pad) and padded/inverse block FWHT (16..256).
        if (a.block_size == 1u) {
            uint col = gid.x * kOrthoWgSize + tid;
            if (col >= a.y_cols) return;
            float v = (col < a.x_cols) ? xr[col] : 0.0f;
            if (a.suh_mode != 0u && (inverse || col < a.x_cols)) {
                v *= ortho_load_suh(a.suh, a.suh_mode, col);
            }
            yr[col] = v;
            return;
        }
        // Each WG processes one block of size `block_size` (16..256).
        uint base = gid.x * a.block_size;
        if (tid < a.block_size) {
            uint col = base + tid;
            float v = (col < a.x_cols) ? xr[col] : 0.0f;
            if (!inverse && a.suh_mode != 0u && col < a.x_cols) {
                v *= ortho_load_suh(a.suh, a.suh_mode, col);
            }
            s_ortho[tid] = v;
        }
        GroupMemoryBarrierWithGroupSync();
        ortho_hadamard_smem(a.block_size, tid);
        if (tid < a.block_size) {
            uint col = base + tid;
            float v = s_ortho[tid] * a.inv_sqrt;
            if (inverse && a.suh_mode != 0u) {
                v *= ortho_load_suh(a.suh, a.suh_mode, col);
            }
            yr[col] = v;
        }
        return;
    }

    // Full Inner-DCT stage: gid.x = p_hi * q + m  (p_hi in 0..b_stride-1, m in 0..q-1).
    uint q = a.q;
    uint p_hi = gid.x / q;
    uint m = gid.x - p_hi * q;
    uint p_base = p_hi * a.p2;

    if (q == 1u) {
        for (uint p = tid; p < a.p2; p += kOrthoWgSize) {
            uint col = p_base + p;
            float v = (col < a.x_cols) ? xr[col] : 0.0f;
            if (!inverse && a.suh_mode != 0u && col < a.x_cols) {
                v *= ortho_load_suh(a.suh, a.suh_mode, col);
            }
            s_ortho[p] = v;
        }
    } else {
        float c0 = sqrt(1.0f / float(q));
        float c1 = sqrt(2.0f / float(q));
        float pi_over_2q = kPi / (2.0f * float(q));
        uint period = 4u * q;
        // Stage the q-element DCT weight row once in groupshared (zero inner-loop cos() calls!).
        bool cached_dct = (q <= kFwhtMaxOddQ);
        if (cached_dct) {
            if (!inverse) {
                float sc = (m == 0u) ? c0 : c1;
                for (uint n = tid; n < q; n += kOrthoWgSize) {
                    uint num = (m * (2u * n + 1u)) % period;
                    s_dct_w[n] = sc * cos(pi_over_2q * float(num));
                }
            } else {
                for (uint k = tid; k < q; k += kOrthoWgSize) {
                    if (k == 0u) {
                        s_dct_w[0] = c0;
                    } else {
                        uint num = (k * (2u * m + 1u)) % period;
                        s_dct_w[k] = c1 * cos(pi_over_2q * float(num));
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        for (uint p = tid; p < a.p2; p += kOrthoWgSize) {
            uint seg = (p_base + p) * q;
            float acc = 0.0f;
            if (!inverse) {
                float sc = (m == 0u) ? c0 : c1;
                for (uint n = 0u; n < q; ++n) {
                    uint col = seg + n;
                    if (col < a.x_cols) {
                        float xv = xr[col];
                        if (a.suh_mode != 0u) xv *= ortho_load_suh(a.suh, a.suh_mode, col);
                        float w = cached_dct ? s_dct_w[n] : (sc * cos(pi_over_2q * float((m * (2u * n + 1u)) % period)));
                        acc = fma(w, xv, acc);
                    }
                }
            } else {
                if (seg < a.x_cols) {
                    acc = (cached_dct ? s_dct_w[0] : c0) * xr[seg];
                }
                for (uint k = 1u; k < q; ++k) {
                    uint col = seg + k;
                    if (col < a.x_cols) {
                        float w = cached_dct ? s_dct_w[k] : (c1 * cos(pi_over_2q * float((k * (2u * m + 1u)) % period)));
                        acc = fma(w, xr[col], acc);
                    }
                }
            }
            s_ortho[p] = acc;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    ortho_hadamard_smem(a.p2, tid);

    for (uint p = tid; p < a.p2; p += kOrthoWgSize) {
        uint col = (p_base + p) * q + m;
        float outv = s_ortho[p] * a.inv_sqrt;
        if (inverse && !defer_inv_suh && a.suh_mode != 0u) {
            outv *= ortho_load_suh(a.suh, a.suh_mode, col);
        }
        yr[col] = outv;
    }
}

// Stage 2 for very wide `p2 > 4096`: outer Hadamard H_{b1} across stride `b2 * q`.
// Grid: `(b2 * q, rows, 1)` where `a.p2 == b1`, `a.b_stride == b2`, `a.q == q`.
[shader("compute")] [numthreads(256, 1, 1)]
void vk_ortho_hadamard_strided_f32(uniform OrthoDctFwhtArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint row = gid.y;
    uint tid = gtid.x;
    if (row >= a.rows) return;

    Ptr<float> yr = a.y + uint64_t(row) * uint64_t(a.y_stride);
    bool inverse = (a.flags & 1u) != 0u;
    uint stride = a.b_stride * a.q; // b2 * q
    uint offset = gid.x;            // p_lo * q + m

    for (uint p_hi = tid; p_hi < a.p2; p_hi += kOrthoWgSize) {
        s_ortho[p_hi] = yr[p_hi * stride + offset];
    }
    GroupMemoryBarrierWithGroupSync();

    ortho_hadamard_smem(a.p2, tid);

    for (uint p_hi = tid; p_hi < a.p2; p_hi += kOrthoWgSize) {
        uint col = p_hi * stride + offset;
        float outv = s_ortho[p_hi] * a.inv_sqrt;
        if (inverse && a.suh_mode != 0u) {
            outv *= ortho_load_suh(a.suh, a.suh_mode, col);
        }
        yr[col] = outv;
    }
}
