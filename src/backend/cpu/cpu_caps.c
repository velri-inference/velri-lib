#include "backend.h"
#include <stdatomic.h>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

#if defined(__x86_64__) || defined(_M_X64)
#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
static uint64_t read_xcr0(void) {
    return (uint64_t)_xgetbv(0);
}

static void detect_x86_features(cpu_isa_info *info) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    unsigned int max_leaf = 0;
#if defined(_MSC_VER)
    int r0[4] = {0};
    __cpuid(r0, 0);
    max_leaf = (unsigned int)r0[0];
    if (max_leaf < 1U) {
        return;
    }
    int r1[4] = {0};
    __cpuid(r1, 1);
    ecx = (unsigned int)r1[2];
    (void)eax; (void)ebx; (void)edx;
#else
    max_leaf = __get_cpuid_max(0, nullptr);
    if (max_leaf < 1U || !__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return;
    }
#endif
    bool osxsave = (ecx & (1U << 27)) != 0U;
    uint64_t xcr0 = osxsave ? read_xcr0() : 0U;
    bool ymm_os = (xcr0 & 0x6ULL) == 0x6ULL;
    bool zmm_os = (xcr0 & 0xE6ULL) == 0xE6ULL;

    if (ymm_os) {
        info->has_fma = (ecx & (1U << 12)) != 0U;
        info->has_f16c = (ecx & (1U << 29)) != 0U;
    }
    if (max_leaf < 7U) {
        return;
    }

#if defined(_MSC_VER)
    int r7[4] = {0};
    __cpuidex(r7, 7, 0);
    eax = (unsigned int)r7[0];
    ebx = (unsigned int)r7[1];
    ecx = (unsigned int)r7[2];
#else
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        return;
    }
#endif
    unsigned int max_leaf7_subleaf = eax;
    if (ymm_os) {
        info->has_avx2 = (ebx & (1U << 5)) != 0U;
    }
    if (zmm_os) {
        info->has_avx512f = (ebx & (1U << 16)) != 0U;
        info->has_avx512dq = (ebx & (1U << 17)) != 0U;
        info->has_avx512bw = (ebx & (1U << 30)) != 0U;
        info->has_avx512vl = (ebx & (1U << 31)) != 0U;
        info->has_avx512_vnni = (ecx & (1U << 11)) != 0U;
        if (max_leaf7_subleaf >= 1U) {
            unsigned int eax1 = 0U, ebx1 = 0U, ecx1 = 0U, edx1 = 0U;
#if defined(_MSC_VER)
            int r71[4] = {0};
            __cpuidex(r71, 7, 1);
            eax1 = (unsigned int)r71[0];
            (void)ebx1; (void)ecx1; (void)edx1;
#else
            if (__get_cpuid_count(7, 1, &eax1, &ebx1, &ecx1, &edx1))
#endif
            {
                info->has_avx512_bf16 = info->has_avx512f && info->has_avx512bw &&
                                        info->has_avx512vl && ((eax1 & (1U << 5)) != 0U);
            }
        }
    }
}
#endif

static cpu_isa_info g_info;
static atomic_int g_init_state = 0;

static void init_cpu_info_once(void) {
    if (atomic_load_explicit(&g_init_state, memory_order_acquire) == 2) {
        return;
    }
    int expected = 0;
    if (!atomic_compare_exchange_strong_explicit(&g_init_state, &expected, 1, memory_order_acq_rel,
                                                 memory_order_acquire)) {
        while (atomic_load_explicit(&g_init_state, memory_order_acquire) != 2) {
            velri_os_cpu_relax();
        }
        return;
    }

    cpu_isa_info info = {0};
    info.hardware_threads = velri_os_hardware_threads();
#if defined(__x86_64__) || defined(_M_X64)
    detect_x86_features(&info);
#endif

    g_info = info;
    atomic_store_explicit(&g_init_state, 2, memory_order_release);
}

const cpu_isa_info *velri_cpu_caps_info(void) {
    init_cpu_info_once();
    return &g_info;
}

bool velri_cpu_caps_variant_supported(cpu_isa_variant variant) {
#if VELRI_X86_VARIANTS
    const cpu_isa_info *c = velri_cpu_caps_info();
#endif
    switch (variant) {
    case CPU_ISA_AUTO:
    case CPU_ISA_BASE:
        return true;
#if VELRI_X86_VARIANTS
    case CPU_ISA_AVX2:
        return c->has_avx2 && c->has_fma && c->has_f16c;
    case CPU_ISA_AVX512:
        return c->has_avx2 && c->has_avx512f && c->has_avx512bw && c->has_avx512dq &&
               c->has_avx512vl && c->has_fma && c->has_f16c;
#endif
    default:
        return false;
    }
}

cpu_isa_variant velri_cpu_caps_resolve_variant(cpu_isa_variant variant) {
    if (variant != CPU_ISA_AUTO) {
        return variant;
    }
#if VELRI_X86_VARIANTS
    if (velri_cpu_caps_variant_supported(CPU_ISA_AVX512)) {
        return CPU_ISA_AVX512;
    }
    if (velri_cpu_caps_variant_supported(CPU_ISA_AVX2)) {
        return CPU_ISA_AVX2;
    }
#endif
    return CPU_ISA_BASE;
}

const char *velri_cpu_caps_variant_name(cpu_isa_variant variant) {
    switch (variant) {
    case CPU_ISA_AVX512:
        return velri_cpu_caps_info()->has_avx512_vnni ? "avx512-vnni" : "avx512";
    case CPU_ISA_AVX2:
        return "avx2";
    case CPU_ISA_BASE:
        return "base";
    default:
        return "auto";
    }
}
