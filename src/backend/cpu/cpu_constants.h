#ifndef VELRI_CPU_CONSTANTS_H
#define VELRI_CPU_CONSTANTS_H

/* Single source of truth for CPU backend execution constants. */

#define VELRI_CPU_SCRATCH_BYTES               (256u * 1024u)
#define VELRI_CPU_GEMV_ROW_THRESHOLD          4u
#define VELRI_CPU_LINEAR_FLAG_STREAM_WEIGHTS  (1u << 4u)
#define VELRI_CPU_LINEAR_FLAG_ALIGNED_WEIGHTS (1u << 5u)

#endif /* VELRI_CPU_CONSTANTS_H */
