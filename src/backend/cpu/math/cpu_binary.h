#ifndef TEN_CPU_BINARY_H
#define TEN_CPU_BINARY_H

#include <stddef.h>

#include "ten/ten_status.h"
#include "ten/ten_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  TEN_CPU_ADD,
  TEN_CPU_SUB,
  TEN_CPU_MUL,
  TEN_CPU_DIV,
  TEN_CPU_BINARY_OP_COUNT
} TenMathOps;

/*
 * out = a <op> b over numel contiguous elements.
 *
 * Contract:
 * - out_dtype must equal promotion_table[a_dtype][b_dtype]
 *   (TT_ERR_DTYPE_MISMATCH otherwise).
 * - Operands are converted to out_dtype, then the op runs in out_dtype.
 * - Integer results: overflow/underflow -> TT_ERR_OVERFLOW; integer divide
 *   by zero -> TT_ERR_OUT_OF_RANGE; MIN / -1 -> TT_ERR_OVERFLOW. On any
 *   error, out is left unchanged.
 * - Float/complex results follow IEEE 754; complex division uses Smith's
 *   algorithm.
 * - out may equal a or b exactly (in-place). Partial overlap is undefined
 *   and must be rejected by core (TT_ERR_ALIASING).
 * - Shape, stride, offset and device handling belong to core.
 */
Ten_Status cpu_binary(TenMathOps op, void *out, DataType out_dtype,
                      const void *a, DataType a_dtype, const void *b,
                      DataType b_dtype, size_t numel);

#ifdef __cplusplus
}
#endif

#endif /* TEN_CPU_BINARY_H */
