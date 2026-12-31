
#ifndef TEN_CUDA_OPS_H
#define TEN_CUDA_OPS_H

#include <stddef.h>
#include <stdint.h>

#include "internal/ten_backend.h"
#include "ten/ten_status.h"
#include "ten/ten_tensor.h"

/*
 * CUDA-supported primitive dtypes.
 *
 * X arguments:
 *   ENUM: DataType enumerator
 *   TYPE: corresponding C/C++ storage type
 */
#define CUDA_DTYPE_LIST(X, ...)                                                \
  X(I8, int8_t, __VA_ARGS__)                                                   \
  X(I16, int16_t, __VA_ARGS__)                                                 \
  X(I32, int32_t, __VA_ARGS__)                                                 \
  X(I64, int64_t, __VA_ARGS__)                                                 \
  X(U8, uint8_t, __VA_ARGS__)                                                  \
  X(U16, uint16_t, __VA_ARGS__)                                                \
  X(U32, uint32_t, __VA_ARGS__)                                                \
  X(U64, uint64_t, __VA_ARGS__)                                                \
  X(F32, float, __VA_ARGS__)                                                   \
  X(F64, double, __VA_ARGS__)

#define CUDA_DTYPE_LIST_SCALAR_UNION_RESOLVER(X, ...)                          \
  X(I8, i8, __VA_ARGS__)                                                       \
  X(I16, i16, __VA_ARGS__)                                                     \
  X(I32, i32, __VA_ARGS__)                                                     \
  X(I64, i64, __VA_ARGS__)                                                     \
  X(U8, u8, __VA_ARGS__)                                                       \
  X(U16, u16, __VA_ARGS__)                                                     \
  X(U32, u32, __VA_ARGS__)                                                     \
  X(U64, u64, __VA_ARGS__)                                                     \
  X(F32, f32, __VA_ARGS__)                                                     \
  X(F64, f64, __VA_ARGS__)

/*
 * CUDA backend interface.
 *
 * These functions are callable from the C11 core.
 */

#ifdef __cplusplus
extern "C" {
#endif

Ten_Status cuda_add(TensorStorage *dst, const TensorStorage *a,
                    const TensorStorage *b, size_t numel);

Ten_Status cuda_sub(TensorStorage *dst, const TensorStorage *a,
                    const TensorStorage *b, size_t numel);

Ten_Status cuda_mul(TensorStorage *dst, const TensorStorage *a,
                    const TensorStorage *b, size_t numel);

Ten_Status cuda_div(TensorStorage *dst, const TensorStorage *a,
                    const TensorStorage *b, size_t numel);

Ten_Status cuda_matmul(TensorStorage *dst, const TensorStorage *a,
                       const TensorStorage *b, i64 rows, i64 cols, i64 inner,
                       DataType dtype);

/* Scalar operations */

Ten_Status cuda_add_scalar(TensorStorage *dst, const TensorStorage *src,
                           size_t numel, Ten_Scalar scalar);

Ten_Status cuda_sub_scalar(TensorStorage *dst, const TensorStorage *src,
                           size_t numel, Ten_Scalar scalar);

Ten_Status cuda_mul_scalar(TensorStorage *dst, const TensorStorage *src,
                           size_t numel, Ten_Scalar scalar);

Ten_Status cuda_div_scalar(TensorStorage *dst, const TensorStorage *src,
                           size_t numel, Ten_Scalar scalar);

/* Memory operations */

Ten_Status cuda_storage_fill(void *dst, const void *host_scalar, DataType dtype,
                             size_t numel);

Ten_Status cuda_copy(void *dst, const void *src, size_t n_bytes,
                     Ten_CopyKind kind);

#ifdef __cplusplus
}
#endif

#endif
