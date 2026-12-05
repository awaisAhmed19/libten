#ifndef TEN_CPU_OPS_H
#define TEN_CPU_OPS_H

#include "internal/ten_backend.h"
#include "ten/ten_status.h"
#include "ten/ten_tensor.h"
// Element-wise operations
// [ ] add()
// [ ] subtract()
// [ ] multiply()
// [ ] divide()
// [ ] hadamardProduct()
//
// Scalar operations
// [ ] addScalar()
// [ ] subtractScalar()
// [ ] multiplyScalar()
// [ ] divideScalar()

#ifdef __cplusplus
extern "C" {
#endif
Ten_Status cpu_add(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel);

Ten_Status cpu_sub(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel);

Ten_Status cpu_mul(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel);

Ten_Status cpu_div(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel);

/* Matrix operations */
Ten_Status cpu_matmul(TensorStorage *dst, const TensorStorage *a,
                      const TensorStorage *b, i64 rows, i64 cols, i64 inner,
                      DataType dtype);

/* Scalar operations */
Ten_Status cpu_add_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar);

Ten_Status cpu_sub_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar);

Ten_Status cpu_mul_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar);

Ten_Status cpu_div_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar);
Ten_Status cpu_storage_fill(void *data, const void *host_scalar, DataType dtype,
                            size_t numel);
Ten_Status cpu_copy(void *dst, const void *src, size_t n_bytes,
                    Ten_CopyKind kind);

#ifdef __cplusplus
}
#endif

#endif /* TEN_CPU_OPS_H*/
