#ifndef TEN_CUDA_OPS_H
#define TEN_CUDA_OPS_H

#include "internal/ten_backend.h"
#include "ten/ten_status.h"
#include "ten/ten_tensor.h"
#ifdef __cplusplus
extern "C" {
#endif
Ten_Status cuda_add(Tensor *dst, const Tensor *a, const Tensor *b);
Ten_Status cuda_matmul(Tensor *dst, const Tensor *a, const Tensor *b);
Ten_Status cuda_storage_fill(void *dst, const void *host_scalar, DataType dtype,
                             size_t numel);
Ten_Status cuda_copy(void *dst, const void *src, size_t n_bytes,
                     Ten_CopyKind kind);
#ifdef __cplusplus
}
#endif

#endif /* TEN_CUDA_OPS_H*/
