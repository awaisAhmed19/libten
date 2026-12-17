#ifndef TEN_TENSOR_BACKEND_H
#define TEN_TENSOR_BACKEND_H

#include "ten/ten_tensor.h"
typedef enum {
  TEN_COPY_HOST_TO_HOST,
  TEN_COPY_HOST_TO_DEVICE,
  TEN_COPY_DEVICE_TO_HOST,
  TEN_COPY_DEVICE_TO_DEVICE
} Ten_CopyKind;

typedef struct {
  Ten_Status (*allocate)(void **ptr, size_t n_bytes);
  Ten_Status (*deallocate)(void **ptr);

} Ten_MemoryBackend;

typedef struct {
  Ten_Status (*fill)(void *dst, const void *host_scalar, DataType dtype,
                     size_t numel);
  Ten_Status (*copy)(void *dst, const void *src, size_t n_bytes,
                     Ten_CopyKind kind);
  Ten_Status (*add)(TensorStorage *dst, const TensorStorage *a,
                    const TensorStorage *b, size_t numel);
  Ten_Status (*sub)(TensorStorage *dst, const TensorStorage *a,
                    const TensorStorage *b, size_t numel);
  Ten_Status (*mul)(TensorStorage *dst, const TensorStorage *a,
                    const TensorStorage *b, size_t numel);
  Ten_Status (*div)(TensorStorage *dst, const TensorStorage *a,
                    const TensorStorage *b, size_t numel);
  Ten_Status (*matmul)(TensorStorage *dst, const TensorStorage *a,
                       const TensorStorage *b, size_t M, size_t K, size_t N);
  Ten_Status (*add_scalar)(Tensor *dst, const void *_scalar,
                           const DataType type);
  Ten_Status (*sub_scalar)(Tensor *dst, const void *_scalar,
                           const DataType type);
  Ten_Status (*mul_scalar)(Tensor *dst, const void *_scalar,
                           const DataType type);
  Ten_Status (*div_scalar)(Tensor *dst, const void *_scalar,
                           const DataType type);
} Ten_OpsBackend;

typedef struct {
  Ten_MemoryBackend memory;
  Ten_OpsBackend ops;
} Ten_Backend;

const Ten_Backend *T_get_backend(Device device);
extern Ten_Status storage_copy(void *dst, Device dst_device, const void *src,
                               Device src_device, size_t n_bytes);
/* Existing core storage functions */
extern Ten_Status T_create_empty_storage(TensorStorage **storage,
                                         DataType dtype, Device device,
                                         size_t n_bytes);

extern Ten_Status T_create_tensor_storage(TensorStorage **storage,
                                          const void *input_data,
                                          DataType dtype, Device input_device,
                                          Device str_device, size_t n_bytes);

extern Ten_Status T_copy_tensor_data(TensorStorage *dst, const Tensor *src);

#endif
