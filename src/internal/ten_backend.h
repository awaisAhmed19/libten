#ifndef TEN_TENSOR_BACKEND_H
#define TEN_TENSOR_BACKEND_H

#include "ten/ten_tensor.h"
#define T_CHUNK_2048 2048u
#define T_CHUNK_1024 1024u
#define T_CHUNK_512 512u
typedef enum {
  TEN_COPY_HOST_TO_HOST,
  TEN_COPY_HOST_TO_DEVICE,
  TEN_COPY_DEVICE_TO_HOST,
  TEN_COPY_DEVICE_TO_DEVICE
} Ten_CopyKind;

typedef enum {
  TEN_ADD,
  TEN_SUB,
  TEN_MUL,
  TEN_DIV,
  TEN_MATMUL,
  TEN_OP_COUNT
} Ten_Ops;

typedef void (*cast_fn)(void *dst, const void *src, size_t n);
typedef Ten_Status (*op_fn)(void *out, const void *a, const void *b, size_t n);
typedef Ten_Status (*matmul_fn)(void *c, const void *a, const void *b, size_t M,
                                size_t K, size_t N);
#define INT_LIST(X)                                                            \
  X(I8, int8_t, INT8_MIN)                                                      \
  X(I16, int16_t, INT16_MIN)                                                   \
  X(I32, int32_t, INT32_MIN)                                                   \
  X(I64, int64_t, INT64_MIN)                                                   \
  X(U8, uint8_t, 0)                                                            \
  X(U16, uint16_t, 0)                                                          \
  X(U32, uint32_t, 0)                                                          \
  X(U64, uint64_t, 0)

#define FLT_LIST(X) X(F32, float) X(F64, double)
#define CPX_LIST(X) X(C64, Complex64, float) X(C128, Complex128, double)
#define REAL_OUTER(X) INT_LIST(X) FLT_LIST(X)
#define REAL_INNER(X, ...)                                                     \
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

#define CPX_INNER(X, ...)                                                      \
  X(C64, Complex64, float, __VA_ARGS__)                                        \
  X(C128, Complex128, double, __VA_ARGS__)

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
  Ten_Status (*add_scalar)(TensorStorage *dst, const TensorStorage *src,
                           size_t numel, Ten_Scalar scalar);
  Ten_Status (*sub_scalar)(TensorStorage *dst, const TensorStorage *src,
                           size_t numel, Ten_Scalar scalar);
  Ten_Status (*mul_scalar)(TensorStorage *dst, const TensorStorage *src,
                           size_t numel, Ten_Scalar scalar);
  Ten_Status (*div_scalar)(TensorStorage *dst, const TensorStorage *src,
                           size_t numel, Ten_Scalar scalar);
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
