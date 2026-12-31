
#include "./ten_ops.h"

#include <cuda_runtime.h>

#include "internal/ten_tensor.h"
#include "ten/ten_types.h"
#include <stdint.h>
#include <string.h>

#define TEN_CUDA_FILL_THREADS 256
#define TEN_CUDA_FILL_MAX_BLOCKS 65535

#define TEN_CUDA_THREADS 256

/* ============================================================
 * CUDA kernels
 * ============================================================ */

/*
 * Generic byte-wise fill.
 */
__global__ void cuda_fill_kernel(unsigned char *dst, uint64_t scalar,
                                 size_t dtype_size, size_t numel) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  size_t stride = (size_t)blockDim.x * gridDim.x;

  const unsigned char *scalar_bytes = (const unsigned char *)&scalar;

  for (; idx < numel; idx += stride) {
    size_t offset = idx * dtype_size;

    for (size_t j = 0; j < dtype_size; ++j)
      dst[offset + j] = scalar_bytes[j];
  }
}

/*
 * Generic numeric casting.
 */
template <typename DT, typename ST>
__global__ void cuda_cast_kernel(DT *dst, const ST *src, size_t numel) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  if (index < numel)
    dst[index] = static_cast<DT>(src[index]);
}

/* ============================================================
 * Elementwise arithmetic kernels
 * ============================================================ */

template <typename T>
__global__ void cuda_add_kernel(T *out, const T *a, const T *b, size_t numel) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  if (index < numel)
    out[index] = a[index] + b[index];
}

template <typename T>
__global__ void cuda_sub_kernel(T *out, const T *a, const T *b, size_t numel) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  if (index < numel)
    out[index] = a[index] - b[index];
}

template <typename T>
__global__ void cuda_mul_kernel(T *out, const T *a, const T *b, size_t numel) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  if (index < numel)
    out[index] = a[index] * b[index];
}

template <typename T>
__global__ void cuda_div_kernel(T *out, const T *a, const T *b, size_t numel) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  if (index < numel)
    out[index] = a[index] / b[index];
}
template <typename T>
__global__ void cuda_add_scalar_kernel(T *out, const T *a, const T b,
                                       size_t numel) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  if (index < numel)
    out[index] = a[index] + b;
}

template <typename T>
__global__ void cuda_sub_scalar_kernel(T *out, const T *a, const T b,
                                       size_t numel) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  if (index < numel)
    out[index] = a[index] - b;
}

template <typename T>
__global__ void cuda_mul_scalar_kernel(T *out, const T *a, const T b,
                                       size_t numel) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  if (index < numel)
    out[index] = a[index] * b;
}

template <typename T>
__global__ void cuda_div_scalar_kernel(T *out, const T *a, const T b,
                                       size_t numel) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  if (index < numel)
    out[index] = a[index] / b;
}

/* ============================================================
 * Matrix multiplication kernel
 * ============================================================ */

template <typename T>
__global__ void cuda_matmul_kernel(T *out, const T *a, const T *b, size_t M,
                                   size_t K, size_t N) {
  size_t row = (size_t)blockIdx.y * blockDim.y + threadIdx.y;

  size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  if (row < M && col < N) {
    T sum = static_cast<T>(0);

    for (size_t p = 0; p < K; ++p)
      sum += a[row * K + p] * b[p * N + col];

    out[row * N + col] = sum;
  }
}

/* ============================================================
 * Dispatch macros
 * ============================================================ */

/*
 * Generates a typed elementwise kernel launch.
 *
 * OP becomes:
 *   cuda_add_kernel
 *   cuda_sub_kernel
 *   cuda_mul_kernel
 *   cuda_div_kernel
 */
#define CUDA_BIN_SCALAR_CASE(ENUM, TYPE, OP)                                   \
  case ENUM: {                                                                 \
    const TYPE scalar_value = scalar.value.TYPE;                               \
    cuda_##OP##_scalar_kernel<TYPE><<<grid, block>>>(                          \
        static_cast<TYPE *>(out), static_cast<const TYPE *>(src),              \
        scalar_value, numel);                                                  \
    break;                                                                     \
  }

#define CUDA_BIN_CASE(ENUM, TYPE, OP)                                          \
  case ENUM: {                                                                 \
    cuda_##OP##_kernel<TYPE><<<grid, block>>>(                                 \
        static_cast<TYPE *>(out), static_cast<const TYPE *>(a),                \
        static_cast<const TYPE *>(b), numel);                                  \
    break;                                                                     \
  }

/*
 * Generates a typed matrix multiplication launch.
 */
#define CUDA_MATMUL_CASE(ENUM, TYPE, UNUSED)                                   \
  case ENUM: {                                                                 \
    cuda_matmul_kernel<TYPE><<<grid, block>>>(                                 \
        static_cast<TYPE *>(out), static_cast<const TYPE *>(a),                \
        static_cast<const TYPE *>(b), M, K, N);                                \
    break;                                                                     \
  }

static Ten_Status cuda_bin_scalar_contiguous(Ten_Ops op, void *out,
                                             DataType o_dtype, const void *src,
                                             DataType s_dtype, size_t numel,
                                             Ten_Scalar scalar) {

  if ((unsigned)op >= (unsigned)TEN_OP_COUNT)
    return status_error(TT_ERR_INVALID_ARG, "Invalid binary operation");

  if (!T_is_dtype_valid(s_dtype) || !T_is_dtype_valid(o_dtype) ||
      !T_is_dtype_valid(scalar.dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "Unsupported datatype");

  /*
   * Source and scalar must already be promoted to output dtype.
   */
  if (s_dtype != o_dtype || scalar.dtype != o_dtype)
    return status_error(
        TT_ERR_DTYPE_MISMATCH,
        "CUDA scalar inputs must have the promoted output dtype");

  if (promotion_table[s_dtype][scalar.dtype] != o_dtype)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "Output dtype does not match promotion result");

  if (numel == 0)
    return status_ok();

  if (out == NULL || src == NULL)
    return status_error(TT_ERR_INVALID_ARG, "NULL buffer in scalar operation");

  unsigned int block = TEN_CUDA_THREADS;

  size_t required_blocks = 1 + (numel - 1) / block;

  if (required_blocks > 2147483647ULL)
    return status_error(TT_ERR_OUT_OF_RANGE,
                        "CUDA grid dimension exceeds supported range");

  unsigned int grid = (unsigned int)required_blocks;

  switch (op) {
  case TEN_ADD:
    switch (o_dtype) {
      CUDA_DTYPE_LIST_SCALAR_UNION_RESOLVER(CUDA_BIN_SCALAR_CASE, add)

    default:
      return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                          "Unsupported dtype for CUDA addition");
    }
    break;

  case TEN_SUB:
    switch (o_dtype) {
      CUDA_DTYPE_LIST_SCALAR_UNION_RESOLVER(CUDA_BIN_SCALAR_CASE, sub)

    default:
      return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                          "Unsupported dtype for CUDA subtraction");
    }
    break;

  case TEN_MUL:
    switch (o_dtype) {
      CUDA_DTYPE_LIST_SCALAR_UNION_RESOLVER(CUDA_BIN_SCALAR_CASE, mul)

    default:
      return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                          "Unsupported dtype for CUDA multiplication");
    }
    break;

  case TEN_DIV:
    switch (o_dtype) {
      CUDA_DTYPE_LIST_SCALAR_UNION_RESOLVER(CUDA_BIN_SCALAR_CASE, div)

    default:
      return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                          "Unsupported dtype for CUDA division");
    }
    break;

  default:
    return status_error(TT_ERR_INVALID_ARG,
                        "Unsupported elementwise operation");
  }

  cudaError_t err = cudaGetLastError();

  if (err != cudaSuccess)
    return status_error(TT_ERR_CUDA, cudaGetErrorString(err));

  return status_ok();
}

static Ten_Status cuda_bin_contiguous(Ten_Ops op, void *out, DataType o_dtype,
                                      const void *a, DataType a_dtype,
                                      const void *b, DataType b_dtype,
                                      size_t numel, bool is_scalar) {
  if ((unsigned)op >= (unsigned)TEN_OP_COUNT)
    return status_error(TT_ERR_INVALID_ARG, "Invalid binary operation");

  if (!T_is_dtype_valid(a_dtype) || !T_is_dtype_valid(b_dtype) ||
      !T_is_dtype_valid(o_dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "Unsupported datatype");

  /*
   * Inputs must already have been promoted and cast.
   *
   * This dispatcher operates on buffers containing the same
   * dtype as the output.
   */
  if (a_dtype != o_dtype || b_dtype != o_dtype)
    return status_error(
        TT_ERR_DTYPE_MISMATCH,
        "CUDA binary inputs must have the promoted output dtype");

  if (promotion_table[a_dtype][b_dtype] != o_dtype)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "Output dtype does not match promotion result");

  if (numel == 0)
    return status_ok();

  if (out == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG, "NULL buffer in binary operation");

  unsigned int block = TEN_CUDA_THREADS;

  size_t required_blocks = 1 + (numel - 1) / block;

  if (required_blocks > 2147483647ULL)
    return status_error(TT_ERR_OUT_OF_RANGE,
                        "CUDA grid dimension exceeds supported range");

  unsigned int grid = (unsigned int)required_blocks;

  switch (op) {

  case TEN_ADD:

    switch (o_dtype) {
      CUDA_DTYPE_LIST(CUDA_BIN_CASE, add)

    default:
      return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                          "Unsupported dtype for CUDA addition");
    }
    break;
  case TEN_SUB:

    switch (o_dtype) {
      CUDA_DTYPE_LIST(CUDA_BIN_CASE, sub)

    default:
      return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                          "Unsupported dtype for CUDA addition");
    }
    break;

  case TEN_MUL:

    switch (o_dtype) {
      CUDA_DTYPE_LIST(CUDA_BIN_CASE, mul)

    default:
      return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                          "Unsupported dtype for CUDA addition");
    }
    break;

  case TEN_DIV:

    switch (o_dtype) {
      CUDA_DTYPE_LIST(CUDA_BIN_CASE, div)

    default:
      return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                          "Unsupported dtype for CUDA addition");
    }
    break;

  default:
    return status_error(TT_ERR_INVALID_ARG,
                        "Unsupported elementwise operation");
  }

  cudaError_t err = cudaGetLastError();

  if (err != cudaSuccess)
    return status_error(TT_ERR_CUDA, cudaGetErrorString(err));

  return status_ok();
}

static Ten_Status cuda_matmul_contiguous(void *out, const void *a,
                                         const void *b, DataType dtype,
                                         size_t M, size_t K, size_t N) {
  if (!T_is_dtype_valid(dtype) || T_is_dtype_complex(dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                        "Unsupported matrix multiplication dtype");

  if (M == 0 || N == 0)
    return status_ok();

  if (K == 0) { /* empty sum: result is all zeros */
    if (out == NULL)
      return status_error(TT_ERR_INVALID_ARG,
                          "NULL buffer in matrix multiplication");
    cudaError_t zero_err = cudaMemset(out, 0, M * N * T_get_dtype_size(dtype));
    if (zero_err != cudaSuccess)
      return status_error(TT_ERR_CUDA, cudaGetErrorString(zero_err));
    return status_ok();
  }

  if (out == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG,
                        "NULL buffer in matrix multiplication");

  dim3 block(16, 16);

  dim3 grid((unsigned int)((N - 1) / block.x + 1),
            (unsigned int)((M - 1) / block.y + 1));

  switch (dtype) {
    CUDA_DTYPE_LIST(CUDA_MATMUL_CASE, unused)

  default:
    return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                        "Unsupported dtype for CUDA matrix multiplication");
  }

  cudaError_t err = cudaGetLastError();

  if (err != cudaSuccess)
    return status_error(TT_ERR_CUDA, cudaGetErrorString(err));

  return status_ok();
}
extern "C" Ten_Status cuda_add(TensorStorage *dst, const TensorStorage *a,
                               const TensorStorage *b, size_t numel) {
  if (dst == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: dst pointer is null");
  if (a == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src a pointer is null");
  if (b == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src b pointer is null");

  return cuda_bin_contiguous(TEN_ADD, dst->data, dst->dtype, a->data, a->dtype,
                             b->data, b->dtype, numel, false);
}

extern "C" Ten_Status cuda_sub(TensorStorage *dst, const TensorStorage *a,
                               const TensorStorage *b, size_t numel) {
  if (dst == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: dst pointer is null");
  if (a == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src a pointer is null");
  if (b == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src b pointer is null");

  return cuda_bin_contiguous(TEN_SUB, dst->data, dst->dtype, a->data, a->dtype,
                             b->data, b->dtype, numel, false);
}

extern "C" Ten_Status cuda_mul(TensorStorage *dst, const TensorStorage *a,
                               const TensorStorage *b, size_t numel) {

  if (dst == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: dst pointer is null");
  if (a == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src a pointer is null");
  if (b == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src b pointer is null");

  return cuda_bin_contiguous(TEN_MUL, dst->data, dst->dtype, a->data, a->dtype,
                             b->data, b->dtype, numel, false);
}

extern "C" Ten_Status cuda_div(TensorStorage *dst, const TensorStorage *a,
                               const TensorStorage *b, size_t numel) {
  if (dst == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: dst pointer is null");
  if (a == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src a pointer is null");
  if (b == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src b pointer is null");

  return cuda_bin_contiguous(TEN_DIV, dst->data, dst->dtype, a->data, a->dtype,
                             b->data, b->dtype, numel, false);
}

extern "C" Ten_Status cuda_matmul(TensorStorage *dst, const TensorStorage *a,
                                  const TensorStorage *b, size_t M, size_t K,
                                  size_t N) {

  if (dst == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: dst pointer is null");
  if (a == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src a pointer is null");
  if (b == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src b pointer is null");
  if (a->dtype != dst->dtype || b->dtype != dst->dtype)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "cuda: matmul requires identical dtypes");

  return cuda_matmul_contiguous(dst->data, a->data, b->data, dst->dtype, M, K,
                                N);
}

/* Scalar operations */

extern "C" Ten_Status cuda_add_scalar(TensorStorage *dst,
                                      const TensorStorage *src, size_t numel,
                                      Ten_Scalar scalar) {

  if (dst == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: dst pointer is null");

  if (src == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src pointer is null");

  return cuda_bin_scalar_contiguous(TEN_ADD, dst->data, dst->dtype, src->data,
                                    src->dtype, numel, scalar);
}

extern "C" Ten_Status cuda_sub_scalar(TensorStorage *dst,
                                      const TensorStorage *src, size_t numel,
                                      Ten_Scalar scalar) {

  if (dst == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: dst pointer is null");

  if (src == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src pointer is null");

  return cuda_bin_scalar_contiguous(TEN_SUB, dst->data, dst->dtype, src->data,
                                    src->dtype, numel, scalar);
}

extern "C" Ten_Status cuda_mul_scalar(TensorStorage *dst,
                                      const TensorStorage *src, size_t numel,
                                      Ten_Scalar scalar) {

  if (dst == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: dst pointer is null");

  if (src == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src pointer is null");

  return cuda_bin_scalar_contiguous(TEN_MUL, dst->data, dst->dtype, src->data,
                                    src->dtype, numel, scalar);
}

extern "C" Ten_Status cuda_div_scalar(TensorStorage *dst,
                                      const TensorStorage *src, size_t numel,
                                      Ten_Scalar scalar) {

  if (dst == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: dst pointer is null");

  if (src == NULL)
    return status_error(TT_ERR_INVALID_ARG, "cuda: src pointer is null");

  return cuda_bin_scalar_contiguous(TEN_DIV, dst->data, dst->dtype, src->data,
                                    src->dtype, numel, scalar);
}

extern "C" Ten_Status cuda_storage_fill(void *data, const void *host_scalar,
                                        DataType dtype, size_t numel) {
  if (!T_is_dtype_valid(dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "Unsupported fill dtype");

  if (host_scalar == NULL || (numel > 0 && data == NULL))
    return status_error(TT_ERR_INVALID_ARG, "Invalid fill arguments");

  size_t dtype_size = T_get_dtype_size(dtype);

  if (dtype_size == 0 || dtype_size > sizeof(uint64_t) ||
      T_is_dtype_complex(dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "Unsupported fill dtype");

  if (numel == 0)
    return status_ok();

  size_t total_bytes = 0;

  if (T_checked_mul_size(numel, dtype_size, &total_bytes) != RNG_OK)
    return status_error(TT_ERR_OVERFLOW, "Fill size overflow");

  (void)total_bytes;

  uint64_t scalar = 0;

  memcpy(&scalar, host_scalar, dtype_size);

  size_t required_blocks = 1 + (numel - 1) / TEN_CUDA_FILL_THREADS;

  unsigned int blocks =
      (unsigned int)(required_blocks > TEN_CUDA_FILL_MAX_BLOCKS
                         ? TEN_CUDA_FILL_MAX_BLOCKS
                         : required_blocks);

  cuda_fill_kernel<<<blocks, TEN_CUDA_FILL_THREADS>>>(
      static_cast<unsigned char *>(data), scalar, dtype_size, numel);

  cudaError_t err = cudaGetLastError();

  if (err != cudaSuccess)
    return status_error(TT_ERR_CUDA, cudaGetErrorString(err));

  /*
   * Retained synchronous behaviour from the original implementation.
   */
  err = cudaDeviceSynchronize();

  if (err != cudaSuccess)
    return status_error(TT_ERR_CUDA, cudaGetErrorString(err));

  return status_ok();
}

extern "C" Ten_Status cuda_copy(void *dst, const void *src, size_t n_bytes,
                                Ten_CopyKind kind) {
  if (n_bytes == 0)
    return status_ok();

  if (dst == NULL || src == NULL)
    return status_error(TT_ERR_INVALID_ARG,
                        "Source or destination pointer is NULL");

  cudaMemcpyKind cuda_kind;

  switch (kind) {

  case TEN_COPY_HOST_TO_HOST:
    cuda_kind = cudaMemcpyHostToHost;
    break;

  case TEN_COPY_HOST_TO_DEVICE:
    cuda_kind = cudaMemcpyHostToDevice;
    break;

  case TEN_COPY_DEVICE_TO_HOST:
    cuda_kind = cudaMemcpyDeviceToHost;
    break;

  case TEN_COPY_DEVICE_TO_DEVICE:
    cuda_kind = cudaMemcpyDeviceToDevice;
    break;

  default:
    return status_error(TT_ERR_INVALID_ARG, "Invalid memory copy direction");
  }

  cudaError_t err = cudaMemcpy(dst, src, n_bytes, cuda_kind);

  if (err != cudaSuccess)
    return status_error(TT_ERR_CUDA, cudaGetErrorString(err));

  return status_ok();
}

#undef CUDA_BIN_CASE
#undef CUDA_MATMUL_CASE
