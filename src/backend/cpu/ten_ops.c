#include "./ten_ops.h"
// #include "core/ten_dtype.c"
#include "internal/ten_tensor.h"
#include "ten/ten_types.h"
#include <stddef.h>
#include <string.h>

static Ten_Status cpu_bin_contiguous(Ten_Ops op, void *out, DataType o_dtype,
                                     const void *a, const DataType a_dtype,
                                     const void *b, const DataType b_dtype,
                                     size_t numel) {
  if ((unsigned)op >= (unsigned)TEN_OP_COUNT)
    return status_error(TT_ERR_INVALID_ARG, "Invalid binary operations");

  if (!T_is_dtype_valid(a_dtype) || !T_is_dtype_valid(b_dtype) ||
      !T_is_dtype_valid(o_dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                        "unsupported datatype passed");

  if (promotion_table[a_dtype][b_dtype] != o_dtype)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "output dtype doesnt match promotion table result");

  if (numel == 0)
    return status_ok();

  if (out == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG, "NULL buffer in binary operations");

  const op_fn kernel = op_table[op][o_dtype];
  if (kernel == NULL)
    return status_error(TT_ERR_UNSUPPORTED, "no kernel for operation / dtype");

  cast_fn cast_a = NULL;
  cast_fn cast_b = NULL;

  if (a_dtype != o_dtype) {
    cast_a = cast_table[a_dtype][o_dtype];
    if (cast_a == NULL)
      return status_error(TT_ERR_UNSUPPORTED, "no cast for left operand");
  }

  if (b_dtype != o_dtype) {
    cast_b = cast_table[b_dtype][o_dtype];
    if (cast_b == NULL)
      return status_error(TT_ERR_UNSUPPORTED, "no cast for left operand");
  }

  const size_t out_uz = T_get_dtype_size(o_dtype);
  const size_t a_uz = T_get_dtype_size(a_dtype);
  const size_t b_uz = T_get_dtype_size(b_dtype);

  _Alignas(16) unsigned char a_buf[T_CHUNK_1024 * sizeof(Complex128)];
  _Alignas(16) unsigned char b_buf[T_CHUNK_1024 * sizeof(Complex128)];

  unsigned char *po = (unsigned char *)out;
  const unsigned char *pa = (const unsigned char *)a;
  const unsigned char *pb = (const unsigned char *)b;

  for (size_t done = 0; done < numel;) {
    size_t n = numel - done;
    if (n > T_CHUNK_1024)
      n = T_CHUNK_1024;

    const void *ka = pa;
    const void *kb = pb;

    if (cast_a != NULL) {
      cast_a(a_buf, pa, n);
      ka = a_buf;
    }
    if (cast_b != NULL) {
      cast_b(b_buf, pb, n);
      kb = b_buf;
    }

    Ten_Status status = kernel(po, ka, kb, n);
    if (status.stype != TT_OK)
      return status;

    po += n * out_uz;
    pa += n * a_uz;
    pb += n * b_uz;

    done += n;
  }
  return status_ok();
}

Ten_Status cpu_storage_fill(void *data, const void *host_scalar, DataType dtype,
                            size_t numel) {
  if (host_scalar == NULL || (numel > 0 && data == NULL))
    return status_error(TT_ERR_INVALID_ARG, "invalid fill arguments");

  size_t dtype_size = T_get_dtype_size(dtype);

  if (dtype_size == 0 || T_is_dtype_complex(dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported fill dtype");

  if (numel == 0)
    return status_ok();

  size_t total_bytes = 0;

  if (T_checked_mul_size(numel, dtype_size, &total_bytes) != RNG_OK)
    return status_error(TT_ERR_OVERFLOW, "fill size overflow");

  unsigned char *dst = (unsigned char *)data;

  for (size_t i = 0; i < numel; ++i) {
    memcpy(dst + i * dtype_size, host_scalar, dtype_size);
  }

  return status_ok();
}
Ten_Status cpu_copy(void *dst, const void *src, size_t n_bytes,
                    Ten_CopyKind kind) {
  if (n_bytes == 0)
    return status_ok();

  if (kind != TEN_COPY_HOST_TO_HOST)
    return status_error(TT_ERR_INVALID_ARG,
                        "CPU backend only supports host-to-host copying");

  if (dst == NULL || src == NULL)
    return status_error(TT_ERR_INVALID_ARG,
                        "Source or destination pointer is NULL");

  memcpy(dst, src, n_bytes);
  return status_ok();
}

Ten_Status cpu_add(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {
  return cpu_bin_contiguous(TEN_ADD, dst->data, dst->dtype, a->data, a->dtype,
                            b->data, b->dtype, numel);
}

Ten_Status cpu_sub(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {
  return cpu_bin_contiguous(TEN_SUB, dst->data, dst->dtype, a->data, a->dtype,
                            b->data, b->dtype, numel);
}

Ten_Status cpu_mul(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {
  return cpu_bin_contiguous(TEN_MUL, dst->data, dst->dtype, a->data, a->dtype,
                            b->data, b->dtype, numel);
}

Ten_Status cpu_div(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {
  return cpu_bin_contiguous(TEN_DIV, dst->data, dst->dtype, a->data, a->dtype,
                            b->data, b->dtype, numel);
}

/* Matrix operations */
Ten_Status cpu_matmul(TensorStorage *dst, const TensorStorage *a,
                      const TensorStorage *b, size_t rows, size_t cols,
                      size_t inner) {

  if (dst == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG,
                        "source or destination storage is NULL");

  if (!T_is_dtype_valid(a->dtype) || !T_is_dtype_valid(b->dtype) ||
      !T_is_dtype_valid(dst->dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported storage dtype");

  if (rows < 0 || cols < 0 || inner < 0)
    return status_error(TT_ERR_INVALID_ARG,
                        "matrix dimensions cannot be negative");

  // if (a->dtype != dtype || b->dtype != dtype)
  //   return status_error(TT_ERR_DTYPE_MISMATCH,
  //                       "input dtype does not match requested dtype");

  const DataType out_dtype = promotion_table[a->dtype][b->dtype];

  if (!T_is_dtype_valid(out_dtype) || T_get_dtype_size(out_dtype) == 0)
    return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                        "unsupported promotion result");

  if (dst->dtype != out_dtype)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "destination dtype does not match promotion result");

  if (rows == 0 || cols == 0)
    return status_ok();

  if (dst->data == NULL || a->data == NULL || b->data == NULL)
    return status_error(TT_ERR_INVALID_STATE, "storage data is NULL");

  // CPU_BINARY_COMBINATIONS(DISPATCH_CPU_MATMUL)

  return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                      "no CPU matmul kernel for dtype combination");
}

/* Scalar operations */
Ten_Status cpu_add_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar) {}

Ten_Status cpu_sub_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar) {}

Ten_Status cpu_mul_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar) {}

Ten_Status cpu_div_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar) {}
