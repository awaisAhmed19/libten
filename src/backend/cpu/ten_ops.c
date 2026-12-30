#include "./ten_ops.h"
// #include "core/ten_dtype.c"
#include "internal/ten_tensor.h"
#include "ten/ten_types.h"
#include <stddef.h>
#include <string.h>

// The work here is to establish and verify:
// 1. Contiguous input and output requirements.
// 2. Storage capacity validation.
// 3. Dtype compatibility.
// 4. Correct aliasing behaviour.
// 5. Integer overflow and division semantics.
// 6. Empty tensor behaviour.
// 7. Correct handling of every supported dtype.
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

static Ten_Status storage_bytes(size_t a, size_t b, size_t dsz, size_t *out) {
  size_t n;
  if (T_checked_mul_size(a, b, &n) != RNG_OK ||
      T_checked_mul_size(n, dsz, out) != RNG_OK)
    return status_error(TT_ERR_OVERFLOW, "matmul size overflow");
  return status_ok();
}

Ten_Status cpu_matmul(TensorStorage *dst, const TensorStorage *a,
                      const TensorStorage *b, size_t M, size_t K, size_t N) {
  if (dst == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG, "matmul storage is NULL");

  /* D015: no implicit promotion. All three dtypes must match. */
  if (a->dtype != b->dtype || dst->dtype != a->dtype)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "matmul requires identical dtypes");
  if (!T_is_dtype_valid(a->dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported matmul dtype");

  const size_t dsz = T_get_dtype_size(a->dtype);
  size_t a_bytes, b_bytes, c_bytes;
  Ten_Status s;
  if ((s = storage_bytes(M, K, dsz, &a_bytes)).stype != TT_OK)
    return s;
  if ((s = storage_bytes(K, N, dsz, &b_bytes)).stype != TT_OK)
    return s;
  if ((s = storage_bytes(M, N, dsz, &c_bytes)).stype != TT_OK)
    return s;

  if (a->n_bytes < a_bytes || b->n_bytes < b_bytes || dst->n_bytes < c_bytes)
    return status_error(TT_ERR_OUT_OF_RANGE, "matmul storage too small");

  if (c_bytes == 0)
    return status_ok(); /* M == 0 or N == 0 */

  if (dst->data == NULL)
    return status_error(TT_ERR_INVALID_STATE, "matmul dst data is NULL");

  if (K == 0) { /* empty sum: result is all zeros */
    memset(dst->data, 0, c_bytes);
    return status_ok();
  }

  if (a->data == NULL || b->data == NULL)
    return status_error(TT_ERR_INVALID_STATE, "matmul input data is NULL");

  if (dst->data == a->data || dst->data == b->data)
    return status_error(TT_ERR_ALIASING, "matmul dst aliases an input");

  const matmul_fn fn = matmul_table[a->dtype];
  if (fn == NULL)
    return status_error(TT_ERR_UNSUPPORTED, "no matmul kernel for dtype");

  return fn(dst->data, a->data, b->data, M, K, N);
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

/* dst[k] = src[k] OP scalar. Same-dtype only; scalar is broadcast into a chunk
 * buffer so the existing contiguous kernels (and their overflow/zero-divide
 * checks) are reused. */
static Ten_Status cpu_scalar_op(Ten_Ops op, TensorStorage *dst,
                                const TensorStorage *src, size_t numel,
                                Ten_Scalar scalar) {
  if (dst == NULL || src == NULL)
    return status_error(TT_ERR_INVALID_ARG, "scalar op storage is NULL");

  if ((unsigned)op >= (unsigned)TEN_OP_COUNT)
    return status_error(TT_ERR_INVALID_ARG, "invalid scalar operation");

  const DataType dt = src->dtype;

  if (!T_is_dtype_valid(dt))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported dtype");

  if (T_is_dtype_complex(dt))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                        "scalar operations do not support complex dtypes");

  /* D015: no implicit promotion. */
  if (dst->dtype != dt || scalar.dtype != dt)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "dst, src and scalar must share one dtype");

  const size_t dsz = T_get_dtype_size(dt);
  size_t n_bytes = 0;

  if (T_checked_mul_size(numel, dsz, &n_bytes) != RNG_OK)
    return status_error(TT_ERR_OVERFLOW, "scalar op size overflow");

  if (src->n_bytes < n_bytes || dst->n_bytes < n_bytes)
    return status_error(TT_ERR_OUT_OF_RANGE, "scalar op storage too small");

  if (numel == 0)
    return status_ok();

  if (dst->data == NULL || src->data == NULL)
    return status_error(TT_ERR_INVALID_STATE, "scalar op data is NULL");

  const op_fn kernel = op_table[op][dt];
  if (kernel == NULL)
    return status_error(TT_ERR_UNSUPPORTED, "no kernel for operation / dtype");

  _Alignas(16) unsigned char scalar_buf[T_CHUNK_1024 * sizeof(uint64_t)];
  const size_t chunk = numel < T_CHUNK_1024 ? numel : T_CHUNK_1024;

  for (size_t k = 0; k < chunk; ++k)
    memcpy(scalar_buf + k * dsz, &scalar.value, dsz);

  unsigned char *po = (unsigned char *)dst->data;
  const unsigned char *ps = (const unsigned char *)src->data;

  for (size_t done = 0; done < numel;) {
    size_t n = numel - done;
    if (n > T_CHUNK_1024)
      n = T_CHUNK_1024;

    Ten_Status status = kernel(po, ps, scalar_buf, n);
    if (status.stype != TT_OK)
      return status;

    po += n * dsz;
    ps += n * dsz;
    done += n;
  }

  return status_ok();
}

Ten_Status cpu_add_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar) {
  return cpu_scalar_op(TEN_ADD, dst, src, numel, scalar);
}

Ten_Status cpu_sub_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar) {
  return cpu_scalar_op(TEN_SUB, dst, src, numel, scalar);
}

Ten_Status cpu_mul_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar) {
  return cpu_scalar_op(TEN_MUL, dst, src, numel, scalar);
}

Ten_Status cpu_div_scalar(TensorStorage *dst, const TensorStorage *src,
                          size_t numel, Ten_Scalar scalar) {
  return cpu_scalar_op(TEN_DIV, dst, src, numel, scalar);
}
