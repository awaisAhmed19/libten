#include "./ten_ops.h"
// #include "core/ten_dtype.c"
#include "internal/ten_tensor.h"
#include "ten/ten_types.h"
#include <stddef.h>
#include <string.h>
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

#define DEFINE_CPU_ADD(OUT, LHS, RHS, LNAME, RNAME)                            \
  void cpu_##LNAME##_##RNAME##_add(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel) {    \
    for (size_t i = 0; i < numel; ++i) {                                       \
      out[i] = (OUT)lhs[i] + (OUT)rhs[i];                                      \
    }                                                                          \
  }

/* Generate every supported combination */
CPU_BINARY_COMBINATIONS(DEFINE_CPU_ADD)

#undef DEFINE_CPU_ADD

#define DEFINE_CPU_SUB(OUT, LHS, RHS, LNAME, RNAME)                            \
  void cpu_##LNAME##_##RNAME##_sub(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel) {    \
    for (size_t i = 0; i < numel; ++i) {                                       \
      out[i] = (OUT)lhs[i] - (OUT)rhs[i];                                      \
    }                                                                          \
  }

CPU_BINARY_COMBINATIONS(DEFINE_CPU_SUB)

#undef DEFINE_CPU_SUB

#define DEFINE_CPU_MUL(OUT, LHS, RHS, LNAME, RNAME)                            \
  void cpu_##LNAME##_##RNAME##_mul(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel) {    \
    for (size_t i = 0; i < numel; ++i) {                                       \
      out[i] = (OUT)lhs[i] * (OUT)rhs[i];                                      \
    }                                                                          \
  }

CPU_BINARY_COMBINATIONS(DEFINE_CPU_MUL)

#undef DEFINE_CPU_MUL

#define DEFINE_CPU_DIV(OUT, LHS, RHS, LNAME, RNAME)                            \
  void cpu_##LNAME##_##RNAME##_div(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel) {    \
    for (size_t i = 0; i < numel; ++i) {                                       \
      out[i] = (OUT)lhs[i] / (OUT)rhs[i];                                      \
    }                                                                          \
  }

CPU_BINARY_COMBINATIONS(DEFINE_CPU_DIV)

#undef DEFINE_CPU_DIV

/*
 * TODO: Revisit matmul accumulator dtype.
 *
 * Currently using double as a common accumulator type for real-number
 * operations, then casting the final result to OUT.
 *
 * Investigate a proper accumulator dtype policy per input combination.
 * Consider integer overflow, precision loss for 64-bit integers, and
 * output conversion semantics. Ensure CPU and CUDA backends follow
 * consistent rules.
 */

#define DEFINE_CPU_MATMUL(OUT, LHS, RHS, LNAME, RNAME)                         \
  void cpu_##LNAME##_##RNAME##_matmul(                                         \
      OUT *restrict out, const LHS *restrict lhs, const RHS *restrict rhs,     \
      size_t M, size_t K, size_t N) {                                          \
                                                                               \
    for (size_t i = 0; i < M; ++i) {                                           \
      for (size_t j = 0; j < N; ++j) {                                         \
        double sum = 0.0;                                                      \
                                                                               \
        for (size_t k = 0; k < K; ++k) {                                       \
          sum += (double)lhs[i * K + k] * (double)rhs[k * N + j];              \
        }                                                                      \
                                                                               \
        out[i * N + j] = (OUT)sum;                                             \
      }                                                                        \
    }                                                                          \
  }
CPU_BINARY_COMBINATIONS(DEFINE_CPU_MATMUL)
#undef DEFINE_CPU_MATMUL

#define DISPATCH_CPU_ADD(OUT, LHS, RHS, LNAME, RNAME)                          \
  if (a->dtype == CPU_DTYPE(LNAME) && b->dtype == CPU_DTYPE(RNAME)) {          \
    cpu_##LNAME##_##RNAME##_add((OUT *)dst->data, (const LHS *)a->data,        \
                                (const RHS *)b->data, numel);                  \
    return status_ok();                                                        \
  }

#define DISPATCH_CPU_SUB(OUT, LHS, RHS, LNAME, RNAME)                          \
  if (a->dtype == CPU_DTYPE(LNAME) && b->dtype == CPU_DTYPE(RNAME)) {          \
    cpu_##LNAME##_##RNAME##_sub((OUT *)dst->data, (const LHS *)a->data,        \
                                (const RHS *)b->data, numel);                  \
    return status_ok();                                                        \
  }

#define DISPATCH_CPU_MUL(OUT, LHS, RHS, LNAME, RNAME)                          \
  if (a->dtype == CPU_DTYPE(LNAME) && b->dtype == CPU_DTYPE(RNAME)) {          \
    cpu_##LNAME##_##RNAME##_mul((OUT *)dst->data, (const LHS *)a->data,        \
                                (const RHS *)b->data, numel);                  \
    return status_ok();                                                        \
  }

#define DISPATCH_CPU_DIV(OUT, LHS, RHS, LNAME, RNAME)                          \
  if (a->dtype == CPU_DTYPE(LNAME) && b->dtype == CPU_DTYPE(RNAME)) {          \
    cpu_##LNAME##_##RNAME##_div((OUT *)dst->data, (const LHS *)a->data,        \
                                (const RHS *)b->data, numel);                  \
    return status_ok();                                                        \
  }

#define DISPATCH_CPU_MATMUL(OUT, LHS, RHS, LNAME, RNAME)                       \
  if (a->dtype == CPU_DTYPE(LNAME) && b->dtype == CPU_DTYPE(RNAME)) {          \
    cpu_##LNAME##_##RNAME##_matmul((OUT *)dst->data, (const LHS *)a->data,     \
                                   (const RHS *)b->data, (size_t)rows,         \
                                   (size_t)inner, (size_t)cols);               \
    return status_ok();                                                        \
  }

Ten_Status cpu_add(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {

  if (dst == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG,
                        "source or destination storage is NULL");

  if (!T_is_dtype_valid(a->dtype) || !T_is_dtype_valid(b->dtype) ||
      !T_is_dtype_valid(dst->dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported storage dtype");

  const DataType out_dtype = promotion_table[a->dtype][b->dtype];

  if (!T_is_dtype_valid(out_dtype) || T_get_dtype_size(out_dtype) == 0)
    return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                        "unsupported promotion result");

  if (dst->dtype != out_dtype)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "destination dtype does not match promotion result");

  if (numel == 0)
    return status_ok();

  if (dst->data == NULL || a->data == NULL || b->data == NULL)
    return status_error(TT_ERR_INVALID_STATE, "storage data is NULL");

  /* Dispatch to the appropriate typed implementation. */
  CPU_BINARY_COMBINATIONS(DISPATCH_CPU_ADD)

  return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                      "no CPU addition kernel for dtype combination");
}

Ten_Status cpu_sub(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {
  if (dst == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG,
                        "source or destination storage is NULL");

  if (!T_is_dtype_valid(a->dtype) || !T_is_dtype_valid(b->dtype) ||
      !T_is_dtype_valid(dst->dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported storage dtype");

  const DataType out_dtype = promotion_table[a->dtype][b->dtype];

  if (!T_is_dtype_valid(out_dtype) || T_get_dtype_size(out_dtype) == 0)
    return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                        "unsupported promotion result");

  if (dst->dtype != out_dtype)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "destination dtype does not match promotion result");

  if (numel == 0)
    return status_ok();

  if (dst->data == NULL || a->data == NULL || b->data == NULL)
    return status_error(TT_ERR_INVALID_STATE, "storage data is NULL");

  /* Dispatch to the appropriate typed implementation. */
  CPU_BINARY_COMBINATIONS(DISPATCH_CPU_SUB)

  return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                      "no CPU addition kernel for dtype combination");
}

Ten_Status cpu_mul(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {
  if (dst == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG,
                        "source or destination storage is NULL");

  if (!T_is_dtype_valid(a->dtype) || !T_is_dtype_valid(b->dtype) ||
      !T_is_dtype_valid(dst->dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported storage dtype");

  const DataType out_dtype = promotion_table[a->dtype][b->dtype];

  if (!T_is_dtype_valid(out_dtype) || T_get_dtype_size(out_dtype) == 0)
    return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                        "unsupported promotion result");

  if (dst->dtype != out_dtype)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "destination dtype does not match promotion result");

  if (numel == 0)
    return status_ok();

  if (dst->data == NULL || a->data == NULL || b->data == NULL)
    return status_error(TT_ERR_INVALID_STATE, "storage data is NULL");

  /* Dispatch to the appropriate typed implementation. */
  CPU_BINARY_COMBINATIONS(DISPATCH_CPU_MUL)

  return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                      "no CPU addition kernel for dtype combination");
}

Ten_Status cpu_div(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {
  if (dst == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG,
                        "source or destination storage is NULL");

  if (!T_is_dtype_valid(a->dtype) || !T_is_dtype_valid(b->dtype) ||
      !T_is_dtype_valid(dst->dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported storage dtype");

  const DataType out_dtype = promotion_table[a->dtype][b->dtype];

  if (!T_is_dtype_valid(out_dtype) || T_get_dtype_size(out_dtype) == 0)
    return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                        "unsupported promotion result");

  if (dst->dtype != out_dtype)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "destination dtype does not match promotion result");

  if (numel == 0)
    return status_ok();

  if (dst->data == NULL || a->data == NULL || b->data == NULL)
    return status_error(TT_ERR_INVALID_STATE, "storage data is NULL");

  /* Dispatch to the appropriate typed implementation. */
  CPU_BINARY_COMBINATIONS(DISPATCH_CPU_DIV)

  return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                      "no CPU addition kernel for dtype combination");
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

  CPU_BINARY_COMBINATIONS(DISPATCH_CPU_MATMUL)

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
