#include "cpu_binary.h"

#include "backend/cpu/ten_ops.h"
// #include "core/ten_dtype.c"
#include "cpu_convert.h"
#include "internal/ten_tensor.h"
#include "ten/ten_types.h"
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ============================================================================
 * Kernel signature: operands are already in the result dtype.
 * write == false runs the checks only and never touches out (preflight).
 * ========================================================================== */

typedef Ten_Status (*Ten_CpuBinaryFn)(void *out, const void *a, const void *b,
                                      size_t n, bool write);

#define KERNEL_ARGS                                                            \
  void *out, const void *a, const void *b, size_t n, bool write

/* ------------------------------ dtype lists ------------------------------- */

#define TEN_SINT_DTYPES(X)                                                     \
  X(I8, i8, INT8_MIN)                                                          \
  X(I16, i16, INT16_MIN) X(I32, i32, INT32_MIN) X(I64, i64, INT64_MIN)

#define TEN_UINT_DTYPES(X) X(U8, u8) X(U16, u16) X(U32, u32) X(U64, u64)

#define TEN_FLOAT_DTYPES(X) X(F32, f32) X(F64, f64)

/* ------------------------------- integers --------------------------------- */

#define DEFINE_INT_ARITH(OP, BUILTIN, d, MSG)                                  \
  static Ten_Status OP##_##d(KERNEL_ARGS) {                                    \
    d *o = (d *)out;                                                           \
    const d *x = (const d *)a;                                                 \
    const d *y = (const d *)b;                                                 \
    for (size_t i = 0; i < n; ++i) {                                           \
      d r;                                                                     \
      if (BUILTIN(x[i], y[i], &r))                                             \
        return status_error(TT_ERR_OVERFLOW, MSG);                             \
      if (write)                                                               \
        o[i] = r;                                                              \
    }                                                                          \
    return status_ok();                                                        \
  }

#define DEFINE_SINT_DIV(d, MINV)                                               \
  static Ten_Status div_##d(KERNEL_ARGS) {                                     \
    d *o = (d *)out;                                                           \
    const d *x = (const d *)a;                                                 \
    const d *y = (const d *)b;                                                 \
    for (size_t i = 0; i < n; ++i) {                                           \
      if (y[i] == 0)                                                           \
        return status_error(TT_ERR_OUT_OF_RANGE, "integer division by zero");  \
      if (x[i] == (MINV) && y[i] == (d) - 1)                                   \
        return status_error(TT_ERR_OVERFLOW, "integer overflow in div");       \
      if (write)                                                               \
        o[i] = (d)(x[i] / y[i]);                                               \
    }                                                                          \
    return status_ok();                                                        \
  }

#define DEFINE_UINT_DIV(d)                                                     \
  static Ten_Status div_##d(KERNEL_ARGS) {                                     \
    d *o = (d *)out;                                                           \
    const d *x = (const d *)a;                                                 \
    const d *y = (const d *)b;                                                 \
    for (size_t i = 0; i < n; ++i) {                                           \
      if (y[i] == 0)                                                           \
        return status_error(TT_ERR_OUT_OF_RANGE, "integer division by zero");  \
      if (write)                                                               \
        o[i] = (d)(x[i] / y[i]);                                               \
    }                                                                          \
    return status_ok();                                                        \
  }

#define DEFINE_SINT_KERNELS(D, d, MINV)                                        \
  DEFINE_INT_ARITH(add, __builtin_add_overflow, d, "integer overflow in add")  \
  DEFINE_INT_ARITH(sub, __builtin_sub_overflow, d, "integer overflow in sub")  \
  DEFINE_INT_ARITH(mul, __builtin_mul_overflow, d, "integer overflow in mul")  \
  DEFINE_SINT_DIV(d, MINV)

#define DEFINE_UINT_KERNELS(D, d)                                              \
  DEFINE_INT_ARITH(add, __builtin_add_overflow, d, "integer overflow in add")  \
  DEFINE_INT_ARITH(sub, __builtin_sub_overflow, d, "integer underflow in sub") \
  DEFINE_INT_ARITH(mul, __builtin_mul_overflow, d, "integer overflow in mul")  \
  DEFINE_UINT_DIV(d)

TEN_SINT_DTYPES(DEFINE_SINT_KERNELS)
TEN_UINT_DTYPES(DEFINE_UINT_KERNELS)

/* -------------------------------- floats ---------------------------------- */

#define DEFINE_FLOAT_OP(OP, SYM, d)                                            \
  static Ten_Status OP##_##d(KERNEL_ARGS) {                                    \
    if (!write)                                                                \
      return status_ok();                                                      \
    d *o = (d *)out;                                                           \
    const d *x = (const d *)a;                                                 \
    const d *y = (const d *)b;                                                 \
    for (size_t i = 0; i < n; ++i)                                             \
      o[i] = x[i] SYM y[i];                                                    \
    return status_ok();                                                        \
  }

#define DEFINE_FLOAT_KERNELS(D, d)                                             \
  DEFINE_FLOAT_OP(add, +, d)                                                   \
  DEFINE_FLOAT_OP(sub, -, d)                                                   \
  DEFINE_FLOAT_OP(mul, *, d)                                                   \
  DEFINE_FLOAT_OP(div, /, d)

TEN_FLOAT_DTYPES(DEFINE_FLOAT_KERNELS)

/* -------------------------------- complex --------------------------------- */

#define DEFINE_COMPLEX_KERNELS(d, F, ABS)                                      \
  static Ten_Status add_##d(KERNEL_ARGS) {                                     \
    if (!write)                                                                \
      return status_ok();                                                      \
    d *o = (d *)out;                                                           \
    const d *x = (const d *)a;                                                 \
    const d *y = (const d *)b;                                                 \
    for (size_t i = 0; i < n; ++i) {                                           \
      o[i].real = x[i].real + y[i].real;                                       \
      o[i].imaginary = x[i].imaginary + y[i].imaginary;                        \
    }                                                                          \
    return status_ok();                                                        \
  }                                                                            \
  static Ten_Status sub_##d(KERNEL_ARGS) {                                     \
    if (!write)                                                                \
      return status_ok();                                                      \
    d *o = (d *)out;                                                           \
    const d *x = (const d *)a;                                                 \
    const d *y = (const d *)b;                                                 \
    for (size_t i = 0; i < n; ++i) {                                           \
      o[i].real = x[i].real - y[i].real;                                       \
      o[i].imaginary = x[i].imaginary - y[i].imaginary;                        \
    }                                                                          \
    return status_ok();                                                        \
  }                                                                            \
  static Ten_Status mul_##d(KERNEL_ARGS) {                                     \
    if (!write)                                                                \
      return status_ok();                                                      \
    d *o = (d *)out;                                                           \
    const d *x = (const d *)a;                                                 \
    const d *y = (const d *)b;                                                 \
    for (size_t i = 0; i < n; ++i) {                                           \
      const F ar = x[i].real, ai = x[i].imaginary;                             \
      const F br = y[i].real, bi = y[i].imaginary;                             \
      o[i].real = ar * br - ai * bi;                                           \
      o[i].imaginary = ar * bi + ai * br;                                      \
    }                                                                          \
    return status_ok();                                                        \
  }                                                                            \
  static Ten_Status div_##d(KERNEL_ARGS) {                                     \
    if (!write)                                                                \
      return status_ok();                                                      \
    d *o = (d *)out;                                                           \
    const d *x = (const d *)a;                                                 \
    const d *y = (const d *)b;                                                 \
    for (size_t i = 0; i < n; ++i) {                                           \
      const F ar = x[i].real, ai = x[i].imaginary;                             \
      const F br = y[i].real, bi = y[i].imaginary;                             \
      F re, im;                                                                \
      /* Smith's algorithm: avoids overflow in br*br + bi*bi. */               \
      if (ABS(br) >= ABS(bi)) {                                                \
        const F ratio = bi / br;                                               \
        const F den = br + bi * ratio;                                         \
        re = (ar + ai * ratio) / den;                                          \
        im = (ai - ar * ratio) / den;                                          \
      } else {                                                                 \
        const F ratio = br / bi;                                               \
        const F den = br * ratio + bi;                                         \
        re = (ar * ratio + ai) / den;                                          \
        im = (ai * ratio - ar) / den;                                          \
      }                                                                        \
      o[i].real = re;                                                          \
      o[i].imaginary = im;                                                     \
    }                                                                          \
    return status_ok();                                                        \
  }

DEFINE_COMPLEX_KERNELS(c64, f32, fabsf)
DEFINE_COMPLEX_KERNELS(c128, f64, fabs)

/* ----------------------------- dispatch table ----------------------------- */

#define KERNEL_ROW(OP)                                                         \
  [I8] = OP##_i8, [I16] = OP##_i16, [I32] = OP##_i32, [I64] = OP##_i64,        \
  [U8] = OP##_u8, [U16] = OP##_u16, [U32] = OP##_u32, [U64] = OP##_u64,        \
  [F32] = OP##_f32, [F64] = OP##_f64, [C64] = OP##_c64, [C128] = OP##_c128

static const Ten_CpuBinaryFn kernels[TEN_CPU_BINARY_OP_COUNT][DTYPE_COUNT] = {
    [TEN_CPU_ADD] = {KERNEL_ROW(add)},
    [TEN_CPU_SUB] = {KERNEL_ROW(sub)},
    [TEN_CPU_MUL] = {KERNEL_ROW(mul)},
    [TEN_CPU_DIV] = {KERNEL_ROW(div)},
};

/* ------------------------------- engine ----------------------------------- */

#define BINARY_CHUNK 512

typedef union {
  max_align_t align;
  unsigned char bytes[BINARY_CHUNK * sizeof(c128)];
} ChunkBuf;

static Ten_Status binary_pass(Ten_CpuBinaryFn fn, void *out, DataType out_dtype,
                              const void *a, DataType a_dtype, const void *b,
                              DataType b_dtype, size_t numel, bool write) {
  const size_t out_size = T_get_dtype_size(out_dtype);
  const size_t a_size = T_get_dtype_size(a_dtype);
  const size_t b_size = T_get_dtype_size(b_dtype);

  ChunkBuf a_buf;
  ChunkBuf b_buf;

  for (size_t off = 0; off < numel; off += BINARY_CHUNK) {
    size_t n = numel - off;
    if (n > BINARY_CHUNK)
      n = BINARY_CHUNK;

    const void *pa = (const unsigned char *)a + off * a_size;
    const void *pb = (const unsigned char *)b + off * b_size;
    Ten_Status status;

    if (a_dtype != out_dtype) {
      status = cpu_convert(a_buf.bytes, out_dtype, pa, a_dtype, n);
      if (status.stype != TT_OK)
        return status;
      pa = a_buf.bytes;
    }

    if (b_dtype != out_dtype) {
      status = cpu_convert(b_buf.bytes, out_dtype, pb, b_dtype, n);
      if (status.stype != TT_OK)
        return status;
      pb = b_buf.bytes;
    }

    status = fn((unsigned char *)out + off * out_size, pa, pb, n, write);
    if (status.stype != TT_OK)
      return status;
  }

  return status_ok();
}

static bool bytes_fit(size_t numel, DataType dtype) {
  size_t bytes = 0;
  return T_checked_mul_size(numel, T_get_dtype_size(dtype), &bytes) == RNG_OK;
}

Ten_Status cpu_binary(TenMathOps op, void *out, DataType out_dtype,
                      const void *a, DataType a_dtype, const void *b,
                      DataType b_dtype, size_t numel) {
  if ((unsigned)op >= (unsigned)TEN_CPU_BINARY_OP_COUNT)
    return status_error(TT_ERR_INVALID_ARG, "invalid binary operation");

  if (!T_is_dtype_valid(a_dtype) || !T_is_dtype_valid(b_dtype) ||
      !T_is_dtype_valid(out_dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported dtype");

  if (promotion_table[a_dtype][b_dtype] != out_dtype)
    return status_error(TT_ERR_DTYPE_MISMATCH,
                        "output dtype does not match promotion result");

  const Ten_CpuBinaryFn fn = kernels[op][out_dtype];

  if (fn == NULL)
    return status_error(TT_ERR_DTYPE_UNSUPPORTED,
                        "operation not implemented for dtype");

  if (numel == 0)
    return status_ok();

  if (out == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG,
                        "NULL pointer passed to binary operation");

  if (!bytes_fit(numel, out_dtype) || !bytes_fit(numel, a_dtype) ||
      !bytes_fit(numel, b_dtype))
    return status_error(TT_ERR_OVERFLOW, "binary operation size overflow");

  /* Integer results can fail midway: preflight so out stays unchanged. */
  if (T_is_dtype_int(out_dtype)) {
    Ten_Status status =
        binary_pass(fn, out, out_dtype, a, a_dtype, b, b_dtype, numel, false);
    if (status.stype != TT_OK)
      return status;
  }

  return binary_pass(fn, out, out_dtype, a, a_dtype, b, b_dtype, numel, true);
}

/* --------------- TensorStorage wrappers (declared in ten_ops.h) ----------- */

static bool storage_has_capacity(const TensorStorage *s, size_t numel) {
  size_t bytes = 0;

  if (T_checked_mul_size(numel, T_get_dtype_size(s->dtype), &bytes) != RNG_OK)
    return false;

  return bytes <= s->n_bytes;
}

static Ten_Status binary_storage(TenMathOps op, TensorStorage *dst,
                                 const TensorStorage *a, const TensorStorage *b,
                                 size_t numel) {
  if (dst == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG,
                        "source or destination storage is NULL");

  if (!T_is_dtype_valid(a->dtype) || !T_is_dtype_valid(b->dtype) ||
      !T_is_dtype_valid(dst->dtype))
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported storage dtype");

  if (numel == 0)
    return status_ok();

  if (dst->data == NULL || a->data == NULL || b->data == NULL)
    return status_error(TT_ERR_INVALID_STATE, "storage data is NULL");

  if (!storage_has_capacity(dst, numel) || !storage_has_capacity(a, numel) ||
      !storage_has_capacity(b, numel))
    return status_error(TT_ERR_OUT_OF_RANGE, "storage is too small");

  return cpu_binary(op, dst->data, dst->dtype, a->data, a->dtype, b->data,
                    b->dtype, numel);
}

Ten_Status cpu_add(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {
  return binary_storage(TEN_CPU_ADD, dst, a, b, numel);
}

Ten_Status cpu_sub(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {
  return binary_storage(TEN_CPU_SUB, dst, a, b, numel);
}

Ten_Status cpu_mul(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {
  return binary_storage(TEN_CPU_MUL, dst, a, b, numel);
}

Ten_Status cpu_div(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel) {
  return binary_storage(TEN_CPU_DIV, dst, a, b, numel);
}
