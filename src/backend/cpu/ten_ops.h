#ifndef TEN_CPU_OPS_H
#define TEN_CPU_OPS_H

#include "internal/ten_backend.h"
#include "ten/ten_status.h"
#include "ten/ten_tensor.h"
#include <math.h>
#include <string.h>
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

/* Cast Kernels : Cast_<Src>_<Dst>(Dst, src, n)
 * Complex -> reak is absent intentionally as it is not produced by the
 * promotion table
 * */
// Real -> real
#define CAST_RR_IN(DE, DT, SE, ST)                                             \
  static void cast_##SE##_##DE(void *d, const void *s, size_t n) {             \
    DT *o = (DT *)d;                                                           \
    const ST *i = (const ST *)s;                                               \
    for (size_t k = 0; k < n; ++k)                                             \
      o[k] = (DT)i[k];                                                         \
  }

#define CAST_RR_OUT(SE, ST, ...) REAL_INNER(CAST_RR_IN, SE, ST)
REAL_OUTER(CAST_RR_OUT)

// complex -> real
#define CAST_RC_IN(DE, DT, DR, SE, ST)                                         \
  static void cast_##SE##_##DE(void *d, const void *s, size_t n) {             \
    DT *o = (DT *)d;                                                           \
    const ST *i = (const ST *)s;                                               \
    for (size_t k = 0; k < n; ++k) {                                           \
      o[k].real = (DR)i[k];                                                    \
      o[k].imaginary = (DR)0;                                                  \
    }                                                                          \
  }
#define CAST_RC_OUT(SE, ST, ...) CPX_INNER(CAST_RC_IN, SE, ST)
REAL_OUTER(CAST_RC_OUT)

#define CAST_CC_IN(DE, DT, DR, SE, ST, SR)                                     \
  static void cast_##SE##_##DE(void *d, const void *s, size_t n) {             \
    DT *o = (DT *)d;                                                           \
    const ST *i = (const ST *)s;                                               \
    for (size_t k = 0; k < n; ++k) {                                           \
      o[k].real = (DR)i[k].real;                                               \
      o[k].imaginary = (DR)i[k].imaginary;                                     \
    }                                                                          \
  }
#define CAST_CC_OUT(SE, ST, SR) CPX_INNER(CAST_CC_IN, SE, ST, SR)
CPX_LIST(CAST_CC_OUT)

#define TBL_RR_IN(DE, DT, SE, ST) [SE][DE] = cast_##SE##_##DE,
#define TBL_RR_OUT(SE, ST, ...) REAL_INNER(TBL_RR_IN, SE, ST)

#define TBL_RC_IN(DE, DT, DR, SE, ST) [SE][DE] = cast_##SE##_##DE,
#define TBL_RC_OUT(SE, ST, ...) CPX_INNER(TBL_RC_IN, SE, ST)

#define TBL_CC_IN(DE, DT, DR, SE, ST, SR) [SE][DE] = cast_##SE##_##DE,
#define TBL_CC_OUT(SE, ST, SR) CPX_INNER(TBL_CC_IN, SE, ST, SR)
/*
 * REAL_OUTER(TBL_RR_OUT)
    |
    v
INT_LIST(TBL_RR_OUT) FLT_LIST(TBL_RR_OUT)
    |
    v
TBL_RR_OUT(I8, int8_t, INT8_MIN)
    |
    v
REAL_INNER(TBL_RR_IN, I8, int8_t)
    |
    v
TBL_RR_IN(I8, int8_t, I8, int8_t)
    |
    v
[I8][I8] = cast_I8_I8,
 * */

static const cast_fn cast_table[DTYPE_COUNT][DTYPE_COUNT] = {
    REAL_OUTER(TBL_RR_OUT) REAL_OUTER(TBL_RC_OUT) CPX_LIST(TBL_CC_OUT)};

// same type operation kernels <op>_<DTYPE>(out, a,b,n);
#define OP_INT(OPN, BUILTIN, E, T)                                             \
  static Ten_Status OPN##_##E(void *o_, const void *a_, const void *b_,        \
                              size_t n) {                                      \
    T *o = (T *)o_;                                                            \
    const T *a = (const T *)a_;                                                \
    const T *b = (const T *)b_;                                                \
    T r;                                                                       \
    for (size_t k = 0; k < n; ++k)                                             \
      if (BUILTIN(a[k], b[k], &r))                                             \
        return status_error(TT_ERR_OVERFLOW,                                   \
                            "integer overflow in " #OPN "_" #E);               \
    for (size_t k = 0; k < n; ++k)                                             \
      BUILTIN(a[k], b[k], &o[k]);                                              \
    return status_ok();                                                        \
  }

#define GEN_ADD_I(E, T, MIN) OP_INT(add, __builtin_add_overflow, E, T)
#define GEN_SUB_I(E, T, MIN) OP_INT(sub, __builtin_sub_overflow, E, T)
#define GEN_MUL_I(E, T, MIN) OP_INT(mul, __builtin_mul_overflow, E, T)

#define GEN_DIV_I(E, T, MIN)                                                   \
  static Ten_Status div_##E(void *o_, const void *a_, const void *b_,          \
                            size_t n) {                                        \
    T *o = (T *)o_;                                                            \
    const T *a = (const T *)a_;                                                \
    const T *b = (const T *)b_;                                                \
    for (size_t k = 0; k < n; ++k) {                                           \
      if (b[k] == 0)                                                           \
        return status_error(TT_ERR_OUT_OF_RANGE,                               \
                            "division by zero in div_" #E);                    \
      if ((T) - 1 < 0 && a[k] == (T)(MIN) && b[k] == (T) - 1)                  \
        return status_error(TT_ERR_OVERFLOW, "integer overflow in div_" #E);   \
    }                                                                          \
    for (size_t k = 0; k < n; ++k)                                             \
      o[k] = (T)(a[k] / b[k]);                                                 \
    return status_ok();                                                        \
  }

#define GEN_MATMUL_I(E, T, MIN)                                                \
  static Ten_Status matmul_##E(void *c_, const void *a_, const void *b_,       \
                               size_t M, size_t K, size_t N) {                 \
    T *c = (T *)c_;                                                            \
    const T *a = (const T *)a_;                                                \
    const T *b = (const T *)b_;                                                \
    memset(c, 0, M * N * sizeof(T));                                           \
    for (size_t i = 0; i < M; ++i)                                             \
      for (size_t k = 0; k < K; ++k) {                                         \
        const T aik = a[i * K + k];                                            \
        for (size_t j = 0; j < N; ++j) {                                       \
          T prod;                                                              \
          if (__builtin_mul_overflow(aik, b[k * N + j], &prod) ||              \
              __builtin_add_overflow(c[i * N + j], prod, &c[i * N + j]))       \
            return status_error(TT_ERR_OVERFLOW,                               \
                                "integer overflow in matmul_" #E);             \
        }                                                                      \
      }                                                                        \
    return status_ok();                                                        \
  }

#define OP_FLT(OPN, OPR, E, T)                                                 \
  static Ten_Status OPN##_##E(void *o_, const void *a_, const void *b_,        \
                              size_t n) {                                      \
    T *o = (T *)o_;                                                            \
    const T *a = (const T *)a_;                                                \
    const T *b = (const T *)b_;                                                \
    for (size_t k = 0; k < n; ++k)                                             \
      o[k] = a[k] OPR b[k];                                                    \
    return status_ok();                                                        \
  }

#define GEN_ADD_F(E, T) OP_FLT(add, +, E, T)
#define GEN_SUB_F(E, T) OP_FLT(sub, -, E, T)
#define GEN_MUL_F(E, T) OP_FLT(mul, *, E, T)
#define GEN_DIV_F(E, T) OP_FLT(div, /, E, T)
#define GEN_MATMUL_F(E, T)                                                     \
  static Ten_Status matmul_##E(void *c_, const void *a_, const void *b_,       \
                               size_t M, size_t K, size_t N) {                 \
    T *c = (T *)c_;                                                            \
    const T *a = (const T *)a_;                                                \
    const T *b = (const T *)b_;                                                \
    memset(c, 0, M * N * sizeof(T));                                           \
    for (size_t i = 0; i < M; ++i)                                             \
      for (size_t k = 0; k < K; ++k) {                                         \
        const T aik = a[i * K + k];                                            \
        for (size_t j = 0; j < N; ++j)                                         \
          c[i * N + j] += aik * b[k * N + j];                                  \
      }                                                                        \
    return status_ok();                                                        \
  }

#define OP_CPX(OPN, E, T, R, BODY)                                             \
  static Ten_Status OPN##_##E(void *o_, const void *a_, const void *b_,        \
                              size_t n) {                                      \
    T *o = (T *)o_;                                                            \
    const T *a = (const T *)a_;                                                \
    const T *b = (const T *)b_;                                                \
    for (size_t k = 0; k < n; ++k) {                                           \
      BODY(R)                                                                  \
      o[k].real = re;                                                          \
      o[k].imaginary = im;                                                     \
    }                                                                          \
    return status_ok();                                                        \
  }

#define BODY_ADD(R)                                                            \
  R re = a[k].real + b[k].real;                                                \
  R im = a[k].imaginary + b[k].imaginary;

#define BODY_SUB(R)                                                            \
  R re = a[k].real - b[k].real;                                                \
  R im = a[k].imaginary - b[k].imaginary;

#define BODY_MUL(R)                                                            \
  R re = a[k].real * b[k].real - a[k].imaginary * b[k].imaginary;              \
  R im = a[k].real * b[k].imaginary + a[k].imaginary * b[k].real;

#define BODY_DIV(R)                                                            \
  R div_c = b[k].real;                                                         \
  R div_d = b[k].imaginary;                                                    \
  R re;                                                                        \
  R im;                                                                        \
  if (fabs((double)div_c) >= fabs((double)div_d)) {                            \
    R div_r = div_d / div_c;                                                   \
    R div_den = div_c + div_d * div_r;                                         \
    re = (a[k].real + a[k].imaginary * div_r) / div_den;                       \
    im = (a[k].imaginary - a[k].real * div_r) / div_den;                       \
  } else {                                                                     \
    R div_r = div_c / div_d;                                                   \
    R div_den = div_c * div_r + div_d;                                         \
    re = (a[k].real * div_r + a[k].imaginary) / div_den;                       \
    im = (a[k].imaginary * div_r - a[k].real) / div_den;                       \
  }

#define GEN_ADD_C(E, T, R) OP_CPX(add, E, T, R, BODY_ADD)
#define GEN_SUB_C(E, T, R) OP_CPX(sub, E, T, R, BODY_SUB)
#define GEN_MUL_C(E, T, R) OP_CPX(mul, E, T, R, BODY_MUL)
#define GEN_DIV_C(E, T, R) OP_CPX(div, E, T, R, BODY_DIV)

#define GEN_MATMUL_C(E, T, R)                                                  \
  static Ten_Status matmul_##E(void *c_, const void *a_, const void *b_,       \
                               size_t M, size_t K, size_t N) {                 \
    T *c = (T *)c_;                                                            \
    const T *a = (const T *)a_;                                                \
    const T *b = (const T *)b_;                                                \
    memset(c, 0, M * N * sizeof(T));                                           \
    for (size_t i = 0; i < M; ++i)                                             \
      for (size_t k = 0; k < K; ++k) {                                         \
        const R ar = a[i * K + k].real, ai = a[i * K + k].imaginary;           \
        for (size_t j = 0; j < N; ++j) {                                       \
          const R br = b[k * N + j].real, bi = b[k * N + j].imaginary;         \
          c[i * N + j].real += ar * br - ai * bi;                              \
          c[i * N + j].imaginary += ar * bi + ai * br;                         \
        }                                                                      \
      }                                                                        \
    return status_ok();                                                        \
  }
INT_LIST(GEN_ADD_I)
INT_LIST(GEN_SUB_I)
INT_LIST(GEN_MUL_I)
INT_LIST(GEN_DIV_I)
INT_LIST(GEN_MATMUL_I)

FLT_LIST(GEN_ADD_F)
FLT_LIST(GEN_SUB_F)
FLT_LIST(GEN_MUL_F)
FLT_LIST(GEN_DIV_F)
FLT_LIST(GEN_MATMUL_F)

CPX_LIST(GEN_ADD_C)
CPX_LIST(GEN_SUB_C)
CPX_LIST(GEN_MUL_C)
CPX_LIST(GEN_DIV_C)
CPX_LIST(GEN_MATMUL_C)

#define TBL_ADD(E, ...) [TEN_ADD][E] = add_##E,
#define TBL_SUB(E, ...) [TEN_SUB][E] = sub_##E,
#define TBL_MUL(E, ...) [TEN_MUL][E] = mul_##E,
#define TBL_DIV(E, ...) [TEN_DIV][E] = div_##E,
#define TBL_MATMUL(E, ...) [E] = matmul_##E,

static const matmul_fn matmul_table[DTYPE_COUNT] = {
    INT_LIST(TBL_MATMUL) FLT_LIST(TBL_MATMUL) CPX_LIST(TBL_MATMUL)};

static const op_fn op_table[TEN_OP_COUNT][DTYPE_COUNT] = {
    INT_LIST(TBL_ADD) FLT_LIST(TBL_ADD) CPX_LIST(TBL_ADD) INT_LIST(TBL_SUB)
        FLT_LIST(TBL_SUB) CPX_LIST(TBL_SUB) INT_LIST(TBL_MUL) FLT_LIST(TBL_MUL)
            CPX_LIST(TBL_MUL) INT_LIST(TBL_DIV) FLT_LIST(TBL_DIV)
                CPX_LIST(TBL_DIV)};

Ten_Status cpu_add(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel);

Ten_Status cpu_sub(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel);

Ten_Status cpu_mul(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel);

Ten_Status cpu_div(TensorStorage *dst, const TensorStorage *a,
                   const TensorStorage *b, size_t numel);

Ten_Status cpu_matmul(TensorStorage *dst, const TensorStorage *a,
                      const TensorStorage *b, size_t M, size_t K, size_t N);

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

#endif /* TEN_CPU_OPS_H*/
