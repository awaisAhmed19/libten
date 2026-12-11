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
#define CPU_DTYPE_i8 I8
#define CPU_DTYPE_i16 I16
#define CPU_DTYPE_i32 I32
#define CPU_DTYPE_i64 I64

#define CPU_DTYPE_u8 U8
#define CPU_DTYPE_u16 U16
#define CPU_DTYPE_u32 U32
#define CPU_DTYPE_u64 U64

#define CPU_DTYPE_f32 F32
#define CPU_DTYPE_f64 F64

#define CPU_DTYPE_IMPL(name) CPU_DTYPE_##name
#define CPU_DTYPE(name) CPU_DTYPE_IMPL(name)
#define CPU_BINARY_COMBINATIONS(X)                                             \
  /* I8 */                                                                     \
  X(i8, i8, i8, i8, i8)                                                        \
  X(i16, i8, i16, i8, i16)                                                     \
  X(i32, i8, i32, i8, i32)                                                     \
  X(i64, i8, i64, i8, i64)                                                     \
  X(i16, i8, u8, i8, u8)                                                       \
  X(i32, i8, u16, i8, u16)                                                     \
  X(i64, i8, u32, i8, u32)                                                     \
  X(f64, i8, u64, i8, u64)                                                     \
  X(f32, i8, f32, i8, f32)                                                     \
  X(f64, i8, f64, i8, f64)                                                     \
  /* I16 */                                                                    \
  X(i16, i16, i8, i16, i8)                                                     \
  X(i16, i16, i16, i16, i16)                                                   \
  X(i32, i16, i32, i16, i32)                                                   \
  X(i64, i16, i64, i16, i64)                                                   \
  X(i16, i16, u8, i16, u8)                                                     \
  X(i32, i16, u16, i16, u16)                                                   \
  X(i64, i16, u32, i16, u32)                                                   \
  X(f64, i16, u64, i16, u64)                                                   \
  X(f32, i16, f32, i16, f32)                                                   \
  X(f64, i16, f64, i16, f64)                                                   \
  /* I32 */                                                                    \
  X(i32, i32, i8, i32, i8)                                                     \
  X(i32, i32, i16, i32, i16)                                                   \
  X(i32, i32, i32, i32, i32)                                                   \
  X(i64, i32, i64, i32, i64)                                                   \
  X(i32, i32, u8, i32, u8)                                                     \
  X(i32, i32, u16, i32, u16)                                                   \
  X(i64, i32, u32, i32, u32)                                                   \
  X(f64, i32, u64, i32, u64)                                                   \
  X(f32, i32, f32, i32, f32)                                                   \
  X(f64, i32, f64, i32, f64)                                                   \
  /* I64 */                                                                    \
  X(i64, i64, i8, i64, i8)                                                     \
  X(i64, i64, i16, i64, i16)                                                   \
  X(i64, i64, i32, i64, i32)                                                   \
  X(i64, i64, i64, i64, i64)                                                   \
  X(i64, i64, u8, i64, u8)                                                     \
  X(i64, i64, u16, i64, u16)                                                   \
  X(i64, i64, u32, i64, u32)                                                   \
  X(f64, i64, u64, i64, u64)                                                   \
  X(f64, i64, f32, i64, f32)                                                   \
  X(f64, i64, f64, i64, f64)                                                   \
  /* U8 */                                                                     \
  X(i16, u8, i8, u8, i8)                                                       \
  X(i16, u8, i16, u8, i16)                                                     \
  X(i32, u8, i32, u8, i32)                                                     \
  X(i64, u8, i64, u8, i64)                                                     \
  X(u8, u8, u8, u8, u8)                                                        \
  X(u16, u8, u16, u8, u16)                                                     \
  X(u32, u8, u32, u8, u32)                                                     \
  X(u64, u8, u64, u8, u64)                                                     \
  X(f32, u8, f32, u8, f32)                                                     \
  X(f64, u8, f64, u8, f64)                                                     \
  /* U16 */                                                                    \
  X(i32, u16, i8, u16, i8)                                                     \
  X(i32, u16, i16, u16, i16)                                                   \
  X(i32, u16, i32, u16, i32)                                                   \
  X(i64, u16, i64, u16, i64)                                                   \
  X(u16, u16, u8, u16, u8)                                                     \
  X(u16, u16, u16, u16, u16)                                                   \
  X(u32, u16, u32, u16, u32)                                                   \
  X(u64, u16, u64, u16, u64)                                                   \
  X(f32, u16, f32, u16, f32)                                                   \
  X(f64, u16, f64, u16, f64)                                                   \
  /* U32 */                                                                    \
  X(i64, u32, i8, u32, i8)                                                     \
  X(i64, u32, i16, u32, i16)                                                   \
  X(i64, u32, i32, u32, i32)                                                   \
  X(i64, u32, i64, u32, i64)                                                   \
  X(u32, u32, u8, u32, u8)                                                     \
  X(u32, u32, u16, u32, u16)                                                   \
  X(u32, u32, u32, u32, u32)                                                   \
  X(u64, u32, u64, u32, u64)                                                   \
  X(f32, u32, f32, u32, f32)                                                   \
  X(f64, u32, f64, u32, f64)                                                   \
  /* U64 */                                                                    \
  X(f64, u64, i8, u64, i8)                                                     \
  X(f64, u64, i16, u64, i16)                                                   \
  X(f64, u64, i32, u64, i32)                                                   \
  X(f64, u64, i64, u64, i64)                                                   \
  X(u64, u64, u8, u64, u8)                                                     \
  X(u64, u64, u16, u64, u16)                                                   \
  X(u64, u64, u32, u64, u32)                                                   \
  X(u64, u64, u64, u64, u64)                                                   \
  X(f64, u64, f32, u64, f32)                                                   \
  X(f64, u64, f64, u64, f64)                                                   \
  /* F32 */                                                                    \
  X(f32, f32, i8, f32, i8)                                                     \
  X(f32, f32, i16, f32, i16)                                                   \
  X(f32, f32, i32, f32, i32)                                                   \
  X(f64, f32, i64, f32, i64)                                                   \
  X(f32, f32, u8, f32, u8)                                                     \
  X(f32, f32, u16, f32, u16)                                                   \
  X(f32, f32, u32, f32, u32)                                                   \
  X(f64, f32, u64, f32, u64)                                                   \
  X(f32, f32, f32, f32, f32)                                                   \
  X(f64, f32, f64, f32, f64)                                                   \
  /* F64 */                                                                    \
  X(f64, f64, i8, f64, i8)                                                     \
  X(f64, f64, i16, f64, i16)                                                   \
  X(f64, f64, i32, f64, i32)                                                   \
  X(f64, f64, i64, f64, i64)                                                   \
  X(f64, f64, u8, f64, u8)                                                     \
  X(f64, f64, u16, f64, u16)                                                   \
  X(f64, f64, u32, f64, u32)                                                   \
  X(f64, f64, u64, f64, u64)                                                   \
  X(f64, f64, f32, f64, f32)                                                   \
  X(f64, f64, f64, f64, f64)                                                   \
  // /* C64 */ \
  // X(c64, c64, i8, c64, i8) \
  // X(c64, c64, i16, c64, i16) \
  // X(c64, c64, i32, c64, i32) \
  // X(c64, c64, i64, c64, i64) \
  // X(c64, c64, u8, c64, u8) \
  // X(c64, c64, u16, c64, u16) \
  // X(c64, c64, u32, c64, u32) \
  // X(c64, c64, u64, c64, u64) \
  // X(c64, c64, f32, c64, f32) \
  // X(c128, c64, f64, c64, f64) \
  // X(c64, c64, c64, c64, c64) \
  // X(c128, c64, c128, c64, c128) \
  // /* C128 */ \
  // X(c128, c128, i8, c128, i8) \
  // X(c128, c128, i16, c128, i16) \
  // X(c128, c128, i32, c128, i32) \
  // X(c128, c128, i64, c128, i64) \
  // X(c128, c128, u8, c128, u8) \
  // X(c128, c128, u16, c128, u16) \
  // X(c128, c128, u32, c128, u32) \
  // X(c128, c128, u64, c128, u64) \
  // X(c128, c128, f32, c128, f32) \
  // X(c128, c128, f64, c128, f64) \
  // X(c128, c128, c64, c128, c64) \ X(c128, c128, c128, c128, c128)
#define DECLARE_CPU_ADD(OUT, LHS, RHS, LNAME, RNAME)                           \
  void cpu_##LNAME##_##RNAME##_add(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel);

CPU_BINARY_COMBINATIONS(DECLARE_CPU_ADD)

#undef DECLARE_CPU_ADD

#define DECLARE_CPU_SUB(OUT, LHS, RHS, LNAME, RNAME)                           \
  void cpu_##LNAME##_##RNAME##_sub(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel);

CPU_BINARY_COMBINATIONS(DECLARE_CPU_SUB)

#undef DECLARE_CPU_SUB

#define DECLARE_CPU_MUL(OUT, LHS, RHS, LNAME, RNAME)                           \
  void cpu_##LNAME##_##RNAME##_mul(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel);

CPU_BINARY_COMBINATIONS(DECLARE_CPU_MUL)

#undef DECLARE_CPU_MUL

#define DECLARE_CPU_DIV(OUT, LHS, RHS, LNAME, RNAME)                           \
  void cpu_##LNAME##_##RNAME##_div(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel);

CPU_BINARY_COMBINATIONS(DECLARE_CPU_DIV)

#undef DECLARE_CPU_DIV

#define DECLARE_CPU_MATMUL(OUT, LHS, RHS, LNAME, RNAME)                        \
  void cpu_##LNAME##_##RNAME##_matmul(OUT *restrict out,                       \
                                      const LHS *restrict lhs,                 \
                                      const RHS *restrict rhs, size_t numel);

CPU_BINARY_COMBINATIONS(DECLARE_CPU_MATMUL)

#undef DECLARE_CPU_MATMUL

#define DEFINE_CPU_ADD(OUT, LHS, RHS, LNAME, RNAME)                            \
  void cpu_##LNAME##_##RNAME##_add(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel) {    \
    for (size_t i = 0; i < numel; ++i) {                                       \
      out[i] = (OUT)lhs[i] + (OUT)rhs[i];                                      \
    }                                                                          \
  }                                                                            \
  CPU_BINARY_COMBINATIONS(DEFINE_CPU_ADD)

#undef DEFINE_CPU_ADD

#define DEFINE_CPU_SUB(OUT, LHS, RHS, LNAME, RNAME)                            \
  void cpu_##LNAME##_##RNAME##_sub(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel) {    \
    for (size_t i = 0; i < numel; ++i) {                                       \
      out[i] = (OUT)lhs[i] - (OUT)rhs[i];                                      \
    }                                                                          \
  }                                                                            \
  CPU_BINARY_COMBINATIONS(DEFINE_CPU_SUB)

#undef DEFINE_CPU_SUB

#define DEFINE_CPU_MUL(OUT, LHS, RHS, LNAME, RNAME)                            \
  void cpu_##LNAME##_##RNAME##_mul(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel) {    \
    for (size_t i = 0; i < numel; ++i) {                                       \
      out[i] = (OUT)lhs[i] * (OUT)rhs[i];                                      \
    }                                                                          \
  }                                                                            \
  CPU_BINARY_COMBINATIONS(DEFINE_CPU_MUL)

#undef DEFINE_CPU_MUL

#define DEFINE_CPU_DIV(OUT, LHS, RHS, LNAME, RNAME)                            \
  void cpu_##LNAME##_##RNAME##_div(OUT *restrict out, const LHS *restrict lhs, \
                                   const RHS *restrict rhs, size_t numel) {    \
    for (size_t i = 0; i < numel; ++i) {                                       \
      out[i] = (OUT)lhs[i] / (OUT)rhs[i];                                      \
    }                                                                          \
  }                                                                            \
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
