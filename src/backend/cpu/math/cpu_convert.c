#include "cpu_convert.h"

#include <stddef.h>

/* X-macros cannot expand inside their own expansion, hence two copies. */
#define TEN_REAL_DTYPES(X)                                                     \
  X(I8, i8)                                                                    \
  X(I16, i16)                                                                  \
  X(I32, i32) X(I64, i64) X(U8, u8) X(U16, u16) X(U32, u32) X(U64, u64)        \
      X(F32, f32) X(F64, f64)

#define TEN_REAL_DTYPES_INNER(X)                                               \
  X(I8, i8)                                                                    \
  X(I16, i16)                                                                  \
  X(I32, i32) X(I64, i64) X(U8, u8) X(U16, u16) X(U32, u32) X(U64, u64)        \
      X(F32, f32) X(F64, f64)

#define CONVERT_TO_REAL(D, d)                                                  \
  case D: {                                                                    \
    d *out = (d *)dst;                                                         \
    for (size_t i = 0; i < numel; ++i)                                         \
      out[i] = (d)in[i];                                                       \
    return status_ok();                                                        \
  }

#define DEFINE_CONVERT_FROM_REAL(S, s)                                         \
  static Ten_Status convert_from_##s(void *dst, DataType dst_dtype,            \
                                     const void *src, size_t numel) {          \
    const s *in = (const s *)src;                                              \
    switch (dst_dtype) {                                                       \
      TEN_REAL_DTYPES_INNER(CONVERT_TO_REAL)                                   \
    case C64: {                                                                \
      c64 *out = (c64 *)dst;                                                   \
      for (size_t i = 0; i < numel; ++i)                                       \
        out[i] = (c64){(f32)in[i], 0.0f};                                      \
      return status_ok();                                                      \
    }                                                                          \
    case C128: {                                                               \
      c128 *out = (c128 *)dst;                                                 \
      for (size_t i = 0; i < numel; ++i)                                       \
        out[i] = (c128){(f64)in[i], 0.0};                                      \
      return status_ok();                                                      \
    }                                                                          \
    default:                                                                   \
      break;                                                                   \
    }                                                                          \
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported conversion");   \
  }

TEN_REAL_DTYPES(DEFINE_CONVERT_FROM_REAL)

static Ten_Status convert_from_c64(void *dst, DataType dst_dtype,
                                   const void *src, size_t numel) {
  const c64 *in = (const c64 *)src;

  switch (dst_dtype) {
  case C64: {
    c64 *out = (c64 *)dst;
    for (size_t i = 0; i < numel; ++i)
      out[i] = in[i];
    return status_ok();
  }
  case C128: {
    c128 *out = (c128 *)dst;
    for (size_t i = 0; i < numel; ++i)
      out[i] = (c128){(f64)in[i].real, (f64)in[i].imaginary};
    return status_ok();
  }
  default:
    break;
  }

  return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported conversion");
}

static Ten_Status convert_from_c128(void *dst, DataType dst_dtype,
                                    const void *src, size_t numel) {
  const c128 *in = (const c128 *)src;

  if (dst_dtype != C128)
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported conversion");

  c128 *out = (c128 *)dst;
  for (size_t i = 0; i < numel; ++i)
    out[i] = in[i];

  return status_ok();
}

#define CONVERT_DISPATCH(S, s)                                                 \
  case S:                                                                      \
    return convert_from_##s(dst, dst_dtype, src, numel);

Ten_Status cpu_convert(void *dst, DataType dst_dtype, const void *src,
                       DataType src_dtype, size_t numel) {
  if (numel == 0)
    return status_ok();

  if (dst == NULL || src == NULL)
    return status_error(TT_ERR_INVALID_ARG, "NULL pointer passed to convert");

  switch (src_dtype) {
    TEN_REAL_DTYPES(CONVERT_DISPATCH)
  case C64:
    return convert_from_c64(dst, dst_dtype, src, numel);
  case C128:
    return convert_from_c128(dst, dst_dtype, src, numel);
  default:
    return status_error(TT_ERR_DTYPE_UNSUPPORTED, "unsupported source dtype");
  }
}
