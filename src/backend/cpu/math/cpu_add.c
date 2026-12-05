#include "ten/ten_status.h"
#include <stddef.h>
#include <stdint.h>

/* ============================================================================
 * Elementwise Addition Kernels
 *
 * These kernels operate on contiguous buffers. Shape, device, dtype-promotion,
 * and stride handling belong to the core/dispatcher layer.
 *
 * Integer combinations use widened result types where possible. Operations
 * whose mathematical result can exceed INT64_MAX or INT64_MIN return
 * TT_ERR_OVERFLOW before writing any output elements.
 * ========================================================================== */

/*
 * Validate pointers. Empty operations are valid and do not dereference data.
 */
static Ten_Status validate_binary_args(const void *out, const void *a,
                                       const void *b, size_t numel) {
  if (numel == 0)
    return status_ok();

  if (out == NULL || a == NULL || b == NULL)
    return status_error(TT_ERR_INVALID_ARG,
                        "NULL pointer passed to binary operation");

  return status_ok();
}

/* ------------------------------- F32 -------------------------------------- */

static Ten_Status add_f32_u8(float *out, const float *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_f32_u16(float *out, const float *a, const uint16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_f32_u32(float *out, const float *a, const uint32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_f32_u64(double *out, const float *a, const uint64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_f32_i8(float *out, const float *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_f32_i16(float *out, const float *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_f32_i32(float *out, const float *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_f32_i64(double *out, const float *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_f32_f32(float *out, const float *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_f32_f64(double *out, const float *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

/* ------------------------------- F64 -------------------------------------- */

static Ten_Status add_f64_u8(double *out, const double *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_f64_u16(double *out, const double *a, const uint16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_f64_u32(double *out, const double *a, const uint32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_f64_u64(double *out, const double *a, const uint64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_f64_i8(double *out, const double *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_f64_i16(double *out, const double *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_f64_i32(double *out, const double *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_f64_i64(double *out, const double *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_f64_f32(double *out, const double *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_f64_f64(double *out, const double *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_i8_u8(int16_t *out, const int8_t *a, const uint8_t *b,
                            size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int16_t)a[i] + (int16_t)b[i];

  return status_ok();
}

static Ten_Status add_i8_u16(int32_t *out, const int8_t *a, const uint16_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)a[i] + (int32_t)b[i];

  return status_ok();
}

static Ten_Status add_i8_u32(int64_t *out, const int8_t *a, const uint32_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i8_u64(double *out, const int8_t *a, const uint64_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_i8_i8(int16_t *out, const int8_t *a, const int8_t *b,
                            size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int16_t)a[i] + (int16_t)b[i];

  return status_ok();
}

static Ten_Status add_i8_i16(int32_t *out, const int8_t *a, const int16_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)a[i] + (int32_t)b[i];

  return status_ok();
}

static Ten_Status add_i8_i32(int64_t *out, const int8_t *a, const int32_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i8_i64(int64_t *out, const int8_t *a, const int64_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* First pass: detect overflow before modifying output. */
  for (size_t i = 0; i < numel; ++i) {
    int64_t result;
    if (__builtin_add_overflow((int64_t)a[i], (int64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_i8_i64");
  }

  /* Second pass: every addition is now known to be representable. */
  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i8_f32(float *out, const int8_t *a, const float *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_i8_f64(double *out, const int8_t *a, const double *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

/* ------------------------------- I16 -------------------------------------- */

static Ten_Status add_i16_u8(int32_t *out, const int16_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)a[i] + (int32_t)b[i];

  return status_ok();
}

static Ten_Status add_i16_u16(int32_t *out, const int16_t *a, const uint16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)a[i] + (int32_t)b[i];

  return status_ok();
}

static Ten_Status add_i16_u32(int64_t *out, const int16_t *a, const uint32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i16_u64(double *out, const int16_t *a, const uint64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_i16_i8(int32_t *out, const int16_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)a[i] + (int32_t)b[i];

  return status_ok();
}

static Ten_Status add_i16_i16(int32_t *out, const int16_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)a[i] + (int32_t)b[i];

  return status_ok();
}

static Ten_Status add_i16_i32(int64_t *out, const int16_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i16_i64(int64_t *out, const int16_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* First pass: detect overflow before modifying output. */
  for (size_t i = 0; i < numel; ++i) {
    int64_t result;
    if (__builtin_add_overflow((int64_t)a[i], (int64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_i16_i64");
  }

  /* Second pass: every addition is now known to be representable. */
  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i16_f32(float *out, const int16_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_i16_f64(double *out, const int16_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

/* ------------------------------- I32 -------------------------------------- */

static Ten_Status add_i32_u8(int64_t *out, const int32_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i32_u16(int64_t *out, const int32_t *a, const uint16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i32_u32(int64_t *out, const int32_t *a, const uint32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i32_u64(double *out, const int32_t *a, const uint64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_i32_i8(int64_t *out, const int32_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i32_i16(int64_t *out, const int32_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i32_i32(int64_t *out, const int32_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i32_i64(int64_t *out, const int32_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* First pass: detect overflow before modifying output. */
  for (size_t i = 0; i < numel; ++i) {
    int64_t result;
    if (__builtin_add_overflow((int64_t)a[i], (int64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_i32_i64");
  }

  /* Second pass: every addition is now known to be representable. */
  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i32_f32(float *out, const int32_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_i32_f64(double *out, const int32_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

/* ------------------------------- I64 -------------------------------------- */

static Ten_Status add_i64_u8(int64_t *out, const int64_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* First pass: detect overflow before modifying output. */
  for (size_t i = 0; i < numel; ++i) {
    int64_t result;
    if (__builtin_add_overflow((int64_t)a[i], (int64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_i64_u8");
  }

  /* Second pass: every addition is now known to be representable. */
  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i64_u16(int64_t *out, const int64_t *a, const uint16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* First pass: detect overflow before modifying output. */
  for (size_t i = 0; i < numel; ++i) {
    int64_t result;
    if (__builtin_add_overflow((int64_t)a[i], (int64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_i64_u16");
  }

  /* Second pass: every addition is now known to be representable. */
  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i64_u32(int64_t *out, const int64_t *a, const uint32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* First pass: detect overflow before modifying output. */
  for (size_t i = 0; i < numel; ++i) {
    int64_t result;
    if (__builtin_add_overflow((int64_t)a[i], (int64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_i64_u32");
  }

  /* Second pass: every addition is now known to be representable. */
  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i64_u64(double *out, const int64_t *a, const uint64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_i64_i8(int64_t *out, const int64_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* First pass: detect overflow before modifying output. */
  for (size_t i = 0; i < numel; ++i) {
    int64_t result;
    if (__builtin_add_overflow((int64_t)a[i], (int64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_i64_i8");
  }

  /* Second pass: every addition is now known to be representable. */
  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i64_i16(int64_t *out, const int64_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* First pass: detect overflow before modifying output. */
  for (size_t i = 0; i < numel; ++i) {
    int64_t result;
    if (__builtin_add_overflow((int64_t)a[i], (int64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_i64_i16");
  }

  /* Second pass: every addition is now known to be representable. */
  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i64_i32(int64_t *out, const int64_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* First pass: detect overflow before modifying output. */
  for (size_t i = 0; i < numel; ++i) {
    int64_t result;
    if (__builtin_add_overflow((int64_t)a[i], (int64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_i64_i32");
  }

  /* Second pass: every addition is now known to be representable. */
  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i64_i64(int64_t *out, const int64_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* First pass: detect overflow before modifying output. */
  for (size_t i = 0; i < numel; ++i) {
    int64_t result;
    if (__builtin_add_overflow((int64_t)a[i], (int64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_i64_i64");
  }

  /* Second pass: every addition is now known to be representable. */
  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_i64_f32(double *out, const int64_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_i64_f64(double *out, const int64_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

/* ========================================================================== */
/* Unsigned left-hand operand kernels (U8/U16/U32/U64).                     */
/* Result policy: widen where possible; checked U64 for U64+unsigned;       */
/* F64 for combinations that cannot be represented by the chosen integer    */
/* result type. F64 conversion can lose integer precision above 2^53.       */
/* ========================================================================== */

/* ------------------------------- U8 -------------------------------------- */

static Ten_Status add_u8_u8(uint16_t *out, const uint8_t *a, const uint8_t *b,
                            size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint16_t)a[i] + (uint16_t)b[i];

  return status_ok();
}

static Ten_Status add_u8_u16(uint32_t *out, const uint8_t *a, const uint16_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint32_t)a[i] + (uint32_t)b[i];

  return status_ok();
}

static Ten_Status add_u8_u32(uint64_t *out, const uint8_t *a, const uint32_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u8_u64(uint64_t *out, const uint8_t *a, const uint64_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u8_i8(int16_t *out, const uint8_t *a, const int8_t *b,
                            size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int16_t)a[i] + (int16_t)b[i];

  return status_ok();
}

static Ten_Status add_u8_i16(int32_t *out, const uint8_t *a, const int16_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)a[i] + (int32_t)b[i];

  return status_ok();
}

static Ten_Status add_u8_i32(int64_t *out, const uint8_t *a, const int32_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_u8_i64(double *out, const uint8_t *a, const int64_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_u8_f32(float *out, const uint8_t *a, const float *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_u8_f64(double *out, const uint8_t *a, const double *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

/* ------------------------------- U16 -------------------------------------- */

static Ten_Status add_u16_u8(uint32_t *out, const uint16_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint32_t)a[i] + (uint32_t)b[i];

  return status_ok();
}

static Ten_Status add_u16_u16(uint32_t *out, const uint16_t *a,
                              const uint16_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint32_t)a[i] + (uint32_t)b[i];

  return status_ok();
}

static Ten_Status add_u16_u32(uint64_t *out, const uint16_t *a,
                              const uint32_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u16_u64(uint64_t *out, const uint16_t *a,
                              const uint64_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u16_i8(int32_t *out, const uint16_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)a[i] + (int32_t)b[i];

  return status_ok();
}

static Ten_Status add_u16_i16(int32_t *out, const uint16_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)a[i] + (int32_t)b[i];

  return status_ok();
}

static Ten_Status add_u16_i32(int64_t *out, const uint16_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_u16_i64(double *out, const uint16_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_u16_f32(float *out, const uint16_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] + (float)b[i];

  return status_ok();
}

static Ten_Status add_u16_f64(double *out, const uint16_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

/* ------------------------------- U32 -------------------------------------- */

static Ten_Status add_u32_u8(uint64_t *out, const uint32_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u32_u16(uint64_t *out, const uint32_t *a,
                              const uint16_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u32_u32(uint64_t *out, const uint32_t *a,
                              const uint32_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u32_u64(uint64_t *out, const uint32_t *a,
                              const uint64_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u32_i8(int64_t *out, const uint32_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_u32_i16(int64_t *out, const uint32_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_u32_i32(int64_t *out, const uint32_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)a[i] + (int64_t)b[i];

  return status_ok();
}

static Ten_Status add_u32_i64(double *out, const uint32_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_u32_f32(double *out, const uint32_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_u32_f64(double *out, const uint32_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

/* ------------------------------- U64 -------------------------------------- */

static Ten_Status add_u64_u8(uint64_t *out, const uint64_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight the entire operation: overflow leaves output unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    uint64_t result;
    if (__builtin_add_overflow((uint64_t)a[i], (uint64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_u64_u8");
  }
  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u64_u16(uint64_t *out, const uint64_t *a,
                              const uint16_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight the entire operation: overflow leaves output unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    uint64_t result;
    if (__builtin_add_overflow((uint64_t)a[i], (uint64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_u64_u16");
  }
  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u64_u32(uint64_t *out, const uint64_t *a,
                              const uint32_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight the entire operation: overflow leaves output unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    uint64_t result;
    if (__builtin_add_overflow((uint64_t)a[i], (uint64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_u64_u32");
  }
  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u64_u64(uint64_t *out, const uint64_t *a,
                              const uint64_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight the entire operation: overflow leaves output unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    uint64_t result;
    if (__builtin_add_overflow((uint64_t)a[i], (uint64_t)b[i], &result))
      return status_error(TT_ERR_OVERFLOW, "integer overflow in add_u64_u64");
  }
  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)a[i] + (uint64_t)b[i];

  return status_ok();
}

static Ten_Status add_u64_i8(double *out, const uint64_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_u64_i16(double *out, const uint64_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_u64_i32(double *out, const uint64_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_u64_i64(double *out, const uint64_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_u64_f32(double *out, const uint64_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}

static Ten_Status add_u64_f64(double *out, const uint64_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] + (double)b[i];

  return status_ok();
}
