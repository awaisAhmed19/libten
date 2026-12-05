
#include "ten/ten_status.h"
#include <stddef.h>
#include <stdint.h>

/* ============================================================================
 * Elementwise Division Kernels (out = a / b)
 *
 * These kernels operate on contiguous buffers. Shape, device, dtype-promotion,
 * and stride handling belong to the core/dispatcher layer.
 *
 * Output types follow promotion_table in core/ten_dtype.c.
 * Integer outputs truncate toward zero. A zero divisor returns
 * TT_ERR_OUT_OF_RANGE and MIN / -1 returns TT_ERR_OVERFLOW, before writing any
 * output elements. F32/F64 outputs follow IEEE 754 (x/0 is Inf, 0/0 is NaN).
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

static Ten_Status div_f32_u8(float *out, const float *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_f32_u16(float *out, const float *a, const uint16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_f32_u32(float *out, const float *a, const uint32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_f32_u64(double *out, const float *a, const uint64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_f32_i8(float *out, const float *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_f32_i16(float *out, const float *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_f32_i32(float *out, const float *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_f32_i64(double *out, const float *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_f32_f32(float *out, const float *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_f32_f64(double *out, const float *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

/* ------------------------------- F64 -------------------------------------- */

static Ten_Status div_f64_u8(double *out, const double *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_f64_u16(double *out, const double *a, const uint16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_f64_u32(double *out, const double *a, const uint32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_f64_u64(double *out, const double *a, const uint64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_f64_i8(double *out, const double *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_f64_i16(double *out, const double *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_f64_i32(double *out, const double *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_f64_i64(double *out, const double *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_f64_f32(double *out, const double *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_f64_f64(double *out, const double *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_i8_u8(int16_t *out, const int8_t *a, const uint8_t *b,
                            size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE, "division by zero in div_i8_u8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int16_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i8_u16(int32_t *out, const int8_t *a, const uint16_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i8_u16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i8_u32(int64_t *out, const int8_t *a, const uint32_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i8_u32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i8_u64(double *out, const int8_t *a, const uint64_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_i8_i8(int8_t *out, const int8_t *a, const int8_t *b,
                            size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE, "division by zero in div_i8_i8");
    if (a[i] == INT8_MIN && b[i] == -1)
      return status_error(TT_ERR_OVERFLOW, "integer overflow in div_i8_i8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int8_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i8_i16(int16_t *out, const int8_t *a, const int16_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i8_i16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int16_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i8_i32(int32_t *out, const int8_t *a, const int32_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i8_i32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i8_i64(int64_t *out, const int8_t *a, const int64_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i8_i64");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i8_f32(float *out, const int8_t *a, const float *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_i8_f64(double *out, const int8_t *a, const double *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

/* ------------------------------- I16 -------------------------------------- */

static Ten_Status div_i16_u8(int16_t *out, const int16_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i16_u8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int16_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i16_u16(int32_t *out, const int16_t *a, const uint16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i16_u16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i16_u32(int64_t *out, const int16_t *a, const uint32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i16_u32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i16_u64(double *out, const int16_t *a, const uint64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_i16_i8(int16_t *out, const int16_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i16_i8");
    if (a[i] == INT16_MIN && b[i] == -1)
      return status_error(TT_ERR_OVERFLOW, "integer overflow in div_i16_i8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int16_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i16_i16(int16_t *out, const int16_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i16_i16");
    if (a[i] == INT16_MIN && b[i] == -1)
      return status_error(TT_ERR_OVERFLOW, "integer overflow in div_i16_i16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int16_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i16_i32(int32_t *out, const int16_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i16_i32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i16_i64(int64_t *out, const int16_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i16_i64");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i16_f32(float *out, const int16_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_i16_f64(double *out, const int16_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

/* ------------------------------- I32 -------------------------------------- */

static Ten_Status div_i32_u8(int32_t *out, const int32_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i32_u8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i32_u16(int32_t *out, const int32_t *a, const uint16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i32_u16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i32_u32(int64_t *out, const int32_t *a, const uint32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i32_u32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i32_u64(double *out, const int32_t *a, const uint64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_i32_i8(int32_t *out, const int32_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i32_i8");
    if (a[i] == INT32_MIN && b[i] == -1)
      return status_error(TT_ERR_OVERFLOW, "integer overflow in div_i32_i8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i32_i16(int32_t *out, const int32_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i32_i16");
    if (a[i] == INT32_MIN && b[i] == -1)
      return status_error(TT_ERR_OVERFLOW, "integer overflow in div_i32_i16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i32_i32(int32_t *out, const int32_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i32_i32");
    if (a[i] == INT32_MIN && b[i] == -1)
      return status_error(TT_ERR_OVERFLOW, "integer overflow in div_i32_i32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i32_i64(int64_t *out, const int32_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i32_i64");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i32_f32(float *out, const int32_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_i32_f64(double *out, const int32_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

/* ------------------------------- I64 -------------------------------------- */

static Ten_Status div_i64_u8(int64_t *out, const int64_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i64_u8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i64_u16(int64_t *out, const int64_t *a, const uint16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i64_u16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i64_u32(int64_t *out, const int64_t *a, const uint32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i64_u32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i64_u64(double *out, const int64_t *a, const uint64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_i64_i8(int64_t *out, const int64_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i64_i8");
    if (a[i] == INT64_MIN && b[i] == -1)
      return status_error(TT_ERR_OVERFLOW, "integer overflow in div_i64_i8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i64_i16(int64_t *out, const int64_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i64_i16");
    if (a[i] == INT64_MIN && b[i] == -1)
      return status_error(TT_ERR_OVERFLOW, "integer overflow in div_i64_i16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i64_i32(int64_t *out, const int64_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i64_i32");
    if (a[i] == INT64_MIN && b[i] == -1)
      return status_error(TT_ERR_OVERFLOW, "integer overflow in div_i64_i32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i64_i64(int64_t *out, const int64_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_i64_i64");
    if (a[i] == INT64_MIN && b[i] == -1)
      return status_error(TT_ERR_OVERFLOW, "integer overflow in div_i64_i64");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_i64_f32(double *out, const int64_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_i64_f64(double *out, const int64_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

/* ========================================================================== */
/* Unsigned left-hand operand kernels (U8/U16/U32/U64).                     */
/* F64 conversion rounds integers above 2^53.                              */
/* ========================================================================== */

/* ------------------------------- U8 -------------------------------------- */

static Ten_Status div_u8_u8(uint8_t *out, const uint8_t *a, const uint8_t *b,
                            size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE, "division by zero in div_u8_u8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint8_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u8_u16(uint16_t *out, const uint8_t *a, const uint16_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u8_u16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint16_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u8_u32(uint32_t *out, const uint8_t *a, const uint32_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u8_u32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint32_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u8_u64(uint64_t *out, const uint8_t *a, const uint64_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u8_u64");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u8_i8(int16_t *out, const uint8_t *a, const int8_t *b,
                            size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE, "division by zero in div_u8_i8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int16_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u8_i16(int16_t *out, const uint8_t *a, const int16_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u8_i16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int16_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u8_i32(int32_t *out, const uint8_t *a, const int32_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u8_i32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u8_i64(int64_t *out, const uint8_t *a, const int64_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u8_i64");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u8_f32(float *out, const uint8_t *a, const float *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_u8_f64(double *out, const uint8_t *a, const double *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

/* ------------------------------- U16 -------------------------------------- */

static Ten_Status div_u16_u8(uint16_t *out, const uint16_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u16_u8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint16_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u16_u16(uint16_t *out, const uint16_t *a,
                              const uint16_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u16_u16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint16_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u16_u32(uint32_t *out, const uint16_t *a,
                              const uint32_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u16_u32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint32_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u16_u64(uint64_t *out, const uint16_t *a,
                              const uint64_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u16_u64");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u16_i8(int32_t *out, const uint16_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u16_i8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u16_i16(int32_t *out, const uint16_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u16_i16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u16_i32(int32_t *out, const uint16_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u16_i32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int32_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u16_i64(int64_t *out, const uint16_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u16_i64");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u16_f32(float *out, const uint16_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_u16_f64(double *out, const uint16_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

/* ------------------------------- U32 -------------------------------------- */

static Ten_Status div_u32_u8(uint32_t *out, const uint32_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u32_u8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint32_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u32_u16(uint32_t *out, const uint32_t *a,
                              const uint16_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u32_u16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint32_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u32_u32(uint32_t *out, const uint32_t *a,
                              const uint32_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u32_u32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint32_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u32_u64(uint64_t *out, const uint32_t *a,
                              const uint64_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u32_u64");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u32_i8(int64_t *out, const uint32_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u32_i8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u32_i16(int64_t *out, const uint32_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u32_i16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u32_i32(int64_t *out, const uint32_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u32_i32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u32_i64(int64_t *out, const uint32_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u32_i64");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (int64_t)((int64_t)a[i] / (int64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u32_f32(float *out, const uint32_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (float)a[i] / (float)b[i];

  return status_ok();
}

static Ten_Status div_u32_f64(double *out, const uint32_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

/* ------------------------------- U64 -------------------------------------- */

static Ten_Status div_u64_u8(uint64_t *out, const uint64_t *a, const uint8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u64_u8");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u64_u16(uint64_t *out, const uint64_t *a,
                              const uint16_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u64_u16");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u64_u32(uint64_t *out, const uint64_t *a,
                              const uint32_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u64_u32");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u64_u64(uint64_t *out, const uint64_t *a,
                              const uint64_t *b, size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  /* Preflight: on failure the output is left unchanged. */
  for (size_t i = 0; i < numel; ++i) {
    if (b[i] == 0)
      return status_error(TT_ERR_OUT_OF_RANGE,
                          "division by zero in div_u64_u64");
  }

  for (size_t i = 0; i < numel; ++i)
    out[i] = (uint64_t)((uint64_t)a[i] / (uint64_t)b[i]);

  return status_ok();
}

static Ten_Status div_u64_i8(double *out, const uint64_t *a, const int8_t *b,
                             size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_u64_i16(double *out, const uint64_t *a, const int16_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_u64_i32(double *out, const uint64_t *a, const int32_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_u64_i64(double *out, const uint64_t *a, const int64_t *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_u64_f32(double *out, const uint64_t *a, const float *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}

static Ten_Status div_u64_f64(double *out, const uint64_t *a, const double *b,
                              size_t numel) {
  Ten_Status status = validate_binary_args(out, a, b, numel);
  if (status.stype != TT_OK)
    return status;

  for (size_t i = 0; i < numel; ++i)
    out[i] = (double)a[i] / (double)b[i];

  return status_ok();
}
