#include "ten/ten_types.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
 * Contract for every helper below:
 *  - out == NULL returns RNG_INVALID_ARG (checked before anything else).
 *  - *out is written only when RNG_OK is returned.
 */

RangeStatus T_checked_add_size(size_t a, size_t b, size_t *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  if (a > SIZE_MAX - b)
    return RNG_OVERFLOW;

  *out = a + b;
  return RNG_OK;
}
RangeStatus T_checked_mul_size(size_t a, size_t b, size_t *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  if (b == 0) {
    *out = 0;
    return RNG_OK;
  }

  if (a > SIZE_MAX / b)
    return RNG_OVERFLOW;

  *out = a * b;
  return RNG_OK;
}
RangeStatus T_check_i8_mul(i8 a, i8 b, i8 *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  i8 result;

  if (__builtin_mul_overflow(a, b, &result))
    return ((a < 0) != (b < 0)) ? RNG_UNDERFLOW : RNG_OVERFLOW;

  *out = result;
  return RNG_OK;
}
RangeStatus T_check_i16_mul(i16 a, i16 b, i16 *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  i16 result;

  if (__builtin_mul_overflow(a, b, &result))
    return ((a < 0) != (b < 0)) ? RNG_UNDERFLOW : RNG_OVERFLOW;

  *out = result;
  return RNG_OK;
}
RangeStatus T_check_i32_mul(i32 a, i32 b, i32 *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  i32 result;

  if (__builtin_mul_overflow(a, b, &result))
    return ((a < 0) != (b < 0)) ? RNG_UNDERFLOW : RNG_OVERFLOW;

  *out = result;
  return RNG_OK;
}
RangeStatus T_check_i64_mul(i64 a, i64 b, i64 *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  i64 result;

  if (__builtin_mul_overflow(a, b, &result))
    return ((a < 0) != (b < 0)) ? RNG_UNDERFLOW : RNG_OVERFLOW;

  *out = result;
  return RNG_OK;
}
RangeStatus T_check_i8_add(i8 a, i8 b, i8 *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  i8 result;

  if (__builtin_add_overflow(a, b, &result))
    return (a < 0 && b < 0) ? RNG_UNDERFLOW : RNG_OVERFLOW;

  *out = result;
  return RNG_OK;
}
RangeStatus T_check_i16_add(i16 a, i16 b, i16 *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  i16 result;

  if (__builtin_add_overflow(a, b, &result))
    return (a < 0 && b < 0) ? RNG_UNDERFLOW : RNG_OVERFLOW;

  *out = result;
  return RNG_OK;
}
RangeStatus T_check_i32_add(i32 a, i32 b, i32 *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  i32 result;

  if (__builtin_add_overflow(a, b, &result))
    return (a < 0 && b < 0) ? RNG_UNDERFLOW : RNG_OVERFLOW;

  *out = result;
  return RNG_OK;
}
RangeStatus T_check_i64_add(i64 a, i64 b, i64 *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  i64 result;

  if (__builtin_add_overflow(a, b, &result))
    return (a < 0 && b < 0) ? RNG_UNDERFLOW : RNG_OVERFLOW;

  *out = result;
  return RNG_OK;
}
RangeStatus T_check_u8_add(u8 a, u8 b, u8 *out) {
  if (out == NULL) {
    return RNG_INVALID_ARG;
  }
  if (a > U8_MAX - b) {
    return RNG_OVERFLOW;
  }
  *out = (u8)(a + b);
  return RNG_OK;
}
RangeStatus T_check_u16_add(u16 a, u16 b, u16 *out) {
  if (out == NULL) {
    return RNG_INVALID_ARG;
  }
  if (a > U16_MAX - b) {
    return RNG_OVERFLOW;
  }
  *out = (u16)(a + b);
  return RNG_OK;
}
RangeStatus T_check_u32_add(u32 a, u32 b, u32 *out) {
  if (out == NULL) {
    return RNG_INVALID_ARG;
  }
  if (a > U32_MAX - b) {
    return RNG_OVERFLOW;
  }
  *out = a + b;
  return RNG_OK;
}
RangeStatus T_check_u64_add(u64 a, u64 b, u64 *out) {
  if (out == NULL) {
    return RNG_INVALID_ARG;
  }
  if (a > U64_MAX - b) {
    return RNG_OVERFLOW;
  }
  *out = a + b;
  return RNG_OK;
}
RangeStatus T_check_u8_sub(u8 a, u8 b, u8 *out) {
  if (out == NULL) {
    return RNG_INVALID_ARG;
  }
  if (a < b) {
    return RNG_UNDERFLOW;
  }

  *out = (u8)(a - b);
  return RNG_OK;
}
RangeStatus T_check_u16_sub(u16 a, u16 b, u16 *out) {
  if (out == NULL) {
    return RNG_INVALID_ARG;
  }
  if (a < b) {
    return RNG_UNDERFLOW;
  }

  *out = (u16)(a - b);
  return RNG_OK;
}
RangeStatus T_check_u32_sub(u32 a, u32 b, u32 *out) {
  if (out == NULL) {
    return RNG_INVALID_ARG;
  }
  if (a < b) {
    return RNG_UNDERFLOW;
  }

  *out = a - b;
  return RNG_OK;
}
RangeStatus T_check_u64_sub(u64 a, u64 b, u64 *out) {
  if (out == NULL) {
    return RNG_INVALID_ARG;
  }
  if (a < b) {
    return RNG_UNDERFLOW;
  }

  *out = a - b;
  return RNG_OK;
}

/*
 * Floating-point addition policy:
 *  - NaN or infinite operands return RNG_INVALID_ARG.
 *  - A non-finite result from finite operands returns RNG_OVERFLOW, for both
 *    positive and negative magnitude overflow (no RNG_UNDERFLOW here).
 *  - No underflow status: IEEE-754 addition of two finite values is exact
 *    whenever the result is subnormal, so addition cannot lose precision to
 *    underflow. (Multiplication/division would need an explicit policy.)
 */
RangeStatus T_check_f32_add(f32 a, f32 b, f32 *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  if (!isfinite(a) || !isfinite(b))
    return RNG_INVALID_ARG;

  f32 result = a + b;

  if (!isfinite(result))
    return RNG_OVERFLOW;

  *out = result;
  return RNG_OK;
}
RangeStatus T_check_f64_add(f64 a, f64 b, f64 *out) {
  if (out == NULL)
    return RNG_INVALID_ARG;

  if (!isfinite(a) || !isfinite(b))
    return RNG_INVALID_ARG;

  f64 result = a + b;

  if (!isfinite(result))
    return RNG_OVERFLOW;

  *out = result;
  return RNG_OK;
}
