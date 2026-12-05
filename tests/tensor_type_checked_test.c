/*
 * Boundary tests for the arithmetic helpers in ten_type_checked.c.
 *
 * Build this as a test executable alongside ten_type_checked.c and the
 * project's include directory. The declarations below make this test
 * independent of whether ten_types.h also publishes the helper prototypes.
 */
#include "ten/ten_types.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Arithmetic helper declarations. */
RangeStatus T_checked_add_size(size_t a, size_t b, size_t *out);
RangeStatus T_checked_mul_size(size_t a, size_t b, size_t *out);

#define DECL_SIGNED_HELPERS(T, suffix)                                         \
  RangeStatus T_check_##suffix##_add(T a, T b, T *out);                        \
  RangeStatus T_check_##suffix##_mul(T a, T b, T *out)
#define DECL_UNSIGNED_HELPERS(T, suffix)                                       \
  RangeStatus T_check_##suffix##_add(T a, T b, T *out);                        \
  RangeStatus T_check_##suffix##_sub(T a, T b, T *out)

DECL_SIGNED_HELPERS(i8, i8);
DECL_SIGNED_HELPERS(i16, i16);
DECL_SIGNED_HELPERS(i32, i32);
DECL_SIGNED_HELPERS(i64, i64);
DECL_UNSIGNED_HELPERS(u8, u8);
DECL_UNSIGNED_HELPERS(u16, u16);
DECL_UNSIGNED_HELPERS(u32, u32);
DECL_UNSIGNED_HELPERS(u64, u64);

RangeStatus T_check_f32_add(f32 a, f32 b, f32 *out);
RangeStatus T_check_f64_add(f64 a, f64 b, f64 *out);

static unsigned tests_run;
static unsigned tests_failed;

#define EXPECT_STATUS(expr, expected)                                          \
  do {                                                                         \
    RangeStatus got_ = (expr);                                                 \
    ++tests_run;                                                               \
    if (got_ != (expected)) {                                                  \
      fprintf(stderr, "FAIL %s:%d: %s returned %d, expected %d\n", __FILE__,   \
              __LINE__, #expr, (int)got_, (int)(expected));                    \
      ++tests_failed;                                                          \
    }                                                                          \
  } while (0)

#define EXPECT_EQ(actual, expected)                                            \
  do {                                                                         \
    long double got_ = (long double)(actual);                                  \
    long double want_ = (long double)(expected);                               \
    ++tests_run;                                                               \
    if (got_ != want_) {                                                       \
      fprintf(stderr, "FAIL %s:%d: %s = %.21Lg, expected %.21Lg\n", __FILE__,  \
              __LINE__, #actual, got_, want_);                                 \
      ++tests_failed;                                                          \
    }                                                                          \
  } while (0)

#define EXPECT_TRUE(expr)                                                      \
  do {                                                                         \
    ++tests_run;                                                               \
    if (!(expr)) {                                                             \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);          \
      ++tests_failed;                                                          \
    }                                                                          \
  } while (0)

/*
 * Runs a call that must fail and verifies the output variable still holds
 * its sentinel afterwards. `expr` must pass &var as its output pointer.
 */
#define EXPECT_FAILS_UNCHANGED(expr, expected, var, sentinel)                  \
  do {                                                                         \
    (var) = (sentinel);                                                        \
    EXPECT_STATUS(expr, expected);                                             \
    EXPECT_EQ(var, sentinel);                                                  \
  } while (0)

static void test_size_arithmetic(void) {
  size_t out = 123;
  const size_t sentinel = 123;
  const size_t half_bits = (sizeof(size_t) * CHAR_BIT) / 2;
  const size_t root = SIZE_MAX >> half_bits; /* 2^(bits/2) - 1 */

  /* Addition: ordinary values and exact boundaries. */
  EXPECT_STATUS(T_checked_add_size(0, 0, &out), RNG_OK);
  EXPECT_EQ(out, 0);
  EXPECT_STATUS(T_checked_add_size(0, SIZE_MAX, &out), RNG_OK);
  EXPECT_EQ(out, SIZE_MAX);
  EXPECT_STATUS(T_checked_add_size(SIZE_MAX, 0, &out), RNG_OK);
  EXPECT_EQ(out, SIZE_MAX);
  EXPECT_STATUS(T_checked_add_size(SIZE_MAX - 1, 1, &out), RNG_OK);
  EXPECT_EQ(out, SIZE_MAX);
  EXPECT_STATUS(T_checked_add_size(SIZE_MAX / 2, SIZE_MAX / 2 + 1, &out),
                RNG_OK);
  EXPECT_EQ(out, SIZE_MAX);
  EXPECT_FAILS_UNCHANGED(T_checked_add_size(SIZE_MAX, 1, &out), RNG_OVERFLOW,
                         out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_checked_add_size(1, SIZE_MAX, &out), RNG_OVERFLOW,
                         out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_checked_add_size(SIZE_MAX, SIZE_MAX, &out),
                         RNG_OVERFLOW, out, sentinel);
  EXPECT_FAILS_UNCHANGED(
      T_checked_add_size(SIZE_MAX / 2 + 1, SIZE_MAX / 2 + 1, &out),
      RNG_OVERFLOW, out, sentinel);
  EXPECT_STATUS(T_checked_add_size(1, 2, NULL), RNG_INVALID_ARG);
  EXPECT_STATUS(T_checked_add_size(SIZE_MAX, SIZE_MAX, NULL), RNG_INVALID_ARG);

  /* Multiplication: zero must be valid regardless of the other operand. */
  EXPECT_STATUS(T_checked_mul_size(0, 0, &out), RNG_OK);
  EXPECT_EQ(out, 0);
  EXPECT_STATUS(T_checked_mul_size(0, SIZE_MAX, &out), RNG_OK);
  EXPECT_EQ(out, 0);
  EXPECT_STATUS(T_checked_mul_size(SIZE_MAX, 0, &out), RNG_OK);
  EXPECT_EQ(out, 0);
  EXPECT_STATUS(T_checked_mul_size(SIZE_MAX, 1, &out), RNG_OK);
  EXPECT_EQ(out, SIZE_MAX);
  EXPECT_STATUS(T_checked_mul_size(1, SIZE_MAX, &out), RNG_OK);
  EXPECT_EQ(out, SIZE_MAX);
  EXPECT_STATUS(T_checked_mul_size((SIZE_MAX / 2), 2, &out), RNG_OK);
  EXPECT_EQ(out, (SIZE_MAX / 2) * 2);
  EXPECT_STATUS(T_checked_mul_size(SIZE_MAX / 3, 3, &out), RNG_OK);
  EXPECT_EQ(out, (SIZE_MAX / 3) * 3);
  EXPECT_STATUS(T_checked_mul_size(root, root, &out), RNG_OK);
  EXPECT_EQ(out, root * root);
  EXPECT_FAILS_UNCHANGED(T_checked_mul_size(SIZE_MAX, 2, &out), RNG_OVERFLOW,
                         out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_checked_mul_size(2, SIZE_MAX, &out), RNG_OVERFLOW,
                         out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_checked_mul_size(SIZE_MAX, SIZE_MAX, &out),
                         RNG_OVERFLOW, out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_checked_mul_size((SIZE_MAX / 2) + 1, 2, &out),
                         RNG_OVERFLOW, out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_checked_mul_size(SIZE_MAX / 3 + 1, 3, &out),
                         RNG_OVERFLOW, out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_checked_mul_size(root + 1, root + 1, &out),
                         RNG_OVERFLOW, out, sentinel);
  EXPECT_STATUS(T_checked_mul_size(1, 2, NULL), RNG_INVALID_ARG);
  EXPECT_STATUS(T_checked_mul_size(SIZE_MAX, SIZE_MAX, NULL), RNG_INVALID_ARG);
}

/*
 * Signed helpers use compiler overflow intrinsics. Test both directions:
 * positive overflow => RNG_OVERFLOW; negative underflow => RNG_UNDERFLOW.
 */
#define TEST_SIGNED_WIDTH(T, suffix, MINV, MAXV)                               \
  do {                                                                         \
    T out = (T)7;                                                              \
    const T sentinel = (T)7;                                                   \
    /* Addition: success cases. */                                             \
    EXPECT_STATUS(T_check_##suffix##_add((T)0, (T)0, &out), RNG_OK);           \
    EXPECT_EQ(out, 0);                                                         \
    EXPECT_STATUS(T_check_##suffix##_add((T)((MAXV) - 1), (T)1, &out),         \
                  RNG_OK);                                                     \
    EXPECT_EQ(out, (MAXV));                                                    \
    EXPECT_STATUS(T_check_##suffix##_add((T)(MINV), (T)0, &out), RNG_OK);      \
    EXPECT_EQ(out, (MINV));                                                    \
    EXPECT_STATUS(T_check_##suffix##_add((T)(MINV), (T)(MAXV), &out), RNG_OK); \
    EXPECT_EQ(out, -1);                                                        \
    EXPECT_STATUS(T_check_##suffix##_add((T)(MAXV), (T)(MINV), &out), RNG_OK); \
    EXPECT_EQ(out, -1);                                                        \
    EXPECT_STATUS(T_check_##suffix##_add((T)(MINV), (T)1, &out), RNG_OK);      \
    EXPECT_EQ(out, (MINV) + 1);                                                \
    /* Addition: overflow / underflow, output untouched. */                    \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_add((T)(MAXV), (T)1, &out),      \
                           RNG_OVERFLOW, out, sentinel);                       \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_add((T)(MAXV), (T)(MAXV), &out), \
                           RNG_OVERFLOW, out, sentinel);                       \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_add((T)(MINV), (T) - 1, &out),   \
                           RNG_UNDERFLOW, out, sentinel);                      \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_add((T)(MINV), (T)(MINV), &out), \
                           RNG_UNDERFLOW, out, sentinel);                      \
    /* Addition: NULL output wins over overflow. */                            \
    EXPECT_STATUS(T_check_##suffix##_add((T)1, (T)2, NULL), RNG_INVALID_ARG);  \
    EXPECT_STATUS(T_check_##suffix##_add((T)(MAXV), (T)1, NULL),               \
                  RNG_INVALID_ARG);                                            \
                                                                               \
    /* Multiplication: success cases. */                                       \
    EXPECT_STATUS(T_check_##suffix##_mul((T)0, (T)MAXV, &out), RNG_OK);        \
    EXPECT_EQ(out, 0);                                                         \
    EXPECT_STATUS(T_check_##suffix##_mul((T)(MINV), (T)0, &out), RNG_OK);      \
    EXPECT_EQ(out, 0);                                                         \
    EXPECT_STATUS(T_check_##suffix##_mul((T)1, (T)MAXV, &out), RNG_OK);        \
    EXPECT_EQ(out, (MAXV));                                                    \
    EXPECT_STATUS(T_check_##suffix##_mul((T)(MINV), (T)1, &out), RNG_OK);      \
    EXPECT_EQ(out, (MINV));                                                    \
    EXPECT_STATUS(T_check_##suffix##_mul((T) - 1, (T)(MAXV), &out), RNG_OK);   \
    EXPECT_EQ(out, -(MAXV));                                                   \
    EXPECT_STATUS(T_check_##suffix##_mul((T)(MAXV), (T) - 1, &out), RNG_OK);   \
    EXPECT_EQ(out, -(MAXV));                                                   \
    /* Multiplication: overflow / underflow, output untouched. */              \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_mul((T)(MAXV), (T)2, &out),      \
                           RNG_OVERFLOW, out, sentinel);                       \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_mul((T)(MINV), (T)2, &out),      \
                           RNG_UNDERFLOW, out, sentinel);                      \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_mul((T)(MAXV), (T)(MINV), &out), \
                           RNG_UNDERFLOW, out, sentinel);                      \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_mul((T)(MINV), (T) - 1, &out),   \
                           RNG_OVERFLOW, out, sentinel);                       \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_mul((T)(MINV), (T)(MINV), &out), \
                           RNG_OVERFLOW, out, sentinel);                       \
    /* Multiplication: NULL output wins over overflow. */                      \
    EXPECT_STATUS(T_check_##suffix##_mul((T)1, (T)2, NULL), RNG_INVALID_ARG);  \
    EXPECT_STATUS(T_check_##suffix##_mul((T)(MAXV), (T)2, NULL),               \
                  RNG_INVALID_ARG);                                            \
  } while (0)

static void test_signed_integer_arithmetic(void) {
  TEST_SIGNED_WIDTH(i8, i8, INT8_MIN, INT8_MAX);
  TEST_SIGNED_WIDTH(i16, i16, INT16_MIN, INT16_MAX);
  TEST_SIGNED_WIDTH(i32, i32, INT32_MIN, INT32_MAX);
  TEST_SIGNED_WIDTH(i64, i64, INT64_MIN, INT64_MAX);
}

/* Unsigned addition can overflow; unsigned subtraction can underflow. */
#define TEST_UNSIGNED_WIDTH(T, suffix, MAXV)                                   \
  do {                                                                         \
    T out = (T)7;                                                              \
    const T sentinel = (T)7;                                                   \
    /* Addition. */                                                            \
    EXPECT_STATUS(T_check_##suffix##_add((T)0, (T)0, &out), RNG_OK);           \
    EXPECT_EQ(out, 0);                                                         \
    EXPECT_STATUS(T_check_##suffix##_add((T)(MAXV), (T)0, &out), RNG_OK);      \
    EXPECT_EQ(out, (MAXV));                                                    \
    EXPECT_STATUS(T_check_##suffix##_add((T)((MAXV) - 1), (T)1, &out),         \
                  RNG_OK);                                                     \
    EXPECT_EQ(out, (MAXV));                                                    \
    EXPECT_STATUS(                                                             \
        T_check_##suffix##_add((T)((MAXV) / 2), (T)((MAXV) / 2 + 1), &out),    \
        RNG_OK);                                                               \
    EXPECT_EQ(out, (MAXV));                                                    \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_add((T)(MAXV), (T)1, &out),      \
                           RNG_OVERFLOW, out, sentinel);                       \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_add((T)(MAXV), (T)(MAXV), &out), \
                           RNG_OVERFLOW, out, sentinel);                       \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_add((T)((MAXV) / 2 + 1),         \
                                                  (T)((MAXV) / 2 + 1), &out),  \
                           RNG_OVERFLOW, out, sentinel);                       \
    EXPECT_STATUS(T_check_##suffix##_add((T)1, (T)2, NULL), RNG_INVALID_ARG);  \
    EXPECT_STATUS(T_check_##suffix##_add((T)(MAXV), (T)1, NULL),               \
                  RNG_INVALID_ARG);                                            \
                                                                               \
    /* Subtraction. */                                                         \
    EXPECT_STATUS(T_check_##suffix##_sub((T)0, (T)0, &out), RNG_OK);           \
    EXPECT_EQ(out, 0);                                                         \
    EXPECT_STATUS(T_check_##suffix##_sub((T)(MAXV), (T)0, &out), RNG_OK);      \
    EXPECT_EQ(out, (MAXV));                                                    \
    EXPECT_STATUS(T_check_##suffix##_sub((T)(MAXV), (T)1, &out), RNG_OK);      \
    EXPECT_EQ(out, (MAXV) - 1);                                                \
    EXPECT_STATUS(T_check_##suffix##_sub((T)(MAXV), (T)(MAXV), &out), RNG_OK); \
    EXPECT_EQ(out, 0);                                                         \
    EXPECT_STATUS(T_check_##suffix##_sub((T)1, (T)1, &out), RNG_OK);           \
    EXPECT_EQ(out, 0);                                                         \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_sub((T)0, (T)1, &out),           \
                           RNG_UNDERFLOW, out, sentinel);                      \
    EXPECT_FAILS_UNCHANGED(T_check_##suffix##_sub((T)0, (T)(MAXV), &out),      \
                           RNG_UNDERFLOW, out, sentinel);                      \
    EXPECT_FAILS_UNCHANGED(                                                    \
        T_check_##suffix##_sub((T)((MAXV) - 1), (T)(MAXV), &out),              \
        RNG_UNDERFLOW, out, sentinel);                                         \
    EXPECT_STATUS(T_check_##suffix##_sub((T)1, (T)2, NULL), RNG_INVALID_ARG);  \
    EXPECT_STATUS(T_check_##suffix##_sub((T)0, (T)1, NULL), RNG_INVALID_ARG);  \
  } while (0)

static void test_unsigned_integer_arithmetic(void) {
  TEST_UNSIGNED_WIDTH(u8, u8, UINT8_MAX);
  TEST_UNSIGNED_WIDTH(u16, u16, UINT16_MAX);
  TEST_UNSIGNED_WIDTH(u32, u32, UINT32_MAX);
  TEST_UNSIGNED_WIDTH(u64, u64, UINT64_MAX);
}

static void test_f32_add(void) {
  f32 out = 123.0f;
  const f32 sentinel = 123.0f;

  EXPECT_STATUS(T_check_f32_add(0.0f, 0.0f, &out), RNG_OK);
  EXPECT_EQ(out, 0.0f);
  EXPECT_STATUS(T_check_f32_add(1.25f, 2.5f, &out), RNG_OK);
  EXPECT_EQ(out, 3.75f);
  EXPECT_STATUS(T_check_f32_add(FLT_MAX, 0.0f, &out), RNG_OK);
  EXPECT_EQ(out, FLT_MAX);
  EXPECT_STATUS(T_check_f32_add(-FLT_MAX, 0.0f, &out), RNG_OK);
  EXPECT_EQ(out, -FLT_MAX);
  EXPECT_STATUS(T_check_f32_add(FLT_MAX, -FLT_MAX, &out), RNG_OK);
  EXPECT_EQ(out, 0.0f);
  EXPECT_STATUS(T_check_f32_add(0.0f, -0.0f, &out), RNG_OK);
  EXPECT_EQ(out, 0.0f);

  /* Subnormal sums are exact; no underflow status is produced. */
  EXPECT_STATUS(T_check_f32_add(FLT_TRUE_MIN, FLT_TRUE_MIN, &out), RNG_OK);
  EXPECT_EQ(out, 2.0f * FLT_TRUE_MIN);
  EXPECT_STATUS(T_check_f32_add(FLT_MIN, -FLT_MIN, &out), RNG_OK);
  EXPECT_EQ(out, 0.0f);

  /* Overflow in both magnitude directions. */
  EXPECT_FAILS_UNCHANGED(T_check_f32_add(FLT_MAX, FLT_MAX, &out), RNG_OVERFLOW,
                         out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f32_add(-FLT_MAX, -FLT_MAX, &out),
                         RNG_OVERFLOW, out, sentinel);

  /* Non-finite inputs. */
  EXPECT_FAILS_UNCHANGED(T_check_f32_add(INFINITY, 1.0f, &out), RNG_INVALID_ARG,
                         out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f32_add(1.0f, -INFINITY, &out),
                         RNG_INVALID_ARG, out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f32_add(INFINITY, -INFINITY, &out),
                         RNG_INVALID_ARG, out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f32_add(NAN, 1.0f, &out), RNG_INVALID_ARG, out,
                         sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f32_add(1.0f, NAN, &out), RNG_INVALID_ARG, out,
                         sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f32_add(NAN, NAN, &out), RNG_INVALID_ARG, out,
                         sentinel);

  /* NULL output wins over every other condition. */
  EXPECT_STATUS(T_check_f32_add(1.0f, 2.0f, NULL), RNG_INVALID_ARG);
  EXPECT_STATUS(T_check_f32_add(FLT_MAX, FLT_MAX, NULL), RNG_INVALID_ARG);
  EXPECT_STATUS(T_check_f32_add(NAN, 1.0f, NULL), RNG_INVALID_ARG);
}

static void test_f64_add(void) {
  f64 out = 123.0;
  const f64 sentinel = 123.0;

  EXPECT_STATUS(T_check_f64_add(0.0, 0.0, &out), RNG_OK);
  EXPECT_EQ(out, 0.0);
  EXPECT_STATUS(T_check_f64_add(1.25, 2.5, &out), RNG_OK);
  EXPECT_EQ(out, 3.75);
  EXPECT_STATUS(T_check_f64_add(DBL_MAX, 0.0, &out), RNG_OK);
  EXPECT_EQ(out, DBL_MAX);
  EXPECT_STATUS(T_check_f64_add(-DBL_MAX, 0.0, &out), RNG_OK);
  EXPECT_EQ(out, -DBL_MAX);
  EXPECT_STATUS(T_check_f64_add(DBL_MAX, -DBL_MAX, &out), RNG_OK);
  EXPECT_EQ(out, 0.0);
  EXPECT_STATUS(T_check_f64_add(0.0, -0.0, &out), RNG_OK);
  EXPECT_EQ(out, 0.0);

  /* Subnormal sums are exact; no underflow status is produced. */
  EXPECT_STATUS(T_check_f64_add(DBL_TRUE_MIN, DBL_TRUE_MIN, &out), RNG_OK);
  EXPECT_EQ(out, 2.0 * DBL_TRUE_MIN);
  EXPECT_STATUS(T_check_f64_add(DBL_MIN, -DBL_MIN, &out), RNG_OK);
  EXPECT_EQ(out, 0.0);

  /* Overflow in both magnitude directions. */
  EXPECT_FAILS_UNCHANGED(T_check_f64_add(DBL_MAX, DBL_MAX, &out), RNG_OVERFLOW,
                         out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f64_add(-DBL_MAX, -DBL_MAX, &out),
                         RNG_OVERFLOW, out, sentinel);

  /* Non-finite inputs. */
  EXPECT_FAILS_UNCHANGED(T_check_f64_add(INFINITY, 1.0, &out), RNG_INVALID_ARG,
                         out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f64_add(1.0, -INFINITY, &out), RNG_INVALID_ARG,
                         out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f64_add(INFINITY, -INFINITY, &out),
                         RNG_INVALID_ARG, out, sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f64_add(NAN, 1.0, &out), RNG_INVALID_ARG, out,
                         sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f64_add(1.0, NAN, &out), RNG_INVALID_ARG, out,
                         sentinel);
  EXPECT_FAILS_UNCHANGED(T_check_f64_add(NAN, NAN, &out), RNG_INVALID_ARG, out,
                         sentinel);

  /* NULL output wins over every other condition. */
  EXPECT_STATUS(T_check_f64_add(1.0, 2.0, NULL), RNG_INVALID_ARG);
  EXPECT_STATUS(T_check_f64_add(DBL_MAX, DBL_MAX, NULL), RNG_INVALID_ARG);
  EXPECT_STATUS(T_check_f64_add(NAN, 1.0, NULL), RNG_INVALID_ARG);
}

int main(void) {
  test_size_arithmetic();
  test_signed_integer_arithmetic();
  test_unsigned_integer_arithmetic();
  test_f32_add();
  test_f64_add();

  if (tests_failed != 0) {
    fprintf(stderr, "\n%u/%u checks failed\n", tests_failed, tests_run);
    return EXIT_FAILURE;
  }

  printf("All %u arithmetic boundary checks passed\n", tests_run);
  return EXIT_SUCCESS;
}
