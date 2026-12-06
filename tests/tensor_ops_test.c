/*
 * Tests for cpu_binary / cpu_convert: full dtype-pair sweep, chunk-boundary
 * overflow preflight, division policy, and complex arithmetic.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "./tensor_checker.h"
#include "backend/cpu/math/cpu_binary.h"
#include "backend/cpu/math/cpu_convert.h"
// #include "core/ten_dtype.c"

#define N 1030 /* crosses two 512-element chunk boundaries */

static _Alignas(16) unsigned char buf_a[N * 16];
static _Alignas(16) unsigned char buf_b[N * 16];
static _Alignas(16) unsigned char buf_o[N * 16];
static double fill_d[N];
static double read_d[N];
static c128 read_c[N];

static Ten_Status fill_const(void *buf, DataType dt, double v) {
  for (size_t i = 0; i < N; ++i)
    fill_d[i] = v;

  return cpu_convert(buf, dt, fill_d, F64, N);
}

static Ten_Status read_all(const void *buf, DataType dt, double *out) {
  if (T_is_dtype_complex(dt)) {
    Ten_Status status = cpu_convert(read_c, C128, buf, dt, N);

    if (status.stype != TT_OK)
      return status;

    for (size_t i = 0; i < N; ++i)
      out[i] = read_c[i].real;

    return status_ok();
  }

  return cpu_convert(out, F64, buf, dt, N);
}

static int test_sweep(TenMathOps op, double av, double bv, double expected) {
  for (int ai = 0; ai < DTYPE_COUNT; ++ai) {
    for (int bj = 0; bj < DTYPE_COUNT; ++bj) {
      const DataType adt = (DataType)ai;
      const DataType bdt = (DataType)bj;
      const DataType odt = promotion_table[ai][bj];

      CHECK_STATUS(fill_const(buf_a, adt, av), TT_OK);
      CHECK_STATUS(fill_const(buf_b, bdt, bv), TT_OK);
      CHECK_STATUS(cpu_binary(op, buf_o, odt, buf_a, adt, buf_b, bdt, N),
                   TT_OK);
      CHECK_STATUS(read_all(buf_o, odt, read_d), TT_OK);

      int all_equal = 1;
      for (size_t i = 0; i < N; ++i)
        if (read_d[i] != expected)
          all_equal = 0;

      CHECK(all_equal);
    }
  }

  return 0;
}

static int test_all_pairs_all_ops(void) {
  if (test_sweep(TEN_CPU_ADD, 1.0, 2.0, 3.0) ||
      test_sweep(TEN_CPU_SUB, 5.0, 2.0, 3.0) ||
      test_sweep(TEN_CPU_MUL, 3.0, 2.0, 6.0) ||
      test_sweep(TEN_CPU_DIV, 6.0, 2.0, 3.0))
    return 1;

  return 0;
}

static int test_overflow_leaves_output_unchanged(void) {
  u8 *a = (u8 *)buf_a;
  u8 *b = (u8 *)buf_b;
  u8 *o = (u8 *)buf_o;

  for (size_t i = 0; i < N; ++i) {
    a[i] = 1;
    b[i] = 1;
    o[i] = 7;
  }

  /* Overflow in the third chunk; earlier chunks must not be written. */
  a[1000] = 200;
  b[1000] = 100;

  CHECK_STATUS(cpu_binary(TEN_CPU_ADD, o, U8, a, U8, b, U8, N),
               TT_ERR_OVERFLOW);

  int unchanged = 1;
  for (size_t i = 0; i < N; ++i)
    if (o[i] != 7)
      unchanged = 0;

  CHECK(unchanged);

  /* Unsigned underflow. */
  a[0] = 0;
  b[0] = 1;
  CHECK_STATUS(cpu_binary(TEN_CPU_SUB, o, U8, a, U8, b, U8, 1),
               TT_ERR_OVERFLOW);
  CHECK(o[0] == 7);

  return 0;
}

static int test_integer_division_policy(void) {
  i32 a[2] = {4, INT32_MIN};
  i32 b[2] = {0, -1};
  i32 o[2] = {7, 7};

  CHECK_STATUS(cpu_binary(TEN_CPU_DIV, o, I32, a, I32, b, I32, 1),
               TT_ERR_OUT_OF_RANGE);
  CHECK(o[0] == 7);

  CHECK_STATUS(cpu_binary(TEN_CPU_DIV, o, I32, a + 1, I32, b + 1, I32, 1),
               TT_ERR_OVERFLOW);
  CHECK(o[0] == 7);

  /* Truncation toward zero. */
  a[0] = -7;
  b[0] = 2;
  CHECK_STATUS(cpu_binary(TEN_CPU_DIV, o, I32, a, I32, b, I32, 1), TT_OK);
  CHECK(o[0] == -3);

  /* Unsigned MIN/-1 analogue must not be flagged. */
  u8 ua = 0, ub = 255, uo = 9;
  CHECK_STATUS(cpu_binary(TEN_CPU_DIV, &uo, U8, &ua, U8, &ub, U8, 1), TT_OK);
  CHECK(uo == 0);

  return 0;
}

static int test_float_div_by_zero_is_ieee(void) {
  float a = 1.0f, b = 0.0f, o = 0.0f;

  CHECK_STATUS(cpu_binary(TEN_CPU_DIV, &o, F32, &a, F32, &b, F32, 1), TT_OK);
  CHECK(isinf(o));

  return 0;
}

static int test_complex(void) {
  c64 a = {1.0f, 2.0f};
  c64 b = {3.0f, 4.0f};
  c64 p = {0.0f, 0.0f};
  c64 q = {0.0f, 0.0f};

  CHECK_STATUS(cpu_binary(TEN_CPU_MUL, &p, C64, &a, C64, &b, C64, 1), TT_OK);
  CHECK(p.real == -5.0f && p.imaginary == 10.0f);

  CHECK_STATUS(cpu_binary(TEN_CPU_DIV, &q, C64, &p, C64, &b, C64, 1), TT_OK);
  CHECK(fabsf(q.real - 1.0f) < 1e-6f && fabsf(q.imaginary - 2.0f) < 1e-6f);

  /* Real operand promoted into complex. */
  float r = 2.0f;
  CHECK_STATUS(cpu_binary(TEN_CPU_MUL, &q, C64, &r, F32, &a, C64, 1), TT_OK);
  CHECK(q.real == 2.0f && q.imaginary == 4.0f);

  return 0;
}

static int test_in_place_and_argument_errors(void) {
  float a[3] = {1, 2, 3};
  float b[3] = {10, 20, 30};

  CHECK_STATUS(cpu_binary(TEN_CPU_ADD, a, F32, a, F32, b, F32, 3), TT_OK);
  CHECK(a[0] == 11.0f && a[1] == 22.0f && a[2] == 33.0f);

  CHECK_STATUS(cpu_binary(TEN_CPU_ADD, b, F64, a, F32, b, F32, 3),
               TT_ERR_DTYPE_MISMATCH);
  CHECK_STATUS(cpu_binary(TEN_CPU_ADD, NULL, F32, a, F32, b, F32, 3),
               TT_ERR_INVALID_ARG);
  CHECK_STATUS(cpu_binary(TEN_CPU_ADD, NULL, F32, NULL, F32, NULL, F32, 0),
               TT_OK);
  CHECK_STATUS(cpu_binary(TEN_CPU_BINARY_OP_COUNT, b, F32, a, F32, b, F32, 3),
               TT_ERR_INVALID_ARG);

  return 0;
}

int main(void) {
  if (test_all_pairs_all_ops() || test_overflow_leaves_output_unchanged() ||
      test_integer_division_policy() || test_float_div_by_zero_is_ieee() ||
      test_complex() || test_in_place_and_argument_errors())
    return EXIT_FAILURE;

  printf("PASS: %d checks\n", tests_run);
  return EXIT_SUCCESS;
}
