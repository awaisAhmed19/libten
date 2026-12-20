
/*
 * CPU element-wise arithmetic tests.
 *
 * Covers:
 *   - add
 *   - subtract
 *   - multiply
 *   - divide
 *   - floating-point result correctness
 *   - different operands
 *   - zero and negative values
 */

#include "./tensor_checker.h"

#include "backend/cpu/ten_ops.h"
#include "internal/ten_backend.h"
#include "internal/ten_tensor.h"
#include "ten/ten_tensor.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ELEMENTS 8
#define FLOAT_TOLERANCE 1e-6

typedef Ten_Status (*BinaryOp)(TensorStorage *dst, const TensorStorage *a,
                               const TensorStorage *b, size_t numel);

/* -------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* -------------------------------------------------------------------------- */

static int check_float_array(const float *actual, const float *expected,
                             size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (fabsf(actual[i] - expected[i]) > FLOAT_TOLERANCE) {
      fprintf(stderr, "FAIL: element %zu: expected %.8f, got %.8f\n", i,
              expected[i], actual[i]);
      return 1;
    }
    ++tests_run;
  }

  return 0;
}

static int run_binary_test(const char *name, BinaryOp op, const float *a_data,
                           const float *b_data, const float *expected) {
  const i64 shape[] = {ELEMENTS};

  Tensor a = {0};
  Tensor b = {0};
  Tensor dst = {0};

  int failed = 0;

  if (T_create_tensor(&a, a_data, F32, shape, 1, cpu_device()).stype != TT_OK) {
    fprintf(stderr, "FAIL: %s: could not create tensor a\n", name);
    failed = 1;
    goto cleanup;
  }

  if (T_create_tensor(&b, b_data, F32, shape, 1, cpu_device()).stype != TT_OK) {
    fprintf(stderr, "FAIL: %s: could not create tensor b\n", name);
    failed = 1;
    goto cleanup;
  }

  if (T_tensor_empty(&dst, F32, shape, 1, cpu_device()).stype != TT_OK) {
    fprintf(stderr, "FAIL: %s: could not create destination tensor\n", name);
    failed = 1;
    goto cleanup;
  }

  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);

  if (backend == NULL || op == NULL) {
    fprintf(stderr, "FAIL: %s: invalid backend or operation\n", name);
    failed = 1;
    goto cleanup;
  }

  Ten_Status status = op(dst.storage, a.storage, b.storage, a.num_el);

  ++tests_run;

  if (status.stype != TT_OK) {
    fprintf(stderr, "FAIL: %s: operation returned status %d (%s)\n", name,
            status.stype, status.msg ? status.msg : "no message");
    failed = 1;
    goto cleanup;
  }

  const float *actual = (const float *)dst.storage->data;

  if (check_float_array(actual, expected, ELEMENTS)) {
    fprintf(stderr, "FAIL: %s: incorrect result\n", name);
    failed = 1;
    goto cleanup;
  }

  printf("PASS: %s\n", name);

cleanup:
  T_destroy_tensor(&dst);
  T_destroy_tensor(&a);
  T_destroy_tensor(&b);

  return failed;
}

/* -------------------------------------------------------------------------- */
/* Addition                                                                   */
/* -------------------------------------------------------------------------- */

static int test_add(void) {
  const float a[] = {1.0f, 2.0f, 3.0f, 4.0f, -1.0f, -2.0f, 0.0f, 10.0f};
  const float b[] = {5.0f, 4.0f, 3.0f, 2.0f, 1.0f, 2.0f, 0.0f, -10.0f};
  const float expected[] = {6.0f, 6.0f, 6.0f, 6.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);
  return run_binary_test("add", backend->ops.add, a, b, expected);
}

/* -------------------------------------------------------------------------- */
/* Subtraction                                                                */
/* -------------------------------------------------------------------------- */

static int test_subtract(void) {
  const float a[] = {10.0f, 8.0f, 6.0f, 4.0f, 2.0f, 0.0f, -2.0f, -4.0f};
  const float b[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  const float expected[] = {9.0f,  6.0f,  3.0f,  0.0f,
                            -3.0f, -6.0f, -9.0f, -12.0f};

  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);

  return run_binary_test("subtract", backend->ops.sub, a, b, expected);
}

/* -------------------------------------------------------------------------- */
/* Multiplication                                                             */
/* -------------------------------------------------------------------------- */

static int test_multiply(void) {
  const float a[] = {1.0f, 2.0f, 3.0f, 4.0f, -1.0f, -2.0f, 0.0f, 10.0f};
  const float b[] = {5.0f, 4.0f, 3.0f, 2.0f, 1.0f, 2.0f, 100.0f, -10.0f};
  const float expected[] = {5.0f,  8.0f,  9.0f, 8.0f,
                            -1.0f, -4.0f, 0.0f, -100.0f};

  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);

  return run_binary_test("multiply", backend->ops.mul, a, b, expected);
}

/* -------------------------------------------------------------------------- */
/* Division                                                                   */
/* -------------------------------------------------------------------------- */

static int test_divide(void) {
  const float a[] = {10.0f, 20.0f, 30.0f, 40.0f, -10.0f, -20.0f, 0.0f, 7.5f};
  const float b[] = {2.0f, 4.0f, 5.0f, 8.0f, 2.0f, 4.0f, 3.0f, 2.5f};
  const float expected[] = {5.0f, 5.0f, 6.0f, 5.0f, -5.0f, -5.0f, 0.0f, 3.0f};

  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);

  return run_binary_test("divide", backend->ops.div, a, b, expected);
}
/* -------------------------------------------------------------------------- */
/* Large-buffer / chunk-boundary tests                                        */
/* -------------------------------------------------------------------------- */

#define LARGE_ELEMENTS ((size_t)(512 * 2048 + 37))

typedef enum { TEST_ADD, TEST_SUB, TEST_MUL, TEST_DIV } TestBinaryKind;

static float reference_binary(TestBinaryKind kind, float a, float b) {
  switch (kind) {
  case TEST_ADD:
    return a + b;
  case TEST_SUB:
    return a - b;
  case TEST_MUL:
    return a * b;
  case TEST_DIV:
    return a / b;
  }

  return NAN;
}

static int test_large_binary(const char *name, BinaryOp op,
                             TestBinaryKind kind) {
  const i64 shape[] = {(i64)LARGE_ELEMENTS};

  float *a_data = malloc(LARGE_ELEMENTS * sizeof(float));
  float *b_data = malloc(LARGE_ELEMENTS * sizeof(float));

  if (a_data == NULL || b_data == NULL) {
    fprintf(stderr, "FAIL: %s: host allocation failed\n", name);
    free(a_data);
    free(b_data);
    return 1;
  }

  /*
   * Generate deterministic data.
   *
   * A includes negative, zero and positive values.
   * B is always nonzero, making division safe.
   */
  for (size_t i = 0; i < LARGE_ELEMENTS; ++i) {
    a_data[i] = ((float)(i % 101) - 50.0f) * 0.25f;
    b_data[i] = ((float)(i % 37) + 1.0f) * 0.5f;
  }

  Tensor a = {0};
  Tensor b = {0};
  Tensor dst = {0};

  int failed = 0;

  Ten_Status status = T_create_tensor(&a, a_data, F32, shape, 1, cpu_device());

  if (status.stype != TT_OK) {
    fprintf(stderr, "FAIL: %s: could not create input a\n", name);
    failed = 1;
    goto cleanup;
  }

  status = T_create_tensor(&b, b_data, F32, shape, 1, cpu_device());

  if (status.stype != TT_OK) {
    fprintf(stderr, "FAIL: %s: could not create input b\n", name);
    failed = 1;
    goto cleanup;
  }

  status = T_tensor_empty(&dst, F32, shape, 1, cpu_device());

  if (status.stype != TT_OK) {
    fprintf(stderr, "FAIL: %s: could not create output\n", name);
    failed = 1;
    goto cleanup;
  }

  if (op == NULL) {
    fprintf(stderr, "FAIL: %s: operation is NULL\n", name);
    failed = 1;
    goto cleanup;
  }

  status = op(dst.storage, a.storage, b.storage, LARGE_ELEMENTS);

  ++tests_run;

  if (status.stype != TT_OK) {
    fprintf(stderr, "FAIL: %s: operation returned status %d (%s)\n", name,
            status.stype, status.msg ? status.msg : "no message");
    failed = 1;
    goto cleanup;
  }

  const float *actual = (const float *)dst.storage->data;

  /*
   * Validate every element against an independently calculated result.
   */
  for (size_t i = 0; i < LARGE_ELEMENTS; ++i) {
    const float expected = reference_binary(kind, a_data[i], b_data[i]);

    const float difference = fabsf(actual[i] - expected);

    /*
     * Relative + absolute tolerance.
     * This is more robust than a fixed absolute tolerance for
     * values with different magnitudes.
     */
    const float tolerance = FLOAT_TOLERANCE * fmaxf(1.0f, fabsf(expected));

    if (!isfinite(actual[i]) || difference > tolerance) {
      fprintf(stderr,
              "FAIL: %s at index %zu\n"
              "  a        = %.8f\n"
              "  b        = %.8f\n"
              "  expected = %.8f\n"
              "  actual   = %.8f\n",
              name, i, a_data[i], b_data[i], expected, actual[i]);

      failed = 1;
      goto cleanup;
    }

    ++tests_run;
  }

  printf("PASS: %s (%zu elements)\n", name, LARGE_ELEMENTS);

cleanup:
  T_destroy_tensor(&dst);
  T_destroy_tensor(&a);
  T_destroy_tensor(&b);

  free(a_data);
  free(b_data);

  return failed;
}

/* -------------------------------------------------------------------------- */
/* Matrix multiplication: C[M,N] = A[M,K] * B[K,N]                            */
/* -------------------------------------------------------------------------- */

typedef Ten_Status (*MatmulOp)(TensorStorage *dst, const TensorStorage *a,
                               const TensorStorage *b, size_t M, size_t K,
                               size_t N);

static int test_matmul_f32_known_values(void) {
  const i64 sa[] = {2, 2};
  const float a_data[] = {1, 2, 3, 4};
  const float b_data[] = {5, 6, 7, 8};
  const float expected[] = {19, 22, 43, 50};
  Tensor a = {0}, b = {0}, c = {0};
  int result = 0;

  const MatmulOp matmul = T_get_backend(CPU_DEVICE)->ops.matmul;
  CHECK_CLEANUP(matmul != NULL);

  CHECK_STATUS_CLEANUP(T_create_tensor(&a, a_data, F32, sa, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_create_tensor(&b, b_data, F32, sa, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&c, F32, sa, 2, cpu_device()), TT_OK);

  CHECK_STATUS_CLEANUP(matmul(c.storage, a.storage, b.storage, 2, 2, 2), TT_OK);
  CHECK_CLEANUP(
      check_float_array((const float *)c.storage->data, expected, 4) == 0);
  printf("PASS: matmul f32 known values\n");

cleanup:
  T_destroy_tensor(&c);
  T_destroy_tensor(&b);
  T_destroy_tensor(&a);
  return result;
}

/* Non-square (3x5 * 5x4) compared with an independent triple loop. */
static int test_matmul_f32_non_square_reference(void) {
  enum { M = 3, K = 5, N = 4 };
  const i64 sa[] = {M, K}, sb[] = {K, N}, sc[] = {M, N};
  float a_data[M * K], b_data[K * N], expected[M * N];
  Tensor a = {0}, b = {0}, c = {0};
  int result = 0;

  for (int i = 0; i < M * K; ++i)
    a_data[i] = (float)((i % 7) - 3) * 0.5f;
  for (int i = 0; i < K * N; ++i)
    b_data[i] = (float)((i % 5) - 2) * 0.25f;

  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k)
        acc += a_data[i * K + k] * b_data[k * N + j];
      expected[i * N + j] = acc;
    }

  const MatmulOp matmul = T_get_backend(CPU_DEVICE)->ops.matmul;
  CHECK_CLEANUP(matmul != NULL);

  CHECK_STATUS_CLEANUP(T_create_tensor(&a, a_data, F32, sa, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_create_tensor(&b, b_data, F32, sb, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&c, F32, sc, 2, cpu_device()), TT_OK);

  CHECK_STATUS_CLEANUP(matmul(c.storage, a.storage, b.storage, M, K, N), TT_OK);
  CHECK_CLEANUP(
      check_float_array((const float *)c.storage->data, expected, M * N) == 0);
  printf("PASS: matmul f32 non-square vs reference\n");

cleanup:
  T_destroy_tensor(&c);
  T_destroy_tensor(&b);
  T_destroy_tensor(&a);
  return result;
}

/* K == 0 is an empty sum: the result is all zeros, even if dst held garbage. */
static int test_matmul_empty_inner_dimension_gives_zeros(void) {
  const i64 sa[] = {2, 0}, sb[] = {0, 3}, sc[] = {2, 3};
  const float zeros[6] = {0};
  Tensor a = {0}, b = {0}, c = {0};
  int result = 0;

  const MatmulOp matmul = T_get_backend(CPU_DEVICE)->ops.matmul;
  CHECK_CLEANUP(matmul != NULL);

  CHECK_STATUS_CLEANUP(T_tensor_empty(&a, F32, sa, 2, cpu_device()), TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&b, F32, sb, 2, cpu_device()), TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_ones(&c, F32, sc, 2, cpu_device()), TT_OK);

  CHECK_STATUS_CLEANUP(matmul(c.storage, a.storage, b.storage, 2, 0, 3), TT_OK);
  CHECK_CLEANUP(check_float_array((const float *)c.storage->data, zeros, 6) ==
                0);
  printf("PASS: matmul K == 0 gives zeros\n");

cleanup:
  T_destroy_tensor(&c);
  T_destroy_tensor(&b);
  T_destroy_tensor(&a);
  return result;
}

/* M == 0 (or N == 0) produces an empty result and must succeed. */
static int test_matmul_empty_output_is_ok(void) {
  const i64 sa[] = {0, 2}, sb[] = {2, 3}, sc[] = {0, 3};
  const float b_data[] = {1, 2, 3, 4, 5, 6};
  Tensor a = {0}, b = {0}, c = {0};
  int result = 0;

  const MatmulOp matmul = T_get_backend(CPU_DEVICE)->ops.matmul;
  CHECK_CLEANUP(matmul != NULL);

  CHECK_STATUS_CLEANUP(T_tensor_empty(&a, F32, sa, 2, cpu_device()), TT_OK);
  CHECK_STATUS_CLEANUP(T_create_tensor(&b, b_data, F32, sb, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&c, F32, sc, 2, cpu_device()), TT_OK);

  CHECK_STATUS_CLEANUP(matmul(c.storage, a.storage, b.storage, 0, 2, 3), TT_OK);
  printf("PASS: matmul empty output\n");

cleanup:
  T_destroy_tensor(&c);
  T_destroy_tensor(&b);
  T_destroy_tensor(&a);
  return result;
}

static int test_matmul_rejects_invalid_requests(void) {
  const i64 s22[] = {2, 2};
  const float f_data[] = {1, 2, 3, 4};
  const double d_data[] = {1, 2, 3, 4};
  Tensor a = {0}, b = {0}, c = {0}, bd = {0};
  int result = 0;

  const MatmulOp matmul = T_get_backend(CPU_DEVICE)->ops.matmul;
  CHECK_CLEANUP(matmul != NULL);

  CHECK_STATUS_CLEANUP(T_create_tensor(&a, f_data, F32, s22, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_create_tensor(&b, f_data, F32, s22, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&c, F32, s22, 2, cpu_device()), TT_OK);
  CHECK_STATUS_CLEANUP(T_create_tensor(&bd, d_data, F64, s22, 2, cpu_device()),
                       TT_OK);

  /* NULL storage. */
  CHECK_STATUS_CLEANUP(matmul(NULL, a.storage, b.storage, 2, 2, 2),
                       TT_ERR_INVALID_ARG);
  CHECK_STATUS_CLEANUP(matmul(c.storage, NULL, b.storage, 2, 2, 2),
                       TT_ERR_INVALID_ARG);
  CHECK_STATUS_CLEANUP(matmul(c.storage, a.storage, NULL, 2, 2, 2),
                       TT_ERR_INVALID_ARG);

  /* No implicit promotion (D015): mixed dtypes are rejected. */
  CHECK_STATUS_CLEANUP(matmul(c.storage, a.storage, bd.storage, 2, 2, 2),
                       TT_ERR_DTYPE_MISMATCH);

  /* Dimensions larger than the supplied storage. */
  CHECK_STATUS_CLEANUP(matmul(c.storage, a.storage, b.storage, 4, 4, 2),
                       TT_ERR_OUT_OF_RANGE);

  /* Size arithmetic overflow must not wrap. */
  CHECK_STATUS_CLEANUP(matmul(c.storage, a.storage, b.storage, SIZE_MAX, 2, 2),
                       TT_ERR_OVERFLOW);

  /* dst aliasing an input is rejected. */
  CHECK_STATUS_CLEANUP(matmul(a.storage, a.storage, b.storage, 2, 2, 2),
                       TT_ERR_ALIASING);
  CHECK_STATUS_CLEANUP(matmul(b.storage, a.storage, b.storage, 2, 2, 2),
                       TT_ERR_ALIASING);

  printf("PASS: matmul rejects invalid requests\n");

cleanup:
  T_destroy_tensor(&bd);
  T_destroy_tensor(&c);
  T_destroy_tensor(&b);
  T_destroy_tensor(&a);
  return result;
}

static int test_matmul_i32_values_and_overflow(void) {
  const i64 s22[] = {2, 2}, s11[] = {1, 1};
  const int32_t a_data[] = {1, 2, 3, 4};
  const int32_t b_data[] = {5, 6, 7, 8};
  const int32_t expected[] = {19, 22, 43, 50};
  const int32_t big[] = {INT32_MAX};
  const int32_t two[] = {2};
  Tensor a = {0}, b = {0}, c = {0};
  Tensor oa = {0}, ob = {0}, oc = {0};
  int result = 0;

  const MatmulOp matmul = T_get_backend(CPU_DEVICE)->ops.matmul;
  CHECK_CLEANUP(matmul != NULL);

  CHECK_STATUS_CLEANUP(T_create_tensor(&a, a_data, I32, s22, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_create_tensor(&b, b_data, I32, s22, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&c, I32, s22, 2, cpu_device()), TT_OK);

  CHECK_STATUS_CLEANUP(matmul(c.storage, a.storage, b.storage, 2, 2, 2), TT_OK);
  CHECK_CLEANUP(memcmp(c.storage->data, expected, sizeof(expected)) == 0);

  /* INT32_MAX * 2 overflows in the multiply. */
  CHECK_STATUS_CLEANUP(T_create_tensor(&oa, big, I32, s11, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_create_tensor(&ob, two, I32, s11, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&oc, I32, s11, 2, cpu_device()), TT_OK);
  CHECK_STATUS_CLEANUP(matmul(oc.storage, oa.storage, ob.storage, 1, 1, 1),
                       TT_ERR_OVERFLOW);
  printf("PASS: matmul i32 values and overflow\n");

cleanup:
  T_destroy_tensor(&oc);
  T_destroy_tensor(&ob);
  T_destroy_tensor(&oa);
  T_destroy_tensor(&c);
  T_destroy_tensor(&b);
  T_destroy_tensor(&a);
  return result;
}

/* (1+2i)(3+4i) + (0+1i)(2+0i) = (-5+10i) + (0+2i) = -5+12i. No conjugation. */
static int test_matmul_c64_accumulates_without_conjugation(void) {
  const i64 sa[] = {1, 2}, sb[] = {2, 1}, sc[] = {1, 1};
  const Complex64 a_data[] = {{1.0f, 2.0f}, {0.0f, 1.0f}};
  const Complex64 b_data[] = {{3.0f, 4.0f}, {2.0f, 0.0f}};
  Tensor a = {0}, b = {0}, c = {0};
  int result = 0;

  const MatmulOp matmul = T_get_backend(CPU_DEVICE)->ops.matmul;
  CHECK_CLEANUP(matmul != NULL);

  CHECK_STATUS_CLEANUP(T_create_tensor(&a, a_data, C64, sa, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_create_tensor(&b, b_data, C64, sb, 2, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&c, C64, sc, 2, cpu_device()), TT_OK);

  CHECK_STATUS_CLEANUP(matmul(c.storage, a.storage, b.storage, 1, 2, 1), TT_OK);

  const Complex64 *out = (const Complex64 *)c.storage->data;
  CHECK_CLEANUP(fabsf(out[0].real - (-5.0f)) <= FLOAT_TOLERANCE);
  CHECK_CLEANUP(fabsf(out[0].imaginary - 12.0f) <= FLOAT_TOLERANCE);
  printf("PASS: matmul c64\n");

cleanup:
  T_destroy_tensor(&c);
  T_destroy_tensor(&b);
  T_destroy_tensor(&a);
  return result;
}

/* -------------------------------------------------------------------------- */
/* Scalar arithmetic                                                         */
/* -------------------------------------------------------------------------- */

typedef Ten_Status (*ScalarOp)(TensorStorage *dst, const TensorStorage *src,
                               size_t numel, Ten_Scalar scalar);

static Ten_Scalar scalar_f32(float value) {
  Ten_Scalar scalar = {.dtype = F32};
  scalar.value.f32 = value;
  return scalar;
}

static Ten_Scalar scalar_i32(int32_t value) {
  Ten_Scalar scalar = {.dtype = I32};
  scalar.value.i32 = value;
  return scalar;
}

static int test_scalar_f32_known_values(void) {
  const i64 shape[] = {4};
  const float input[] = {1.0f, -2.0f, 0.0f, 8.0f};
  const float add_expected[] = {3.0f, 0.0f, 2.0f, 10.0f};
  const float sub_expected[] = {-1.0f, -4.0f, -2.0f, 6.0f};
  const float mul_expected[] = {2.0f, -4.0f, 0.0f, 16.0f};
  const float div_expected[] = {0.5f, -1.0f, 0.0f, 4.0f};
  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);
  Tensor src = {0}, dst = {0};
  int result = 0;

  CHECK_CLEANUP(backend != NULL);
  CHECK_CLEANUP(backend->ops.add_scalar != NULL);
  CHECK_CLEANUP(backend->ops.sub_scalar != NULL);
  CHECK_CLEANUP(backend->ops.mul_scalar != NULL);
  CHECK_CLEANUP(backend->ops.div_scalar != NULL);
  CHECK_STATUS_CLEANUP(
      T_create_tensor(&src, input, F32, shape, 1, cpu_device()), TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&dst, F32, shape, 1, cpu_device()),
                       TT_OK);

  CHECK_STATUS_CLEANUP(
      backend->ops.add_scalar(dst.storage, src.storage, 4, scalar_f32(2.0f)),
      TT_OK);
  CHECK_CLEANUP(check_float_array((const float *)dst.storage->data,
                                  add_expected, 4) == 0);
  CHECK_STATUS_CLEANUP(
      backend->ops.sub_scalar(dst.storage, src.storage, 4, scalar_f32(2.0f)),
      TT_OK);
  CHECK_CLEANUP(check_float_array((const float *)dst.storage->data,
                                  sub_expected, 4) == 0);
  CHECK_STATUS_CLEANUP(
      backend->ops.mul_scalar(dst.storage, src.storage, 4, scalar_f32(2.0f)),
      TT_OK);
  CHECK_CLEANUP(check_float_array((const float *)dst.storage->data,
                                  mul_expected, 4) == 0);
  CHECK_STATUS_CLEANUP(
      backend->ops.div_scalar(dst.storage, src.storage, 4, scalar_f32(2.0f)),
      TT_OK);
  CHECK_CLEANUP(check_float_array((const float *)dst.storage->data,
                                  div_expected, 4) == 0);

  printf("PASS: scalar f32 add/sub/mul/div\n");
cleanup:
  T_destroy_tensor(&dst);
  T_destroy_tensor(&src);
  return result;
}

static int test_scalar_i32_errors(void) {
  const i64 shape[] = {1};
  const int32_t max_value[] = {INT32_MAX};
  const int32_t one[] = {1};
  Tensor src = {0}, dst = {0};
  int result = 0;
  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);
  CHECK_CLEANUP(backend != NULL && backend->ops.add_scalar != NULL &&
                backend->ops.div_scalar != NULL);
  CHECK_STATUS_CLEANUP(
      T_create_tensor(&src, max_value, I32, shape, 1, cpu_device()), TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&dst, I32, shape, 1, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(
      backend->ops.add_scalar(dst.storage, src.storage, 1, scalar_i32(1)),
      TT_ERR_OVERFLOW);

  T_destroy_tensor(&src);
  T_destroy_tensor(&dst);
  CHECK_STATUS_CLEANUP(T_create_tensor(&src, one, I32, shape, 1, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&dst, I32, shape, 1, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(
      backend->ops.div_scalar(dst.storage, src.storage, 1, scalar_i32(0)),
      TT_ERR_OUT_OF_RANGE);
  printf("PASS: scalar i32 overflow and divide by zero\n");
cleanup:
  T_destroy_tensor(&dst);
  T_destroy_tensor(&src);
  return result;
}

static int test_scalar_rejects_dtype_mismatch_and_complex(void) {
  const i64 shape[] = {2};
  const float f32_data[] = {1.0f, 2.0f};
  const Complex64 complex_data[] = {{1.0f, 2.0f}, {3.0f, 4.0f}};
  Tensor src = {0}, dst = {0};
  int result = 0;
  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);
  CHECK_CLEANUP(backend != NULL && backend->ops.add_scalar != NULL);

  CHECK_STATUS_CLEANUP(
      T_create_tensor(&src, f32_data, F32, shape, 1, cpu_device()), TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&dst, F32, shape, 1, cpu_device()),
                       TT_OK);
  Ten_Scalar f64_scalar = {.dtype = F64};
  f64_scalar.value.f64 = 1.0;
  CHECK_STATUS_CLEANUP(
      backend->ops.add_scalar(dst.storage, src.storage, 2, f64_scalar),
      TT_ERR_DTYPE_MISMATCH);

  T_destroy_tensor(&dst);
  T_destroy_tensor(&src);
  CHECK_STATUS_CLEANUP(
      T_create_tensor(&src, complex_data, C64, shape, 1, cpu_device()), TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&dst, C64, shape, 1, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(
      backend->ops.add_scalar(dst.storage, src.storage, 2, scalar_f32(1.0f)),
      TT_ERR_DTYPE_UNSUPPORTED);
  printf("PASS: scalar dtype mismatch and complex rejection\n");
cleanup:
  T_destroy_tensor(&dst);
  T_destroy_tensor(&src);
  return result;
}

static int test_scalar_large_chunk_and_in_place(void) {
  enum { N = 2053 };
  const i64 shape[] = {N};
  float input[N];
  Tensor src = {0}, dst = {0}, inplace = {0};
  int result = 0;
  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);
  CHECK_CLEANUP(backend != NULL && backend->ops.add_scalar != NULL);
  for (size_t i = 0; i < N; ++i)
    input[i] = (float)((int)(i % 101) - 50) * 0.5f;

  CHECK_STATUS_CLEANUP(
      T_create_tensor(&src, input, F32, shape, 1, cpu_device()), TT_OK);
  CHECK_STATUS_CLEANUP(T_tensor_empty(&dst, F32, shape, 1, cpu_device()),
                       TT_OK);
  CHECK_STATUS_CLEANUP(
      backend->ops.add_scalar(dst.storage, src.storage, N, scalar_f32(3.0f)),
      TT_OK);
  const float *out = (const float *)dst.storage->data;
  for (size_t i = 0; i < N; ++i)
    CHECK_CLEANUP(fabsf(out[i] - (input[i] + 3.0f)) <= FLOAT_TOLERANCE);

  CHECK_STATUS_CLEANUP(
      T_create_tensor(&inplace, input, F32, shape, 1, cpu_device()), TT_OK);
  CHECK_STATUS_CLEANUP(backend->ops.add_scalar(inplace.storage, inplace.storage,
                                               N, scalar_f32(3.0f)),
                       TT_OK);
  out = (const float *)inplace.storage->data;
  for (size_t i = 0; i < N; ++i)
    CHECK_CLEANUP(fabsf(out[i] - (input[i] + 3.0f)) <= FLOAT_TOLERANCE);
  printf("PASS: scalar large chunk and in-place\n");
cleanup:
  T_destroy_tensor(&inplace);
  T_destroy_tensor(&dst);
  T_destroy_tensor(&src);
  return result;
}

int main(void) {
  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);

  if (backend == NULL) {
    fprintf(stderr, "FAIL: CPU backend unavailable\n");
    return EXIT_FAILURE;
  }

  if (test_add() || test_subtract() || test_multiply() || test_divide() ||
      test_large_binary("large add", backend->ops.add, TEST_ADD) ||
      test_large_binary("large subtract", backend->ops.sub, TEST_SUB) ||
      test_large_binary("large multiply", backend->ops.mul, TEST_MUL) ||
      test_large_binary("large divide", backend->ops.div, TEST_DIV) ||
      test_matmul_f32_known_values() ||
      test_matmul_f32_non_square_reference() ||
      test_matmul_empty_inner_dimension_gives_zeros() ||
      test_matmul_empty_output_is_ok() ||
      test_matmul_rejects_invalid_requests() ||
      test_matmul_i32_values_and_overflow() ||
      test_matmul_c64_accumulates_without_conjugation() ||
      test_scalar_f32_known_values() || test_scalar_i32_errors() ||
      test_scalar_rejects_dtype_mismatch_and_complex() ||
      test_scalar_large_chunk_and_in_place()) {
    return EXIT_FAILURE;
  }

  printf("\nPASS: %d checks\n", tests_run);

  return EXIT_SUCCESS;
}
