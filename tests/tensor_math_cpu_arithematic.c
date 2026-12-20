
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
#include <stdio.h>
#include <stdlib.h>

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
      test_large_binary("large divide", backend->ops.div, TEST_DIV)) {
    return EXIT_FAILURE;
  }

  printf("\nPASS: %d checks\n", tests_run);

  return EXIT_SUCCESS;
}
