/*
 * Constructor tests for libten.
 *
 * This white-box test includes tensor.c because Tensor is currently opaque in
 * the public header and the constructor's declaration is not yet public.
 * Compile/run after fixing the constructor's temporary-object ownership and
 * destructor semantics. Against the implementation shown in the discussion,
 * the successful construction case is expected to expose current bugs.
 */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/ten/ten_tensor.h"
#include "../src/internal/ten_tensor.h"

#include "./tensor_checker.h"

static int test_rejects_null_output(void) {
  const i64 shape[] = {2};
  Tensor t = {0};
  const float data[] = {1.0f, 2.0f};

  CHECK_STATUS(T_create_tensor(NULL, data, F32, shape, 1, cpu_device()),
               TT_ERR_INVALID_ARG);

  CHECK(tensor_is_empty(&t));
  return 0;
}

static int test_rejects_invalid_rank(void) {
  int result = EXIT_FAILURE;
  Tensor *t = calloc(1, sizeof(*t));
  const float data[] = {1.0f};

  CHECK(t != NULL);

  CHECK_STATUS(T_create_tensor(t, data, F32, NULL, -1, cpu_device()),
               TT_ERR_INVALID_ARG);

  CHECK(tensor_is_empty(t));

  result = 0;

cleanup:
  if (t != NULL) {
    T_destroy_tensor(t);
    free(t);
  }

  return result;
}

static int test_constructs_and_copies_f32(void) {
  const i64 shape[] = {2, 2};
  float input[] = {1.0f, 2.0f, 3.0f, 4.0f};
  Tensor *t = calloc(1, sizeof(*t));

  CHECK(t != NULL);

  CHECK_STATUS(T_create_tensor(t, input, F32, shape, 2, cpu_device()), TT_OK);

  CHECK(t->rank == 2);
  CHECK(t->num_el == 4);
  CHECK(t->offset == 0);
  CHECK(t->shape[0] == 2 && t->shape[1] == 2);
  CHECK(t->strides[0] == 2 && t->strides[1] == 1);
  CHECK(t->storage != NULL);
  CHECK(t->storage->dtype == F32);
  CHECK(t->storage->n_bytes == 4 * sizeof(float));
  CHECK(t->storage->data != NULL);
  CHECK(memcmp(t->storage->data, input, sizeof(input)) == 0);

  /* Verify that the tensor owns an independent copy. */
  input[0] = 99.0f;
  CHECK(((float *)t->storage->data)[0] == 1.0f);

  T_destroy_tensor(t);
  CHECK(tensor_is_empty(t));
  free(t);

  return 0;
}

static int test_scalar(void) {
  const float scalar_value = 42.0f;
  Tensor *t = calloc(1, sizeof(*t));

  CHECK(t != NULL);
  CHECK_STATUS(T_create_tensor(t, &scalar_value, F32, NULL, 0,
                               (Device){.devtype = CPU, .id = 0}),
               TT_OK);

  CHECK(t->rank == 0);
  CHECK(t->num_el == 1);
  CHECK(t->shape == NULL);
  CHECK(t->strides == NULL);
  CHECK(t->storage != NULL);
  CHECK(t->storage->n_bytes == sizeof(float));
  CHECK(*(float *)t->storage->data == 42.0f);

  T_destroy_tensor(t);
  free(t);
  return 0;
}

static int test_empty_tensor(void) {
  const i64 shape[] = {2, 0, 4};
  Tensor *t = calloc(1, sizeof(*t));

  CHECK(t != NULL);

  CHECK_STATUS(T_create_tensor(t, NULL, F32, shape, 3, cpu_device()), TT_OK);

  CHECK(t->rank == 3);
  CHECK(t->num_el == 0);
  CHECK(t->shape[0] == 2);
  CHECK(t->shape[1] == 0);
  CHECK(t->shape[2] == 4);

  CHECK(t->storage != NULL);
  CHECK(t->storage->dtype == F32);
  CHECK(t->storage->n_bytes == 0);
  CHECK(t->storage->data == NULL);

  CHECK(t->strides[0] == 0);
  CHECK(t->strides[1] == 4);
  CHECK(t->strides[2] == 1);

  T_destroy_tensor(t);
  CHECK(tensor_is_empty(t));
  free(t);

  return 0;
}

static int test_tensor_empty_allocates_without_initialization(void) {
  const i64 shape[] = {2, 3};
  Tensor t = {0};

  CHECK_STATUS(T_tensor_empty(&t, F32, shape, 2, cpu_device()), TT_OK);

  CHECK(t.rank == 2);
  CHECK(t.num_el == 6);
  CHECK(t.offset == 0);
  CHECK(t.shape[0] == 2 && t.shape[1] == 3);
  CHECK(t.strides[0] == 3 && t.strides[1] == 1);
  CHECK(t.storage != NULL);
  CHECK(t.storage->dtype == F32);
  CHECK(t.storage->device.devtype == CPU);
  CHECK(t.storage->n_bytes == 6 * sizeof(float));
  CHECK(t.storage->data != NULL);

  /* Do not inspect values: their contents are intentionally indeterminate. */
  T_destroy_tensor(&t);
  CHECK(tensor_is_empty(&t));
  return 0;
}

static int test_tensor_empty_supports_complex_dtype(void) {
  const i64 shape[] = {4};
  Tensor t = {0};

  CHECK_STATUS(T_tensor_empty(&t, C128, shape, 1, cpu_device()), TT_OK);
  CHECK(t.num_el == 4);
  CHECK(t.storage != NULL);
  CHECK(t.storage->dtype == C128);
  CHECK(t.storage->n_bytes == 4 * sizeof(c128));
  CHECK(t.storage->data != NULL);

  T_destroy_tensor(&t);
  CHECK(tensor_is_empty(&t));
  return 0;
}

static int test_tensor_empty_rejects_nonempty_destination(void) {
  const i64 shape[] = {2};
  const float data[] = {1.0f, 2.0f};
  Tensor t = {0};

  CHECK_STATUS(T_create_tensor(&t, data, F32, shape, 1, cpu_device()), TT_OK);
  CHECK_STATUS(T_tensor_empty(&t, F32, shape, 1, cpu_device()),
               TT_ERR_INVALID_STATE);
  CHECK(t.num_el == 2);
  CHECK(((const float *)t.storage->data)[0] == 1.0f);

  T_destroy_tensor(&t);
  return 0;
}

int main(void) {
  if (test_rejects_null_output() || test_rejects_invalid_rank() ||
      test_constructs_and_copies_f32() || test_scalar() ||
      test_empty_tensor() ||
      test_tensor_empty_allocates_without_initialization() ||
      test_tensor_empty_supports_complex_dtype() ||
      test_tensor_empty_rejects_nonempty_destination()) {
    return EXIT_FAILURE;
  }

  printf("PASS: %d checks\n", tests_run);
  return EXIT_SUCCESS;
}
