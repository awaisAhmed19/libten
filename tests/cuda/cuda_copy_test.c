#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "backend/cuda/ten_memory.h"
#include "backend/cuda/ten_ops.h"

#include "cuda_test_common.h"

/* Round-trips `size` bytes through all four directions. */
static int check_size(size_t size) {
  int result = 0;
  void *a = NULL, *b = NULL;
  unsigned char *in = malloc(size), *out = malloc(size);

  CUDA_TEST_CHECK(in != NULL && out != NULL);
  for (size_t i = 0; i < size; ++i)
    in[i] = (unsigned char)(i * 37 + 11);
  CUDA_TEST_STATUS(cuda_allocate(&a, size), TT_OK);
  CUDA_TEST_STATUS(cuda_allocate(&b, size), TT_OK);

  memset(out, 0, size);
  CUDA_TEST_STATUS(cuda_copy(out, in, size, TEN_COPY_HOST_TO_HOST), TT_OK);
  CUDA_TEST_CHECK(memcmp(in, out, size) == 0);

  memset(out, 0, size);
  CUDA_TEST_STATUS(cuda_copy(a, in, size, TEN_COPY_HOST_TO_DEVICE), TT_OK);
  CUDA_TEST_STATUS(cuda_copy(b, a, size, TEN_COPY_DEVICE_TO_DEVICE), TT_OK);
  CUDA_TEST_STATUS(cuda_copy(out, b, size, TEN_COPY_DEVICE_TO_HOST), TT_OK);
  CUDA_TEST_CHECK(memcmp(in, out, size) == 0);

cleanup:
  if (result)
    fprintf(stderr, "  copy size %zu\n", size);
  (void)cuda_deallocate(&a);
  (void)cuda_deallocate(&b);
  free(out);
  free(in);
  return result;
}

int main(void) {
  int device_status = ten_cuda_test_require_device();
  if (device_status != 0)
    return device_status;

  int result = 0;
  const float source[] = {1.25f, -2.0f, 3.5f, 4.75f, 0.0f, 9.0f, -1.5f, 8.25f};
  const size_t n_bytes = sizeof(source);

  float host_result[sizeof(source) / sizeof(source[0])] = {0};
  float host_result_d2d[sizeof(source) / sizeof(source[0])] = {0};
  float host_copy[sizeof(source) / sizeof(source[0])] = {0};

  void *device_a = NULL;
  void *device_b = NULL;

  CUDA_TEST_STATUS(cuda_allocate(&device_a, n_bytes), TT_OK);
  CUDA_TEST_CHECK(device_a != NULL);

  CUDA_TEST_STATUS(cuda_allocate(&device_b, n_bytes), TT_OK);
  CUDA_TEST_CHECK(device_b != NULL);

  /* Host -> Device */
  CUDA_TEST_STATUS(
      cuda_copy(device_a, source, n_bytes, TEN_COPY_HOST_TO_DEVICE), TT_OK);

  /* Device -> Host */
  CUDA_TEST_STATUS(
      cuda_copy(host_result, device_a, n_bytes, TEN_COPY_DEVICE_TO_HOST),
      TT_OK);
  CUDA_TEST_CHECK(memcmp(source, host_result, n_bytes) == 0);

  /* Device -> Device */
  CUDA_TEST_STATUS(
      cuda_copy(device_b, device_a, n_bytes, TEN_COPY_DEVICE_TO_DEVICE), TT_OK);

  CUDA_TEST_STATUS(
      cuda_copy(host_result_d2d, device_b, n_bytes, TEN_COPY_DEVICE_TO_HOST),
      TT_OK);
  CUDA_TEST_CHECK(memcmp(source, host_result_d2d, n_bytes) == 0);

  /* Host -> Host is also supported by the CUDA memory backend. */
  CUDA_TEST_STATUS(cuda_copy(host_copy, source, n_bytes, TEN_COPY_HOST_TO_HOST),
                   TT_OK);
  CUDA_TEST_CHECK(memcmp(source, host_copy, n_bytes) == 0);

  /* Invalid direction and non-zero-byte NULL pointers must be rejected. */
  CUDA_TEST_STATUS(
      cuda_copy(host_copy, source, sizeof(float), (Ten_CopyKind)-1),
      TT_ERR_INVALID_ARG);
  CUDA_TEST_STATUS(
      cuda_copy(NULL, source, sizeof(float), TEN_COPY_HOST_TO_DEVICE),
      TT_ERR_INVALID_ARG);
  CUDA_TEST_STATUS(
      cuda_copy(host_copy, NULL, sizeof(float), TEN_COPY_DEVICE_TO_HOST),
      TT_ERR_INVALID_ARG);

  /*
   * The implementation treats zero-byte copies as no-ops before validating
   * pointers or direction. These assertions document that contract.
   */
  CUDA_TEST_STATUS(cuda_copy(NULL, NULL, 0, TEN_COPY_HOST_TO_DEVICE), TT_OK);
  CUDA_TEST_STATUS(cuda_copy(NULL, NULL, 0, (Ten_CopyKind)-1), TT_OK);

  {
    const size_t sizes[] = {1, sizeof(double), 64, 1027, (1u << 20) + 3};
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); ++k)
      CUDA_TEST_CHECK(check_size(sizes[k]) == 0);
  }

  puts("CUDA copy tests passed.");

cleanup:
  if (device_a != NULL)
    (void)cuda_deallocate(&device_a);
  if (device_b != NULL)
    (void)cuda_deallocate(&device_b);
  return result;
}
