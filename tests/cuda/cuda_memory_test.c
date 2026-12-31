#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "backend/cuda/ten_memory.h"
#include "backend/cuda/ten_ops.h"
#include "cuda_test_common.h"

int main(void) {
  int device_status = ten_cuda_test_require_device();
  if (device_status != 0)
    return device_status;

  int result = 0;
  void *device_ptr = NULL;
  void *zero_ptr = (void *)1;

  /* Zero-byte allocation is a successful no-op and clears the output. */
  CUDA_TEST_STATUS(cuda_allocate(&zero_ptr, 0), TT_OK);
  CUDA_TEST_CHECK(zero_ptr == NULL);

  /* A real allocation must return a non-NULL device pointer. */
  CUDA_TEST_STATUS(cuda_allocate(&device_ptr, 256), TT_OK);
  CUDA_TEST_CHECK(device_ptr != NULL);

  /* Deallocation releases the allocation and clears the caller's pointer. */
  CUDA_TEST_STATUS(cuda_deallocate(&device_ptr), TT_OK);
  CUDA_TEST_CHECK(device_ptr == NULL);

  /* Deallocating an already-NULL pointer is intentionally idempotent. */
  CUDA_TEST_STATUS(cuda_deallocate(&device_ptr), TT_OK);
  CUDA_TEST_CHECK(device_ptr == NULL);

  /* Invalid pointer-to-pointer arguments must be rejected. */
  CUDA_TEST_STATUS(cuda_allocate(NULL, 16), TT_ERR_INVALID_ARG);
  CUDA_TEST_STATUS(cuda_deallocate(NULL), TT_ERR_INVALID_ARG);

  /* Larger buffer: write, read back, free. */
  {
    static unsigned char in[1 << 20], out[1 << 20];
    for (size_t i = 0; i < sizeof(in); ++i)
      in[i] = (unsigned char)(i * 31 + 7);
    CUDA_TEST_STATUS(cuda_allocate(&device_ptr, sizeof(in)), TT_OK);
    CUDA_TEST_CHECK(device_ptr != NULL);
    CUDA_TEST_STATUS(
        cuda_copy(device_ptr, in, sizeof(in), TEN_COPY_HOST_TO_DEVICE), TT_OK);
    CUDA_TEST_STATUS(
        cuda_copy(out, device_ptr, sizeof(out), TEN_COPY_DEVICE_TO_HOST),
        TT_OK);
    CUDA_TEST_CHECK(memcmp(in, out, sizeof(in)) == 0);
    CUDA_TEST_STATUS(cuda_deallocate(&device_ptr), TT_OK);
    CUDA_TEST_CHECK(device_ptr == NULL);
  }

  /* An impossible request fails and leaves the output pointer NULL. */
  {
    void *huge = (void *)1;
    CUDA_TEST_STATUS(cuda_allocate(&huge, SIZE_MAX / 2), TT_ERR_NO_MEMORY);
    CUDA_TEST_CHECK(huge == NULL);
    (void)cudaGetLastError(); /* clear the expected error */
  }

  puts("CUDA memory tests passed.");

cleanup:
  if (device_ptr != NULL)
    (void)cuda_deallocate(&device_ptr);
  return result;
}
