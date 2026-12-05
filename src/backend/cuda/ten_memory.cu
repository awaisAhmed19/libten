#include <cuda_runtime_api.h>

#include "ten/ten_status.h"
#include "ten_memory.h"

Ten_Status cuda_allocate(void **ptr, size_t n_bytes) {
  if (ptr == NULL)
    return status_error(TT_ERR_INVALID_ARG, "Output pointer is NULL");

  *ptr = NULL;

  if (n_bytes == 0)
    return status_ok();

  cudaError_t err = cudaMalloc(ptr, n_bytes);

  if (err != cudaSuccess) {
    enum Ten_StatusType code =
        (err == cudaErrorMemoryAllocation) ? TT_ERR_NO_MEMORY : TT_ERR_CUDA;

    return status_error(code, cudaGetErrorString(err));
  }
  return status_ok();
}

Ten_Status cuda_deallocate(void **ptr) {
  if (ptr == NULL)
    return status_error(TT_ERR_INVALID_ARG, "Pointer argument is NULL");

  if (*ptr == NULL)
    return status_ok();

  cudaError_t err = cudaFree(*ptr);

  if (err != cudaSuccess)
    return status_error(TT_ERR_CUDA, cudaGetErrorString(err));

  *ptr = NULL;
  return status_ok();
}
