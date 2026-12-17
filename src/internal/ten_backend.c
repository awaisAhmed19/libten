#include "internal/ten_backend.h"
#include "backend/cpu/ten_memory.h"
#include "backend/cpu/ten_ops.h"
#include "backend/cuda/ten_ops.h"

#ifdef USE_CUDA
#include "backend/cuda/ten_memory.h"
#endif

static const Ten_Backend cpu_backend = {
    .memory =
        {
            .allocate = cpu_allocate,
            .deallocate = cpu_deallocate,

        },
    .ops =
        {
            .fill = cpu_storage_fill,
            .copy = cpu_copy,
            .add = cpu_add,
            .sub = cpu_sub,
            .mul = cpu_mul,
            .div = cpu_div,
            .matmul = cpu_matmul,
        },
};

#ifdef USE_CUDA
static const Ten_Backend cuda_backend = {
    .memory =
        {
            .allocate = cuda_allocate,
            .deallocate = cuda_deallocate,
        },
    .ops =
        {
            .fill = cuda_storage_fill,
            .copy = cuda_copy,
        },
};
#endif

const Ten_Backend *T_get_backend(Device device) {
  switch (device.devtype) {
  case CPU:
    return &cpu_backend;

  case CUDA:
#ifdef USE_CUDA
    return &cuda_backend;
#else
    return NULL;
#endif

  default:
    return NULL;
  }
}
