/* CUDA dtype dispatch and validation through the backend table. */
#include <stdio.h>

#include "cuda_ops_test_util.h"

int main(void) {
  int device_status = ten_cuda_test_require_device();
  if (device_status != 0)
    return device_status;

  int result = 0;
  const Ten_Backend *gpu = T_get_backend((Device){.devtype = CUDA});
  TensorStorage in = {0}, out = {0};

  CUDA_TEST_CHECK(gpu != NULL);
  CUDA_TEST_CHECK(gpu->ops.add && gpu->ops.sub && gpu->ops.mul &&
                  gpu->ops.div && gpu->ops.matmul && gpu->ops.add_scalar &&
                  gpu->ops.sub_scalar && gpu->ops.mul_scalar &&
                  gpu->ops.div_scalar);

  /* Every primitive dtype must reach the kernel of its own width. */
  for (int t = 0; t < N_DTYPES; ++t) {
    double host[3], want[3];
    for (size_t i = 0; i < 3; ++i) {
      put(host, t, i, (double)(i + 3));
      put(want, t, i, (double)(2 * (i + 3)));
    }
    CUDA_TEST_CHECK(dev_new(gpu, &in, t, host, 3) == 0);
    CUDA_TEST_CHECK(dev_new_out(gpu, &out, t, 3) == 0);
    CUDA_TEST_STATUS(gpu->ops.add(&out, &in, &in, 3), TT_OK);
    CUDA_TEST_CHECK(check_out(gpu, &out, want, 3, "dispatch") == 0);
    dev_free(gpu, &out);
    dev_free(gpu, &in);
  }

  /* Complex and out-of-range dtypes. Real 16-byte-per-element buffers. */
  CUDA_TEST_CHECK(dev_new(gpu, &in, C128, NULL, 1) == 0);
  CUDA_TEST_CHECK(dev_new(gpu, &out, C128, NULL, 1) == 0);
  {
    const DataType bad[] = {C64, C128, DTYPE_COUNT};
    for (size_t k = 0; k < 3; ++k) {
      in.dtype = out.dtype = bad[k];
      const Ten_Scalar s = {.dtype = bad[k]};
      CUDA_TEST_STATUS(gpu->ops.add(&out, &in, &in, 1),
                       TT_ERR_DTYPE_UNSUPPORTED);
      CUDA_TEST_STATUS(gpu->ops.sub(&out, &in, &in, 1),
                       TT_ERR_DTYPE_UNSUPPORTED);
      CUDA_TEST_STATUS(gpu->ops.mul(&out, &in, &in, 1),
                       TT_ERR_DTYPE_UNSUPPORTED);
      CUDA_TEST_STATUS(gpu->ops.div(&out, &in, &in, 1),
                       TT_ERR_DTYPE_UNSUPPORTED);
      CUDA_TEST_STATUS(gpu->ops.add_scalar(&out, &in, 1, s),
                       TT_ERR_DTYPE_UNSUPPORTED);
      CUDA_TEST_STATUS(gpu->ops.matmul(&out, &in, &in, 1, 1, 1),
                       TT_ERR_DTYPE_UNSUPPORTED);
    }
  }

  /* No implicit promotion at backend level, including valid promotions. */
  {
    const DataType cases[][3] = {/* a, b, out */
                                 {I8, U8, I16},
                                 {I8, I8, I16},
                                 {I32, F32, F32},
                                 {F32, F64, F64},
                                 {F64, F64, F32}};
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k) {
      TensorStorage a = {.dtype = cases[k][0]}, b = {.dtype = cases[k][1]};
      TensorStorage d = {.dtype = cases[k][2]};
      CUDA_TEST_STATUS(gpu->ops.add(&d, &a, &b, 1), TT_ERR_DTYPE_MISMATCH);
    }
    TensorStorage src = {.dtype = I8}, dst = {.dtype = I16};
    CUDA_TEST_STATUS(
        gpu->ops.add_scalar(&dst, &src, 1, make_scalar(I16, 1)),
        TT_ERR_DTYPE_MISMATCH);
    CUDA_TEST_STATUS(gpu->ops.add_scalar(&dst, &dst, 1, make_scalar(I8, 1)),
                     TT_ERR_DTYPE_MISMATCH);
  }

  puts("CUDA dtype tests passed.");

cleanup:
  dev_free(gpu, &out);
  dev_free(gpu, &in);
  return result;
}
