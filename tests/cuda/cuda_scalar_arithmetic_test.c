/* CUDA tensor-scalar ops: every dtype, operand order, block boundaries. */
#include <stdio.h>

#include "cuda_ops_test_util.h"

typedef Ten_Status (*scalar_fn)(TensorStorage *, const TensorStorage *, size_t,
                                Ten_Scalar);
static const char *const op_names[] = {"add_scalar", "sub_scalar", "mul_scalar",
                                       "div_scalar"};

static int run_case(const Ten_Backend *gpu, scalar_fn fn, const char *name,
                    DataType t, const void *src, Ten_Scalar s, const void *want,
                    size_t n) {
  int result = 0;
  TensorStorage ds = {0}, dd = {0};

  CUDA_TEST_CHECK(dev_new(gpu, &ds, t, src, n) == 0);
  CUDA_TEST_CHECK(dev_new_out(gpu, &dd, t, n) == 0);
  CUDA_TEST_STATUS(fn(&dd, &ds, n, s), TT_OK);
  CUDA_TEST_CHECK(check_out(gpu, &dd, want, n, name) == 0);

cleanup:
  if (result)
    fprintf(stderr, "  in %s %s n=%zu\n", name, dtype_names[t], n);
  dev_free(gpu, &dd);
  dev_free(gpu, &ds);
  return result;
}

int main(void) {
  int device_status = ten_cuda_test_require_device();
  if (device_status != 0)
    return device_status;

  int result = 0;
  const Ten_Backend *gpu = T_get_backend((Device){.devtype = CUDA});
  void *src = NULL, *want = NULL;

  CUDA_TEST_CHECK(gpu != NULL);
  CUDA_TEST_CHECK(gpu->ops.add_scalar && gpu->ops.sub_scalar &&
                  gpu->ops.mul_scalar && gpu->ops.div_scalar);
  {
    const scalar_fn fns[] = {gpu->ops.add_scalar, gpu->ops.sub_scalar,
                             gpu->ops.mul_scalar, gpu->ops.div_scalar};
    const size_t lengths[] = {0,   1,   255,  256,  257,
                              512, 513, 1024, 1025, 100003};
    const size_t max_n = 100003;
    src = malloc(max_n * 8);
    want = malloc(max_n * 8);
    CUDA_TEST_CHECK(src && want);

    for (int t = 0; t < N_DTYPES; ++t) {
      /* src = 10,20,30,40,10,... and scalar 2; results fit in int8. */
      for (int op = 0; op < 4; ++op) {
        static const double table[4][4] = {{12, 22, 32, 42},
                                           {8, 18, 28, 38},
                                           {20, 40, 60, 80},
                                           {5, 10, 15, 20}};
        for (size_t i = 0; i < max_n; ++i) {
          put(src, t, i, 10.0 * (double)(1 + i % 4));
          put(want, t, i, table[op][i % 4]);
        }
        for (size_t k = 0; k < sizeof(lengths) / sizeof(lengths[0]); ++k)
          CUDA_TEST_CHECK(run_case(gpu, fns[op], op_names[op], t, src,
                                   make_scalar(t, 2), want, lengths[k]) == 0);
      }
    }

    /* Wide values catch truncation when the union member is read. */
    {
      const int64_t wide = INT64_C(1) << 40;
      const int64_t in[] = {1, -5}, out[] = {wide + 1, wide - 5};
      CUDA_TEST_CHECK(run_case(gpu, fns[0], "add_scalar wide", I64, in,
                               (Ten_Scalar){.dtype = I64, .value.i64 = wide},
                               out, 2) == 0);
      const uint64_t big = UINT64_C(1) << 63;
      const uint64_t uin[] = {1, 7}, uout[] = {big + 1, big + 7};
      CUDA_TEST_CHECK(run_case(gpu, fns[0], "add_scalar wide", U64, uin,
                               (Ten_Scalar){.dtype = U64, .value.u64 = big},
                               uout, 2) == 0);
    }

    /* Argument validation. */
    for (int op = 0; op < 4; ++op) {
      TensorStorage f = {.dtype = F32}, d = {.dtype = F64};
      const Ten_Scalar ok = make_scalar(F32, 2);
      CUDA_TEST_STATUS(fns[op](NULL, &f, 1, ok), TT_ERR_INVALID_ARG);
      CUDA_TEST_STATUS(fns[op](&f, NULL, 1, ok), TT_ERR_INVALID_ARG);
      CUDA_TEST_STATUS(fns[op](&f, &f, 1, ok), TT_ERR_INVALID_ARG);
      CUDA_TEST_STATUS(fns[op](&f, &f, 1, make_scalar(F64, 2)),
                       TT_ERR_DTYPE_MISMATCH);
      CUDA_TEST_STATUS(fns[op](&f, &d, 1, ok), TT_ERR_DTYPE_MISMATCH);
      CUDA_TEST_STATUS(fns[op](&f, &f, 1, (Ten_Scalar){.dtype = DTYPE_COUNT}),
                       TT_ERR_DTYPE_UNSUPPORTED);
    }
  }

  if (!result)
    puts("CUDA scalar arithmetic tests passed.");

cleanup:
  free(want);
  free(src);
  return result;
}
