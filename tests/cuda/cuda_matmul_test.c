/* CUDA matmul: known values, partial 16x16 blocks, empty dims, all dtypes. */
#include <stdio.h>

#include "cuda_ops_test_util.h"

static int run_case(const Ten_Backend *gpu, DataType t, size_t M, size_t K,
                    size_t N) {
  const Ten_Backend *cpu = T_get_backend((Device){.devtype = CPU});
  int result = 0;
  TensorStorage da = {0}, db = {0}, dd = {0};
  size_t dsz = T_get_dtype_size(t);
  void *a = malloc(M * K * dsz + 1), *b = malloc(K * N * dsz + 1);
  void *want = malloc(M * N * dsz + 1), *cpu_out = malloc(M * N * dsz + 1);

  CUDA_TEST_CHECK(a && b && want && cpu_out);
  /* Values 0..2 keep the sum <= 4*K, so K <= 31 fits in int8. */
  for (size_t i = 0; i < M * K; ++i)
    put(a, t, i, (double)((i * 7 + 1) % 3));
  for (size_t i = 0; i < K * N; ++i)
    put(b, t, i, (double)((i * 5 + 2) % 3));
  for (size_t r = 0; r < M; ++r)
    for (size_t c = 0; c < N; ++c) {
      double sum = 0;
      for (size_t p = 0; p < K; ++p)
        sum += get(a, t, r * K + p) * get(b, t, p * N + c);
      put(want, t, r * N + c, sum);
    }

  CUDA_TEST_CHECK(dev_new(gpu, &da, t, a, M * K) == 0);
  CUDA_TEST_CHECK(dev_new(gpu, &db, t, b, K * N) == 0);
  CUDA_TEST_CHECK(dev_new_out(gpu, &dd, t, M * N) == 0);
  CUDA_TEST_STATUS(gpu->ops.matmul(&dd, &da, &db, M, K, N), TT_OK);
  CUDA_TEST_CHECK(check_out(gpu, &dd, want, M * N, "matmul") == 0);

  if (M && K && N) {
    TensorStorage ha = {.dtype = t, .data = a, .n_bytes = M * K * dsz};
    TensorStorage hb = {.dtype = t, .data = b, .n_bytes = K * N * dsz};
    TensorStorage hd = {.dtype = t, .data = cpu_out, .n_bytes = M * N * dsz};
    CUDA_TEST_STATUS(cpu->ops.matmul(&hd, &ha, &hb, M, K, N), TT_OK);
    CUDA_TEST_CHECK(check_out(gpu, &dd, cpu_out, M * N, "cpu-vs-cuda") == 0);
  }

cleanup:
  if (result)
    fprintf(stderr, "  in matmul %s %zux%zux%zu\n", dtype_names[t], M, K, N);
  dev_free(gpu, &dd);
  dev_free(gpu, &db);
  dev_free(gpu, &da);
  free(cpu_out);
  free(want);
  free(b);
  free(a);
  return result;
}

int main(void) {
  int device_status = ten_cuda_test_require_device();
  if (device_status != 0)
    return device_status;

  int result = 0;
  const Ten_Backend *gpu = T_get_backend((Device){.devtype = CUDA});
  TensorStorage da = {0}, db = {0}, dd = {0};

  CUDA_TEST_CHECK(gpu != NULL && gpu->ops.matmul != NULL);

  {
    const float a[] = {1, 2, 3, 4}, b[] = {5, 6, 7, 8};
    const float want[] = {19, 22, 43, 50};
    CUDA_TEST_CHECK(dev_new(gpu, &da, F32, a, 4) == 0);
    CUDA_TEST_CHECK(dev_new(gpu, &db, F32, b, 4) == 0);
    CUDA_TEST_CHECK(dev_new_out(gpu, &dd, F32, 4) == 0);
    CUDA_TEST_STATUS(gpu->ops.matmul(&dd, &da, &db, 2, 2, 2), TT_OK);
    CUDA_TEST_CHECK(check_out(gpu, &dd, want, 4, "matmul known") == 0);
  }

  {
    const size_t shapes[][3] = {
        {1, 1, 1},    {1, 5, 40},   {40, 5, 1},   {3, 5, 4},
        {15, 7, 17},  {16, 16, 16}, {17, 15, 33}, {31, 31, 32},
        {33, 3, 15},  {0, 3, 4},    {3, 4, 0},    {3, 0, 4},
        {17, 0, 33}};
    for (int t = 0; t < N_DTYPES; ++t)
      for (size_t k = 0; k < sizeof(shapes) / sizeof(shapes[0]); ++k)
        CUDA_TEST_CHECK(run_case(gpu, t, shapes[k][0], shapes[k][1],
                                 shapes[k][2]) == 0);
  }

  /* Validation. dd holds real F32 storage here. */
  CUDA_TEST_STATUS(gpu->ops.matmul(NULL, &da, &db, 2, 2, 2),
                   TT_ERR_INVALID_ARG);
  CUDA_TEST_STATUS(gpu->ops.matmul(&dd, NULL, &db, 2, 2, 2),
                   TT_ERR_INVALID_ARG);
  CUDA_TEST_STATUS(gpu->ops.matmul(&dd, &da, NULL, 2, 2, 2),
                   TT_ERR_INVALID_ARG);
  {
    TensorStorage empty = {.dtype = F32}, other = {.dtype = F64};
    CUDA_TEST_STATUS(gpu->ops.matmul(&dd, &empty, &db, 2, 2, 2),
                     TT_ERR_INVALID_ARG);
    CUDA_TEST_STATUS(gpu->ops.matmul(&dd, &other, &db, 2, 2, 2),
                     TT_ERR_DTYPE_MISMATCH);
    empty.dtype = DTYPE_COUNT;
    CUDA_TEST_STATUS(gpu->ops.matmul(&empty, &empty, &empty, 2, 2, 2),
                     TT_ERR_DTYPE_UNSUPPORTED);
  }

  puts("CUDA matmul tests passed.");

cleanup:
  dev_free(gpu, &dd);
  dev_free(gpu, &db);
  dev_free(gpu, &da);
  return result;
}
