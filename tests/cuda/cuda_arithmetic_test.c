/* CUDA elementwise add/sub/mul/div: known values, boundaries, CPU parity. */
#include <stdio.h>

#include "cuda_ops_test_util.h"

typedef Ten_Status (*bin_fn)(TensorStorage *, const TensorStorage *,
                             const TensorStorage *, size_t);
static const char *const op_names[] = {"add", "sub", "mul", "div"};

static int run_case(const Ten_Backend *gpu, bin_fn gpu_op, bin_fn cpu_op,
                    const char *name, DataType t, const void *a, const void *b,
                    const void *want, size_t n) {
  int result = 0;
  TensorStorage da = {0}, db = {0}, dd = {0};
  size_t dsz = T_get_dtype_size(t);
  void *cpu_out = malloc(n * dsz);

  CUDA_TEST_CHECK(cpu_out != NULL);
  CUDA_TEST_CHECK(dev_new(gpu, &da, t, a, n) == 0);
  CUDA_TEST_CHECK(dev_new(gpu, &db, t, b, n) == 0);
  CUDA_TEST_CHECK(dev_new_out(gpu, &dd, t, n) == 0);
  CUDA_TEST_STATUS(gpu_op(&dd, &da, &db, n), TT_OK);
  CUDA_TEST_CHECK(check_out(gpu, &dd, want, n, name) == 0);

  /* The CPU backend must agree with the same expected values as CUDA. */
  {
    TensorStorage ha = {.dtype = t, .data = (void *)a, .n_bytes = n * dsz};
    TensorStorage hb = {.dtype = t, .data = (void *)b, .n_bytes = n * dsz};
    TensorStorage hd = {.dtype = t, .data = cpu_out, .n_bytes = n * dsz};
    CUDA_TEST_STATUS(cpu_op(&hd, &ha, &hb, n), TT_OK);
    CUDA_TEST_CHECK(check_out(gpu, &dd, cpu_out, n, "cpu-vs-cuda") == 0);
  }

cleanup:
  if (result)
    fprintf(stderr, "  in %s %s n=%zu\n", name, dtype_names[t], n);
  dev_free(gpu, &dd);
  dev_free(gpu, &db);
  dev_free(gpu, &da);
  free(cpu_out);
  return result;
}

/* Deterministic operands that never overflow or divide by zero. */
static void make_operands(DataType t, size_t i, double *a, double *b) {
  if (T_is_dtype_uint(t)) {
    *a = 10 + (double)(i % 11);
    *b = 1 + (double)(i % 5);
  } else {
    *a = (double)(i % 23) - 11; /* negative, zero and positive */
    *b = (double)(1 + i % 5) * (i % 2 ? -1 : 1);
  }
  if (t == F32 || t == F64) {
    *a += 0.5;
    *b += 0.25;
  }
}

static double apply(int op, DataType t, double a, double b) {
  double r = op == 0 ? a + b : op == 1 ? a - b : op == 2 ? a * b : a / b;
  return T_is_dtype_int(t) ? trunc(r) : r;
}

int main(void) {
  int device_status = ten_cuda_test_require_device();
  if (device_status != 0)
    return device_status;

  int result = 0;
  const Ten_Backend *gpu = T_get_backend((Device){.devtype = CUDA});
  const Ten_Backend *cpu = T_get_backend((Device){.devtype = CPU});
  void *a = NULL, *b = NULL, *want = NULL;

  CUDA_TEST_CHECK(gpu != NULL && cpu != NULL);
  CUDA_TEST_CHECK(gpu->ops.add && gpu->ops.sub && gpu->ops.mul && gpu->ops.div);
  {
    const bin_fn gpu_ops[] = {gpu->ops.add, gpu->ops.sub, gpu->ops.mul,
                              gpu->ops.div};
    const bin_fn cpu_ops[] = {cpu->ops.add, cpu->ops.sub, cpu->ops.mul,
                              cpu->ops.div};

    /* Hand-calculated values for every dtype. */
    const double ka[] = {10, 20, 30, 40}, kb[] = {2, 4, 5, 8};
    const double kw[4][4] = {
        {12, 24, 35, 48}, {8, 16, 25, 32}, {20, 80, 150, 320}, {5, 5, 6, 5}};
    for (int t = 0; t < N_DTYPES; ++t) {
      for (int op = 0; op < 4; ++op) {
        double ha[4], hb[4], hw[4]; /* double storage keeps alignment */
        /* 150 and 320 do not fit in 8 bits: use the first two only. */
        size_t n = (op == 2 && (t == I8 || t == U8)) ? 2 : 4;
        for (size_t i = 0; i < n; ++i) {
          put(ha, t, i, ka[i]);
          put(hb, t, i, kb[i]);
          put(hw, t, i, kw[op][i]);
        }
        result |= run_case(gpu, gpu_ops[op], cpu_ops[op], op_names[op], t, ha,
                           hb, hw, n);
      }
    }

    /* Block boundaries (256 threads) and partial final blocks. */
    const size_t lengths[] = {1,    3,    255,  256,  257,  511,  512,
                              513,  1023, 1024, 1025, 2048, 2049, 100003};
    const size_t max_n = 100003;
    a = malloc(max_n * 8);
    b = malloc(max_n * 8);
    want = malloc(max_n * 8);
    CUDA_TEST_CHECK(a && b && want);
    for (int t = 0; t < N_DTYPES; ++t) {
      for (int op = 0; op < 4; ++op) {
        for (size_t i = 0; i < max_n; ++i) {
          double x, y;
          make_operands(t, i, &x, &y);
          put(a, t, i, x);
          put(b, t, i, y);
          put(want, t, i, apply(op, t, get(a, t, i), get(b, t, i)));
        }
        for (size_t k = 0; k < sizeof(lengths) / sizeof(lengths[0]); ++k)
          CUDA_TEST_CHECK(run_case(gpu, gpu_ops[op], cpu_ops[op], op_names[op],
                                   t, a, b, want, lengths[k]) == 0);
      }
    }

    /* Argument validation and zero-length no-op. */
    for (int op = 0; op < 4; ++op) {
      TensorStorage s = {.dtype = F32};
      CUDA_TEST_STATUS(gpu_ops[op](NULL, &s, &s, 1), TT_ERR_INVALID_ARG);
      CUDA_TEST_STATUS(gpu_ops[op](&s, NULL, &s, 1), TT_ERR_INVALID_ARG);
      CUDA_TEST_STATUS(gpu_ops[op](&s, &s, NULL, 1), TT_ERR_INVALID_ARG);
      CUDA_TEST_STATUS(gpu_ops[op](&s, &s, &s, 1), TT_ERR_INVALID_ARG);
      CUDA_TEST_STATUS(gpu_ops[op](&s, &s, &s, 0), TT_OK);
    }
  }

  if (!result)
    puts("CUDA arithmetic tests passed.");

cleanup:
  free(want);
  free(b);
  free(a);
  return result;
}
