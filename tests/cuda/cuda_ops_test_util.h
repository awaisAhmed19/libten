/* Shared helpers for the CUDA operation tests. Include after <stdio.h>. */
#ifndef TEN_CUDA_OPS_TEST_UTIL_H
#define TEN_CUDA_OPS_TEST_UTIL_H

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal/ten_backend.h"
#include "internal/ten_tensor.h"
#include "cuda_test_common.h"

#define N_DTYPES 10 /* I8 .. F64 */
#define GUARD 8     /* sentinel elements after every output */
#define SENTINEL 0xAB

static const char *const dtype_names[] = {"I8",  "I16", "I32", "I64", "U8",
                                          "U16", "U32", "U64", "F32", "F64"};

#define DTYPE_CASES(X)                                                         \
  X(I8, int8_t, i8) X(I16, int16_t, i16) X(I32, int32_t, i32)                  \
  X(I64, int64_t, i64) X(U8, uint8_t, u8) X(U16, uint16_t, u16)                \
  X(U32, uint32_t, u32) X(U64, uint64_t, u64) X(F32, float, f32)               \
  X(F64, double, f64)

static void put(void *p, DataType t, size_t i, double v) {
  switch (t) {
#define X(E, T, M) case E: ((T *)p)[i] = (T)v; break;
    DTYPE_CASES(X)
#undef X
  default: break;
  }
}

static double get(const void *p, DataType t, size_t i) {
  switch (t) {
#define X(E, T, M) case E: return (double)((const T *)p)[i];
    DTYPE_CASES(X)
#undef X
  default: return NAN;
  }
}

static Ten_Scalar make_scalar(DataType t, double v) {
  Ten_Scalar s = {.dtype = t};
  switch (t) {
#define X(E, T, M) case E: s.value.M = (T)v; break;
    DTYPE_CASES(X)
#undef X
  default: break;
  }
  return s;
}

/* Integer results must match exactly; floats use a tolerance. */
static int close_enough(DataType t, double actual, double expected) {
  if (t != F32 && t != F64)
    return actual == expected;
  double rel = t == F32 ? 1e-5 : 1e-12;
  return isfinite(actual) &&
         fabs(actual - expected) <= rel + rel * fabs(expected);
}

/* Allocates device storage for n elements and uploads host if non-NULL. */
static int dev_new(const Ten_Backend *be, TensorStorage *s, DataType t,
                   const void *host, size_t n) {
  size_t bytes = n * T_get_dtype_size(t);
  memset(s, 0, sizeof(*s));
  s->dtype = t;
  s->n_bytes = bytes;
  if (be->memory.allocate(&s->data, bytes).stype != TT_OK)
    return 1;
  if (host != NULL && bytes != 0 &&
      be->ops.copy(s->data, host, bytes, TEN_COPY_HOST_TO_DEVICE).stype != TT_OK)
    return 1;
  return 0;
}

static void dev_free(const Ten_Backend *be, TensorStorage *s) {
  if (s->data != NULL)
    (void)be->memory.deallocate(&s->data);
}

/* Output of n elements plus guard, pre-filled with the sentinel byte. */
static int dev_new_out(const Ten_Backend *be, TensorStorage *s, DataType t,
                       size_t n) {
  size_t bytes = (n + GUARD) * T_get_dtype_size(t);
  void *fill = malloc(bytes);
  if (fill == NULL)
    return 1;
  memset(fill, SENTINEL, bytes);
  int rc = dev_new(be, s, t, fill, n + GUARD);
  free(fill);
  return rc;
}

/* Downloads dst and checks all n values and the guard region. */
static int check_out(const Ten_Backend *be, const TensorStorage *dst,
                     const void *expected, size_t n, const char *what) {
  DataType t = dst->dtype;
  size_t dsz = T_get_dtype_size(t), bytes = (n + GUARD) * dsz;
  unsigned char *host = malloc(bytes);
  int rc = 1;
  if (host == NULL ||
      be->ops.copy(host, dst->data, bytes, TEN_COPY_DEVICE_TO_HOST).stype !=
          TT_OK) {
    fprintf(stderr, "FAIL %s %s n=%zu: readback\n", what, dtype_names[t], n);
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    if (!close_enough(t, get(host, t, i), get(expected, t, i))) {
      fprintf(stderr, "FAIL %s %s n=%zu index %zu: got %.17g, want %.17g\n",
              what, dtype_names[t], n, i, get(host, t, i), get(expected, t, i));
      goto done;
    }
  }
  for (size_t i = n * dsz; i < bytes; ++i) {
    if (host[i] != SENTINEL) {
      fprintf(stderr, "FAIL %s %s n=%zu: wrote past the end\n", what,
              dtype_names[t], n);
      goto done;
    }
  }
  rc = 0;
done:
  free(host);
  return rc;
}

#endif
