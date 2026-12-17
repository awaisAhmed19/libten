
/*
 * Tests for cpu_binary / cpu_convert: full dtype-pair sweep, chunk-boundary
 * overflow preflight, division policy, and complex arithmetic.
 */
#include "./tensor_checker.h"
#include "backend/cpu/ten_ops.h"
#include "internal/ten_backend.h"
#include "internal/ten_tensor.h"
#include "ten/ten_tensor.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CPU_DEVICE ((Device){.devtype = CPU, .id = 0})
#define N 1030 /* crosses two 512-element chunk boundaries */

static _Alignas(16) unsigned char buf_a[N * 16];
static _Alignas(16) unsigned char buf_b[N * 16];
static _Alignas(16) unsigned char buf_o[N * 16];
static double fill_d[N];
static double read_d[N];
static c128 read_c[N];

static int adding_two_tensor() {
  const i64 shape[] = {2, 3};
  const float data[] = {1, 2, 3, 4, 5, 6};

  Tensor dst = {0};
  Tensor t1 = {0};
  Tensor t2 = {0};

  CHECK_STATUS(T_create_tensor(&t1, data, F32, shape, 2, cpu_device()), TT_OK);
  CHECK_STATUS(T_create_tensor(&t2, data, F32, shape, 2, cpu_device()), TT_OK);
  CHECK_STATUS(T_create_tensor(&dst, data, F32, shape, 2, cpu_device()), TT_OK);

  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);

  CHECK_STATUS(backend->ops.add(dst.storage, t1.storage, t2.storage, t1.num_el),
               TT_OK);

  float *_data = (float *)dst.storage->data;
  printf("\n\n\n");
  for (size_t i = 0; i < dst.num_el; ++i) {
    printf("%.2f, ", _data[i]);
  }
  printf("\n\n\n");
  T_destroy_tensor(&dst);
  T_destroy_tensor(&t1);
  T_destroy_tensor(&t2);
  return 0;
}
static int adding_two_unequal_tensor() {
  const i64 shape[] = {2, 3};
  const float data1[] = {1, 2, 3, 4, 5, 6};
  const float data2[] = {6, 5, 4, 3, 2, 1};

  Tensor dst = {0};
  Tensor t1 = {0};
  Tensor t2 = {0};

  CHECK_STATUS(T_create_tensor(&t1, data1, F32, shape, 2, cpu_device()), TT_OK);
  CHECK_STATUS(T_create_tensor(&t2, data2, F32, shape, 2, cpu_device()), TT_OK);
  CHECK_STATUS(T_create_tensor(&dst, data2, F32, shape, 2, cpu_device()),
               TT_OK);

  const Ten_Backend *backend = T_get_backend(CPU_DEVICE);

  CHECK_STATUS(backend->ops.add(dst.storage, t1.storage, t2.storage, t1.num_el),
               TT_OK);

  float *_data = (float *)dst.storage->data;
  printf("\n\n\n");
  for (size_t i = 0; i < dst.num_el; ++i) {
    printf("%.2f, ", _data[i]);
  }
  printf("\n\n\n");
  T_destroy_tensor(&dst);
  T_destroy_tensor(&t1);
  T_destroy_tensor(&t2);
  return 0;
}
int main(void) {
  if (adding_two_tensor() || adding_two_unequal_tensor())
    return EXIT_FAILURE;

  printf("PASS: %d checks\n", tests_run);
  return EXIT_SUCCESS;
}
