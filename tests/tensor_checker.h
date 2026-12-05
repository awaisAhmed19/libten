#ifndef TEN_TEST_COMMON_H
#define TEN_TEST_COMMON_H

/*
 * Shared helpers for every libten test (CPU tests in tests/, CUDA tests in
 * tests/cuda/). Replaces tensor_checker.h and cuda/cuda_test_common.h.
 *
 * Assertion styles:
 *
 *   CHECK(expr)
 *   CHECK_STATUS(expr, expected)
 *       For functions returning int. On failure: report and `return 1;`.
 *
 *   CHECK_CLEANUP(expr)
 *   CHECK_STATUS_CLEANUP(expr, expected)
 *       For tests that must release resources. The enclosing function needs
 *       `int result = 0;` and a `cleanup:` label. On failure: report, set
 *       result = 1 and `goto cleanup;`.
 *
 * Every assertion increments tests_run; each test translation unit has its
 * own copy of the counter.
 */

#include <stdio.h>

#include "ten/ten_status.h"
#include "ten/ten_tensor.h"
#include "ten/ten_types.h"

#ifdef TEN_TEST_HAS_CUDA
#include <cuda_runtime.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define TEN_TEST_UNUSED __attribute__((unused))
#else
#define TEN_TEST_UNUSED
#endif

/* CTest SKIP_RETURN_CODE used by tests that need hardware that is absent. */
#define TEN_TEST_SKIP_CODE 77

static int tests_run TEN_TEST_UNUSED;

/*
 * Devices
 *  */

#define CPU_DEVICE ((Device){.devtype = CPU, .id = 0})
#define CUDA_DEVICE ((Device){.devtype = CUDA, .id = 0})

static inline Device cpu_device(void) { return CPU_DEVICE; }
static inline Device cuda_device(void) { return CUDA_DEVICE; }

/*
 * Tensor state
 *  */

/* True when t is the documented empty state (as left by a failed constructor
 * or after T_destroy_tensor). */
static inline int tensor_is_empty(const Tensor *t) {
  return t != NULL && t->storage == NULL && t->shape == NULL &&
         t->strides == NULL && t->rank == 0 && t->offset == 0 && t->num_el == 0;
}

/*
 * Failure reporting
 *  */

static inline void ten_test_report_check(const char *file, int line,
                                         const char *expr) {
  fprintf(stderr, "FAIL %s:%d: %s\n", file, line, expr);
}

static inline void ten_test_report_status(const char *file, int line,
                                          int expected, Ten_Status got) {
  fprintf(stderr, "FAIL %s:%d: expected status %d, got %d (%s)\n", file, line,
          expected, (int)got.stype, got.msg ? got.msg : "no message");
}

/*
 * Assertions that return 1
 *  */

#define CHECK(expr)                                                            \
  do {                                                                         \
    ++tests_run;                                                               \
    if (!(expr)) {                                                             \
      ten_test_report_check(__FILE__, __LINE__, #expr);                        \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define CHECK_STATUS(expr, expected)                                           \
  do {                                                                         \
    Ten_Status status_check_ = (expr);                                         \
    ++tests_run;                                                               \
    if (status_check_.stype != (expected)) {                                   \
      ten_test_report_status(__FILE__, __LINE__, (int)(expected),              \
                             status_check_);                                   \
      return 1;                                                                \
    }                                                                          \
  } while (0)

/*
 * Assertions that jump to `cleanup:` (require `int result`)
 *  */

#define CHECK_CLEANUP(expr)                                                    \
  do {                                                                         \
    ++tests_run;                                                               \
    if (!(expr)) {                                                             \
      ten_test_report_check(__FILE__, __LINE__, #expr);                        \
      result = 1;                                                              \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_STATUS_CLEANUP(expr, expected)                                   \
  do {                                                                         \
    Ten_Status status_check_ = (expr);                                         \
    ++tests_run;                                                               \
    if (status_check_.stype != (expected)) {                                   \
      ten_test_report_status(__FILE__, __LINE__, (int)(expected),              \
                             status_check_);                                   \
      result = 1;                                                              \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

/*
 * CUDA availability (always defined; reports "unavailable" in builds without
 * TEN_TEST_HAS_CUDA so callers need no #ifdef)
 *  */

/* True when a CUDA device exists and device 0 can be selected. */
static inline int ten_test_cuda_device_available(void) {
#ifdef TEN_TEST_HAS_CUDA
  int count = 0;

  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    (void)cudaGetLastError();
    return 0;
  }

  if (cudaSetDevice(0) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }

  return 1;
#else
  return 0;
#endif
}

/*
 * Returns 0 when a usable CUDA device is available, or TEN_TEST_SKIP_CODE
 * (77) so CTest reports the test as skipped.
 */
static inline int ten_test_require_cuda_device(void) {
#ifdef TEN_TEST_HAS_CUDA
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);

  if (err != cudaSuccess || device_count == 0) {
    fprintf(stderr, "[SKIP] No usable CUDA device: %s\n",
            err == cudaSuccess ? "no CUDA devices found"
                               : cudaGetErrorString(err));
    (void)cudaGetLastError();
    return TEN_TEST_SKIP_CODE;
  }

  err = cudaSetDevice(0);
  if (err != cudaSuccess) {
    fprintf(stderr, "[SKIP] Could not select CUDA device 0: %s\n",
            cudaGetErrorString(err));
    (void)cudaGetLastError();
    return TEN_TEST_SKIP_CODE;
  }

  return 0;
#else
  fprintf(stderr, "[SKIP] Built without CUDA support\n");
  return TEN_TEST_SKIP_CODE;
#endif
}

#endif /* TEN_TEST_COMMON_H */
