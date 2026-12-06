#ifndef TEN_CPU_CONVERT_H
#define TEN_CPU_CONVERT_H

#include <stddef.h>

#include "ten/ten_status.h"
#include "ten/ten_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Converts numel contiguous elements from src_dtype to dst_dtype.
 *
 * Intended for dtype promotion only: the caller guarantees dst_dtype can
 * represent src_dtype per promotion_table. This is NOT the public explicit
 * cast (no narrowing, NaN/Inf, or saturation policy).
 *
 * Supported: any real -> any real, any real -> complex, C64 -> C64/C128,
 * C128 -> C128. Anything else returns TT_ERR_DTYPE_UNSUPPORTED.
 */
Ten_Status cpu_convert(void *dst, DataType dst_dtype, const void *src,
                       DataType src_dtype, size_t numel);

#ifdef __cplusplus
}
#endif

#endif /* TEN_CPU_CONVERT_H */
