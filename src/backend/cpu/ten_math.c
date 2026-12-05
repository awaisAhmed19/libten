#include <stdint.h>
#include <stdlib.h>

#include "ten/ten_status.h"
#include "ten/ten_tensor.h"

typedef enum { TEN_OP_ADD, TEN_OP_SUB, TEN_OP_MUL, TEN_OP_DIV } Ten_BinaryOp;

Ten_Status ten_binary_dispatch(Tensor *out, const Tensor *a, const Tensor *b,
                               Ten_BinaryOp op);
