
#pragma once
#include <stdint.h>
#include <stdlib.h>

#include "ten/ten_status.h"
#include "ten/ten_tensor.h"

// ============================================================
// TENSOR
// ============================================================
//
// Construction
// [ ] zeros()
// [ ] ones()
// [ ] full()
// [ ] fromVector()
//
// Properties
// [ ] shape()
// [ ] rank()
// [ ] size()
// [ ] m_data()
// [ ] empty()
//
// Indexing
// [ ] at()
// [ ] operator[]()
//
// Shape manipulation
// [ ] reshape()
// [ ] flatten()
// [ ] squeeze()
// [ ] unsqueeze()
// [ ] transpose()
// [ ] permute()
//
// Element-wise operations
// [ ] add()
// [ ] subtract()
// [ ] multiply()
// [ ] divide()
// [ ] hadamardProduct()
Ten_Status T_add(Tensor *out, const Tensor *a, const Tensor *b);
Ten_Status T_sub(Tensor *out, const Tensor *a, const Tensor *b);
Ten_Status T_mul(Tensor *out, const Tensor *a, const Tensor *b);
Ten_Status T_div(Tensor *out, const Tensor *a, const Tensor *b);
// Scalar operations
// [ ] addScalar()
// [ ] subtractScalar()
// [ ] multiplyScalar()
// [ ] divideScalar()
//
// Reductions
// [ ] sum()
// [ ] mean()
// [ ] variance()
// [ ] standardDeviation()
// [ ] min()
// [ ] max()
// [ ] argmin()
// [ ] argmax()
//
// Broadcasting
// [ ] broadcastTo()
// [ ] canBroadcast()
//
// Linear algebra
// [ ] matmul()
// [ ] dot()
// [ ] outerProduct()
//
// Numerical functions
// [ ] abs()
// [ ] exp()
// [ ] log()
// [ ] sqrt()
// [ ] pow()
// [ ] clamp()
//
// Neural-network operations
// [ ] softmax()
// [ ] logSoftmax()
//
// Memory
// [ ] clone()
// [ ] fill()
// [ ] contiguous()
//
// Comparison
// [ ] isZero()
// [ ] nearEqual()
//
// Debugging
// [ ] print()
