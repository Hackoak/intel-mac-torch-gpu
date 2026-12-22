#pragma once
#include <stdint.h>
struct TinyAttentionParams {
  int heads, ratio, value_ratio, width;
  float dropout;
  const int64_t *seed, *offset;
  const float *bias;
  int64_t strides[4];
};
