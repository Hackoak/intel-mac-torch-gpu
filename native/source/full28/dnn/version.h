#pragma once

// Version of this project's experimental implementation. Independent of both
// the NVIDIA header release and the host PyTorch version. Major zero prevents
// consumers checking for the vendor ABI from treating this as cuDNN 9.
namespace tinydnn_version {
constexpr int major = 0;
constexpr int minor = 6;
constexpr int patch = 0;
constexpr size_t number = major * 10000 + minor * 100 + patch;
static_assert(major != CUDNN_MAJOR);
} // namespace tinydnn_version
