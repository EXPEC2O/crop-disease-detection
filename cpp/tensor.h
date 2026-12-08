// tensor.h
#pragma once
#include "loader.h"
#include <torch/torch.h>

// Convert a Batch (NHWC uint8) into an unnormalized NCHW float tensor of shape {B, 3, 224, 224} in range [0, 1].
torch::Tensor to_tensor_unnormalized(const DataLoader::Batch& batch);

// Standard ImageNet normalization.
torch::Tensor normalize_tensor(torch::Tensor img);

// Training-time augmentation. Applied per-sample.
// If forced_mode is true, the seed is used to determine a specific forced augmentation sequence for samples 0-7.
torch::Tensor augment_tensor(torch::Tensor img, size_t seed, bool forced_mode = false);
