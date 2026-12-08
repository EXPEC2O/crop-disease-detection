#include "tensor.h"
#include <random>
#include <algorithm>

torch::Tensor to_tensor_unnormalized(const DataLoader::Batch& batch) {
    const int64_t B = batch.batch_size;
    auto img = torch::from_blob(const_cast<uint8_t*>(batch.x.data()),
                                {B, 224, 224, 3}, torch::kUInt8)
                   .permute({0, 3, 1, 2});
    return img.to(torch::kFloat32).div(255).contiguous();
}

torch::Tensor normalize_tensor(torch::Tensor img) {
    img = img.sub(torch::tensor({0.485f, 0.456f, 0.406f}).view({1, 3, 1, 1}))
              .div(torch::tensor({0.229f, 0.224f, 0.225f}).view({1, 3, 1, 1}));
    return img.contiguous();
}

torch::Tensor augment_tensor(torch::Tensor img, size_t seed, bool forced_mode) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> factor_dist(0.8f, 1.2f);
    std::uniform_real_distribution<float> sigma_dist(0.5f, 2.5f);
    std::uniform_real_distribution<float> zoom_area_dist(0.25f, 1.0f);
    std::uniform_real_distribution<float> aspect_dist(0.75f, 1.33f);
    std::uniform_int_distribution<int> lr_dist(56, 160);

    int64_t B = img.size(0);
    torch::Tensor augmented = img.clone();

    for (int64_t i = 0; i < B; ++i) {
        torch::Tensor sample = augmented[i].clone();

        if (!forced_mode) {
            if (dist(g) < 0.5f) sample = torch::flip(sample, {2});
            if (dist(g) < 0.5f) sample = torch::flip(sample, {1});
            float b = factor_dist(g);
            float c = factor_dist(g);
            sample = (sample - 0.5f) * c + 0.5f;
            sample = sample * b;
        }

        // Blur
        bool do_blur = forced_mode ? (i < 2) : (dist(g) < 0.3f);
        float sigma = forced_mode ? (i == 0 ? 2.5f : 1.5f) : sigma_dist(g);
        if (do_blur) {
            int ksize = (sigma > 2.0f) ? 7 : 3;
            auto options = torch::nn::functional::AvgPool2dFuncOptions({ksize, ksize})
                                .stride({1, 1})
                                .padding({ksize / 2, ksize / 2})
                                .count_include_pad(false);
            sample = torch::nn::functional::avg_pool2d(sample.unsqueeze(0), options).squeeze(0);
        }

        // Zoom
        bool do_zoom = forced_mode ? (i >= 2 && i < 6) : (dist(g) < 0.5f);
        float area = forced_mode ? (i == 2 || i == 3 ? 0.25f : 0.5f) : zoom_area_dist(g);
        if (do_zoom) {
            float aspect = forced_mode ? 1.0f : aspect_dist(g);
            int h_crop = static_cast<int>(224 * std::sqrt(area / aspect));
            int w_crop = static_cast<int>(224 * std::sqrt(area * aspect));
            h_crop = std::clamp(h_crop, 16, 224);
            w_crop = std::clamp(w_crop, 16, 224);
            int y = std::uniform_int_distribution<int>(0, 224 - h_crop)(g);
            int x = std::uniform_int_distribution<int>(0, 224 - w_crop)(g);
            auto cropped = sample.slice(1, y, y + h_crop).slice(2, x, x + w_crop);
            if (cropped.size(0) > 0 && cropped.size(1) > 0) {
                auto interp_options = torch::nn::functional::InterpolateFuncOptions()
                                        .size(std::vector<int64_t>{224, 224})
                                        .mode(torch::kBilinear)
                                        .align_corners(false);
                sample = torch::nn::functional::interpolate(cropped.unsqueeze(0), interp_options).squeeze(0);
            }
        }

        // Low-Res
        bool do_lr = forced_mode ? (i >= 6 && i < 8) : (dist(g) < 0.2f);
        int lr_size = forced_mode ? (i == 6 || i == 7 ? 56 : 112) : lr_dist(g);
        if (do_lr) {
            auto interp_options_lr = torch::nn::functional::InterpolateFuncOptions()
                                    .size(std::vector<int64_t>{lr_size, lr_size})
                                    .mode(torch::kBilinear)
                                    .align_corners(false);
            torch::Tensor lr_img = torch::nn::functional::interpolate(sample.unsqueeze(0), interp_options_lr);
            auto interp_options_up = torch::nn::functional::InterpolateFuncOptions()
                                    .size(std::vector<int64_t>{224, 224})
                                    .mode(torch::kBilinear)
                                    .align_corners(false);
            sample = torch::nn::functional::interpolate(lr_img, interp_options_up).squeeze(0);
        }

        if (forced_mode && (i == 8 || i == 9)) {
             sample = torch::flip(sample, {2});
        }

        sample = torch::clamp(sample, 0.0f, 1.0f);
        std::cout << "DEBUG: augmented[i] shape: " << augmented[i].sizes() << " sample shape: " << sample.sizes() << "\n";
        augmented[i].copy_(sample);
    }
    return augmented.contiguous();
}