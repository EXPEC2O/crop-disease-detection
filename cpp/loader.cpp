// main.cpp
#include "loader.h"
#include <iostream>

int main() {
    // Adjust these to match your actual data:
    // e.g. MNIST:      N=60000, C=1, H=28, W=28
    // e.g. CIFAR-10:   N=50000, C=3, H=32, W=32

    std::ifstream f("../data/crop-disease-ai/processed/train_y.i32",
                    std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open train_y.i32");
    const size_t N = static_cast<size_t>(f.tellg() / sizeof(int32_t));
    const size_t C = 3, H = 224, W = 224;
    const size_t batch_size = 32;

    DataLoader loader("../data/crop-disease-ai/processed/train_x.u8", "../data/crop-disease-ai/processed/train_y.i32",
                      std::vector<size_t>{N, H, W, C}, batch_size);

    std::cout << "Total samples: " << loader.num_samples() << "\n";
    std::cout << "Sample shape:  {" << N << ", " << H << ", " << W << ", " << C << "}\n\n";

    auto batch = loader.next();

    std::cout << "Batch x shape: {";
    for (size_t i = 0; i < batch.x_shape.size(); ++i) {
        std::cout << batch.x_shape[i];
        if (i + 1 < batch.x_shape.size()) std::cout << ", ";
    }
    std::cout << "}\n";
    std::cout << "Batch x dtype: uint8\n";
    std::cout << "Batch x bytes: " << batch.x.size() << "\n";
    std::cout << "Batch y dtype: int32\n";
    std::cout << "Batch y shape: {" << batch.y.size() << "}\n";

    std::cout << "Labels: ";
    for (auto l : batch.y) std::cout << l << " ";
    std::cout << "\n";

    // Two independent passes of shuffle(42); order_ is reset to identity before
    // each shuffle, so both passes must produce the exact same permutation.
    loader.shuffle(42);
    auto batch_a = loader.next();
    std::cout << "Shuffle(42) pass 1: ";
    for (auto l : batch_a.y) std::cout << l << " ";
    std::cout << "\n";

    loader.shuffle(42);
    auto batch_b = loader.next();
    std::cout << "Shuffle(42) pass 2: ";
    for (auto l : batch_b.y) std::cout << l << " ";
    std::cout << "\n";

    bool reproducible = batch_a.y == batch_b.y;
    std::cout << "shuffle(42) reproducible: " << (reproducible ? "yes" : "no") << "\n";

    return 0;
}