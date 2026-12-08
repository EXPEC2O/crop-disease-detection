// data_loader.h
#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

class DataLoader {
public:

    // Change to {N, H, W, C} if your data is NHWC.
    DataLoader(const std::string& x_path,
               const std::string& y_path,
               const std::vector<size_t>& x_shape,
               size_t batch_size)
        : x_shape_(x_shape), batch_size_(batch_size) {
        if (x_shape.size() != 4)
            throw std::runtime_error("x_shape must be {N, H, W, C}");
        num_samples_ = x_shape[0];
        sample_elems_ = x_shape[1] * x_shape[2] * x_shape[3];

        // Memory-map the entire x file; the OS pages in only the pages we touch.
        // This avoids the 3.1 GB allocation that loaded-everything caused.
        x_data_ = mmap_file(x_path, x_size_);
        y_data_ = read_file<int32_t>(y_path);

        if (x_size_ != num_samples_ * sample_elems_)
            throw std::runtime_error("train_x.u8 size mismatch");
        if (y_data_.size() != num_samples_)
            throw std::runtime_error("train_y.i32 size mismatch");

        order_.resize(num_samples_);
        std::iota(order_.begin(), order_.end(), 0);
        cursor_ = 0;
    }

    ~DataLoader() {
        if (x_data_ != nullptr) {
            munmap(x_data_, x_size_);
            x_data_ = nullptr;
        }
    }

    bool has_next() const { return cursor_ < num_samples_; }

    // Returns a batch as {x_batch, labels}
    // x_batch shape: {B, C, H, W} flattened into a vector
    struct Batch {
        std::vector<uint8_t> x;   // size B*H*W*C
        std::vector<int32_t> y;   // size B
        size_t batch_size;
        std::vector<size_t> x_shape; // {B, H, W, C}
    };

    Batch next() {
        size_t remaining = num_samples_ - cursor_;
        size_t b = std::min(batch_size_, remaining);

        Batch batch;
        batch.batch_size = b;
        batch.x_shape = {b, x_shape_[1], x_shape_[2], x_shape_[3]};
        batch.x.resize(b * sample_elems_);
        batch.y.resize(b);

        for (size_t i = 0; i < b; ++i) {
            size_t src = order_[cursor_ + i];
            std::copy(x_data_ + src * sample_elems_,
                      x_data_ + (src + 1) * sample_elems_,
                      batch.x.begin() + i * sample_elems_);
            batch.y[i] = y_data_[src];
        }

        cursor_ += b;
        return batch;
    }

    void reset() {
        cursor_ = 0;
        std::iota(order_.begin(), order_.end(), 0);
    }

    // Shuffle training samples using a deterministic seed and reset iteration.
    // order_ is reset to the identity permutation before shuffling, so the same
    // seed always yields the same ordering regardless of prior shuffles.
    void shuffle(size_t seed) {
        std::iota(order_.begin(), order_.end(), 0);
        std::mt19937 g(seed);
        std::shuffle(order_.begin(), order_.end(), g);
        cursor_ = 0;
    }

    size_t num_samples() const { return num_samples_; }
    const std::vector<size_t>& x_shape() const { return x_shape_; }
    const std::vector<int32_t>& get_y_data() const { return y_data_; }

private:
// Memory-map a file so the OS pages in only the accessed regions, avoiding
// the full 3.1 GB allocation of the read-everything loader.
static uint8_t* mmap_file(const std::string& path, size_t& out_size) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open " + path);
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        throw std::runtime_error("fstat failed for " + path);
    }
    size_t size = static_cast<size_t>(st.st_size);
    if (size == 0) {
        close(fd);
        throw std::runtime_error("Empty file: " + path);
    }
    uint8_t* data = static_cast<uint8_t*>(
        mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (data == MAP_FAILED) {
        throw std::runtime_error("mmap failed for " + path);
    }
    out_size = size;
    return data;
}

// Read a small file entirely into a vector (used for the tiny labels file).
template <typename T>
static std::vector<T> read_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot open " + path);
        std::streamsize bytes = f.tellg();
        if (bytes < 0 || bytes % sizeof(T) != 0)
            throw std::runtime_error("Bad file size for " + path);
        f.seekg(0);
        std::vector<T> buf(bytes / sizeof(T));
        if (!f.read(reinterpret_cast<char*>(buf.data()), bytes))
            throw std::runtime_error("Read failed for " + path);
        return buf;
    }

    std::vector<size_t> x_shape_;
    size_t batch_size_;
    size_t num_samples_;
    size_t sample_elems_;
    size_t cursor_;
    size_t x_size_;  // byte size of the mmap'd x file
    std::vector<size_t> order_;
    uint8_t* x_data_;  // mmap'd, released in destructor
    std::vector<int32_t> y_data_;
};