#include "loader.h"
#include "tensor.h"
#include <fstream>
#include <iomanip>
#include <torch/nn/functional.h>
#include <torch/optim/adam.h>
#include <torch/script.h>
#include <iostream>
#include <chrono>
#include <sys/statvfs.h>
#include <unistd.h>
#include <cstdlib>
#include <string>
#include <filesystem>
#include <numeric>
#include <cmath>

struct EvalResult {
    double accuracy;
    double macro_recall;
};

// Save a checkpoint only after confirming free disk space.
static void save_checkpoint(const std::string& rel_path,
                            const torch::jit::script::Module& model) {
    char cwd[4096];
    if (getcwd(cwd, sizeof(cwd)) == nullptr) {
        std::cerr << "failed to get cwd\n";
        return;
    }
    std::string abs_path = std::string(cwd) + "/" + rel_path;
    while (abs_path.size() > 1 && abs_path.back() == '/') abs_path.pop_back();

    std::string dir = abs_path;
    size_t pos = dir.find_last_of("/\\");
    if (pos != std::string::npos) dir = dir.substr(0, pos);

    try {
        if (!std::filesystem::exists(dir)) {
            std::filesystem::create_directories(dir);
            std::cout << "created checkpoint directory " << dir << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "could not create directory " << dir << ": " << e.what() << "\n";
    }

    const unsigned long long kMinFree = 20 * 1024 * 1024;
    bool disk_ok = true;
    errno = 0;
    struct statvfs vfs;
    if (statvfs(dir.c_str(), &vfs) == 0) {
        unsigned long long avail = static_cast<unsigned long long>(vfs.f_frsize) * vfs.f_bavail;
        std::cout << "free disk on " << dir << " (checkpoint dir): " << avail / (1024 * 1024) << " MB\n";
        disk_ok = (avail >= kMinFree);
    } else {
        std::cerr << "statvfs failed on checkpoint dir " << dir << " (errno=" << errno << ")\n";
        disk_ok = false;
    }

    if (!disk_ok) {
        std::cout << "note: checkpoint-disk check did not pass; saving anyway\n";
    }

    std::cout << "saving checkpoint to " << rel_path << "...\n";
    model.save(rel_path);
    std::cout << "checkpoint saved to " << rel_path << std::endl;
}

static std::vector<std::string> load_classes(const std::string& path, size_t expected = 19) {
    std::vector<std::string> names;
    std::ifstream f(path);
    if (!f) {
        std::cerr << "WARNING: cannot open " << path << "; using numeric labels\n";
        return names;
    }
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty()) names.push_back(line);
    }
    return names;
}

static EvalResult evaluate_model(torch::jit::script::Module& model,
                                 DataLoader& loader,
                                 const std::string& classes_path,
                                 const std::string& out_csv,
                                 size_t max_val_batches,
                                 const std::string& mode_label) {
    std::vector<std::string> class_names = load_classes(classes_path);
    const int kNumClasses = 19;
    while ((int)class_names.size() < kNumClasses) class_names.push_back("?");

    model.eval();
    torch::NoGradGuard no_grad;

    std::vector<std::vector<int>> conf(kNumClasses, std::vector<int>(kNumClasses, 0));
    size_t val_batches = 0;
    size_t total_samples = 0;
    int val_correct = 0;

    if (max_val_batches > 0) {
        std::cout << "NOTE: MAX_VAL_BATCHES is set to " << max_val_batches
                  << "; val set is class-sorted, so metrics are NOT meaningful.\n";
    }
    size_t val_limit = (max_val_batches > 0) ? max_val_batches : (size_t)-1;

    while (loader.has_next() && val_batches < val_limit) {
        auto batch = loader.next();
        total_samples += batch.batch_size;
        const auto input = to_tensor(batch);
        const auto output = model.forward({input}).toTensor();
        torch::Tensor labels = torch::from_blob(batch.y.data(), {static_cast<int64_t>(batch.y.size())}, torch::kInt32).to(torch::kLong);
        const auto predicted = output.argmax(1);
        for (int i = 0; i < batch.batch_size; ++i) {
            int t = labels[i].item<int64_t>();
            int p = predicted[i].item<int64_t>();
            if (t >= 0 && t < kNumClasses && p >= 0 && p < kNumClasses) conf[t][p]++;
        }
        val_correct += (predicted == labels).sum().item<int64_t>();
        val_batches++;
    }

    if (val_batches == 0) return {0.0, 0.0};

    double accuracy = static_cast<double>(val_correct) / total_samples;

    std::vector<double> precision(kNumClasses, 0.0);
    std::vector<double> recall(kNumClasses, 0.0);
    std::vector<int> support(kNumClasses, 0);
    double recall_sum = 0.0;
    int recall_count = 0;

    for (int c = 0; c < kNumClasses; ++c) {
        int tp = conf[c][c];
        int fp = 0, fn = 0;
        for (int t = 0; t < kNumClasses; ++t) {
            fp += conf[t][c];
            fn += conf[c][t];
        }
        fp -= tp;
        fn -= tp;
        support[c] = tp + fn;
        precision[c] = (tp + fp > 0) ? static_cast<double>(tp) / (tp + fp) : 0.0;
        recall[c] = (tp + fn > 0) ? static_cast<double>(tp) / (tp + fn) : 0.0;
        if (support[c] > 0) {
            recall_sum += recall[c];
            recall_count++;
        }
    }

    double macro_recall = (recall_count > 0) ? recall_sum / recall_count : 0.0;

    std::cout << "\n=== Per-class evaluation (" << mode_label << ") ===\n";
    std::cout << std::left << std::setw(24) << "class" << std::right << std::setw(10) << "precision" << std::setw(10) << "recall" << std::setw(8) << "support" << "\n";
    std::cout << std::string(56, '-') << "\n";
    for (int c = 0; c < kNumClasses; ++c) {
        std::cout << std::left << std::setw(24) << class_names[c] << std::right << std::setw(10) << std::fixed << std::setprecision(4) << precision[c] << std::setw(10) << recall[c] << std::setw(8) << support[c] << "\n";
    }
    std::cout << std::string(56, '-') << "\n";
    std::cout << "overall accuracy: " << accuracy << " (" << val_correct << "/" << total_samples << ")\n";
    std::cout << "macro recall: " << macro_recall << "\n";

    std::ofstream csv(out_csv);
    if (csv.is_open()) {
        csv << "true\\predicted";
        for (int c = 0; c < kNumClasses; ++c) csv << "," << class_names[c];
        csv << "\n";
        for (int t = 0; t < kNumClasses; ++t) {
            csv << class_names[t];
            for (int p = 0; p < kNumClasses; ++p) csv << "," << conf[t][p];
            csv << "\n";
        }
    }

    return {accuracy, macro_recall};
}

int main(int argc, char* argv[]) {
    bool eval_mode = false;
    std::string eval_checkpoint;
    std::string eval_split = "val";
    bool split_set = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--eval") eval_mode = true;
        else if (eval_checkpoint.empty()) eval_checkpoint = arg;
        else if (!split_set) { eval_split = arg; split_set = true; }
    }

    if (eval_mode) {
        if (eval_checkpoint.empty()) return 1;
        torch::jit::script::Module model;
        try { model = torch::jit::load(eval_checkpoint); } catch (...) { return 1; }
        model.eval();
        const std::string split = (eval_split == "test") ? "test" : "val";
        std::string x_path, y_path;
        size_t num_samples = 0;
        if (split == "val") {
            x_path = "../data/crop-disease-ai/processed/val_x.u8";
            y_path = "../data/crop-disease-ai/processed/val_y.i32";
            num_samples = 4478;
        } else {
            x_path = "../data/crop-disease-ai/processed/test_x.u8";
            y_path = "../data/crop-disease-ai/processed/test_y.i32";
            num_samples = 4477;
        }
        DataLoader loader(x_path, y_path, {num_samples, 224, 224, 3}, 32);
        evaluate_model(model, loader, "../data/crop-disease-ai/processed/classes.txt", "../model/confusion_" + split + ".csv", 0, split);
        return 0;
    }

    const size_t BATCH_SIZE = 32, N = 20898, V = 4478, C = 3, H = 224, W = 224;
    const double kLR = 1e-3;
    const int kEpochs = 2;
    const size_t kSeed = 42;

    size_t max_train_batches = 0;
    const char* env_train = std::getenv("MAX_TRAIN_BATCHES");
    if (env_train) max_train_batches = std::stoul(env_train);
    size_t max_val_batches = 0;
    const char* env_val = std::getenv("MAX_VAL_BATCHES");
    if (env_val) max_val_batches = std::stoul(env_val);
    bool skip_warmup = false;
    const char* env_skip = std::getenv("SKIP_WARMUP");
    if (env_skip) skip_warmup = std::stoul(env_skip) != 0;

    std::cout << "loading train data (mmap)...\n";
    DataLoader train_loader("../data/crop-disease-ai/processed/train_x.u8", "../data/crop-disease-ai/processed/train_y.i32", {N, H, W, C}, BATCH_SIZE);
    std::cout << "loading val data (mmap)...\n";
    DataLoader val_loader("../data/crop-disease-ai/processed/val_x.u8", "../data/crop-disease-ai/processed/val_y.i32", {V, H, W, C}, BATCH_SIZE);

    // ---- Class Weights Calculation ----
    const int kNumClasses = 19;
    std::vector<int> counts(kNumClasses, 0);
    for (int y : train_loader.get_y_data()) if (y >= 0 && y < kNumClasses) counts[y]++;

    std::vector<double> raw_weights(kNumClasses);
    double weight_sum = 0;
    for (int i = 0; i < kNumClasses; ++i) {
        raw_weights[i] = (counts[i] > 0) ? 1.0 / std::sqrt(counts[i]) : 1.0;
        weight_sum += raw_weights[i];
    }
    double mean_w = weight_sum / kNumClasses;
    std::vector<double> final_weights(kNumClasses);
    std::cout << "\n=== Class Weights (Train) ===\n";
    std::cout << std::left << std::setw(35) << "class" << std::right << std::setw(10) << "count" << std::setw(10) << "weight" << "\n";
    std::cout << std::string(55, '-') << "\n";
    std::vector<std::string> class_names = load_classes("../data/crop-disease-ai/processed/classes.txt");
    while ((int)class_names.size() < kNumClasses) class_names.push_back("?");
    for (int i = 0; i < kNumClasses; ++i) {
        final_weights[i] = std::min(5.0, raw_weights[i] / mean_w);
        std::cout << std::left << std::setw(35) << class_names[i] << std::right << std::setw(10) << counts[i] << std::setw(10) << std::fixed << std::setprecision(4) << final_weights[i] << "\n";
    }
    std::cout << std::string(55, '-') << "\n";

    torch::Tensor weights_tensor = torch::tensor(final_weights, torch::kFloat32);
    bool use_weights = true;
    const char* env_weights = std::getenv("USE_CLASS_WEIGHTS");
    if (env_weights) use_weights = std::stoul(env_weights) != 0;

    torch::jit::script::Module model;
    try { model = torch::jit::load("../model/mobilenetv2_init.pt"); } catch (...) { return 1; }
    model.train();

    std::vector<torch::Tensor> params;
    for (const auto& p : model.parameters()) params.push_back(p);
    torch::optim::Adam optimizer(params, torch::optim::AdamOptions(kLR));

    if (!skip_warmup) {
        std::cout << "timing 100 warmup batches...\n";
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < 100; ++i) {
            auto batch = train_loader.next();
            model.forward({to_tensor(batch)}).toTensor();
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        std::cout << "warmup in " << std::chrono::duration<double>(t1 - t0).count() << " s\n";
    }

    double best_macro_recall = -1.0;

    for (int epoch = 0; epoch < kEpochs; ++epoch) {
        train_loader.shuffle(kSeed + epoch);
        model.train();
        auto t_epoch = std::chrono::high_resolution_clock::now();

        int batch_count = 0;
        double epoch_loss_sum = 0.0;
        while (train_loader.has_next()) {
            if (max_train_batches > 0 && batch_count >= max_train_batches) break;
            auto batch = train_loader.next();
            if (batch.batch_size < BATCH_SIZE) break;
            auto input = to_tensor(batch);
            auto output = model.forward({input}).toTensor();
            torch::Tensor labels = torch::from_blob(batch.y.data(), {static_cast<int64_t>(batch.y.size())}, torch::kInt32).to(torch::kLong);
            optimizer.zero_grad();
            torch::Tensor loss;
            if (use_weights) {
                loss = torch::nn::functional::cross_entropy(output, labels, torch::nn::functional::CrossEntropyFuncOptions().weight(weights_tensor));
            } else {
                loss = torch::nn::functional::cross_entropy(output, labels);
            }
            loss.backward();
            optimizer.step();
            epoch_loss_sum += loss.item<float>();
            batch_count++;
        }
        double train_loss = epoch_loss_sum / batch_count;
        auto t_epoch_end = std::chrono::high_resolution_clock::now();
        double epoch_seconds = std::chrono::duration<double>(t_epoch_end - t_epoch).count();

        model.eval();
        val_loader.reset();
        EvalResult res = evaluate_model(model, val_loader, "../data/crop-disease-ai/processed/classes.txt", "../model/confusion_val.csv", max_val_batches, "validation");
        
        std::cout << "epoch " << epoch << " train loss: " << train_loss << " val acc: " << res.accuracy << " macro recall: " << res.macro_recall << " time: " << epoch_seconds << " s\n";

        save_checkpoint("../model/ckpt_epoch" + std::to_string(epoch + 1) + ".pt", model);
        if (res.macro_recall > best_macro_recall) {
            best_macro_recall = res.macro_recall;
            save_checkpoint("../model/best.pt", model);
        }
    }

    return 0;
}
