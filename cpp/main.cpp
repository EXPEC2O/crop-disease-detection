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
#include <vector>

namespace fs = std::filesystem;

struct EvalResult {
    double accuracy;
    double macro_recall;
    double val_loss;
};

static void dump_ppm(const std::string& path, torch::Tensor img) {
    auto sample = img.permute({1, 2, 0}).mul(255).clamp(0, 255).to(torch::kUInt8).contiguous();
    uint8_t* data = reinterpret_cast<uint8_t*>(sample.data_ptr());
    std::ofstream f(path, std::ios::binary);
    f << "P6\n224 224\n255\n";
    f.write(reinterpret_cast<char*>(data), 224 * 224 * 3);
}

static void save_checkpoint(const std::string& rel_path,
                            const torch::jit::script::Module& model,
                            torch::nn::Linear& head) {
    char cwd[4096];
    if (getcwd(cwd, sizeof(cwd)) == nullptr) return;
    std::string abs_path = std::string(cwd) + "/" + rel_path;
    while (abs_path.size() > 1 && abs_path.back() == '/') abs_path.pop_back();
    std::string dir = abs_path;
    size_t pos = dir.find_last_of("/\\");
    if (pos != std::string::npos) dir = dir.substr(0, pos);
    try {
        if (!fs::exists(dir)) fs::create_directories(dir);
    } catch (...) {}
    model.save(rel_path + ".backbone");
    torch::save(head, rel_path + ".head");
}

static std::vector<std::string> load_classes(const std::string& path) {
    std::vector<std::string> names;
    std::ifstream f(path);
    if (!f) return names;
    std::string line;
    while (std::getline(f, line)) if (!line.empty()) names.push_back(line);
    return names;
}

static EvalResult evaluate_model_full(torch::jit::script::Module& backbone,
                                       torch::nn::Linear& head,
                                       DataLoader& loader,
                                       const std::string& classes_path,
                                       const std::string& out_csv_prefix,
                                       size_t max_val_batches,
                                       const std::string& split_name) {
    std::vector<std::string> class_names = load_classes(classes_path);
    const int kNumClasses = (int)class_names.size();
    backbone.eval();
    head->eval();
    torch::NoGradGuard no_grad;
    
    std::vector<torch::Tensor> all_outputs, all_labels;
    size_t val_batches = 0, total_samples = 0;
    int val_correct = 0;
    double total_val_loss = 0.0;
    size_t val_limit = (max_val_batches > 0) ? max_val_batches : (size_t)-1;

    while (loader.has_next() && val_batches < val_limit) {
        auto batch = loader.next();
        size_t b_size = batch.batch_size;
        total_samples += b_size;
        auto input = normalize_tensor(to_tensor_unnormalized(batch));
        auto features = backbone.forward({input}).toTensor();
        auto output = head->forward(features);
        torch::Tensor labels = torch::from_blob(batch.y.data(), {static_cast<int64_t>(b_size)}, torch::kInt32).to(torch::kLong);
        
        total_val_loss += torch::nn::functional::cross_entropy(output, labels).item<double>() * b_size;
        auto predicted = output.argmax(1);
        val_correct += (predicted == labels).sum().item<int64_t>();
        
        all_outputs.push_back(output);
        all_labels.push_back(labels);
        val_batches++;
    }
    
    if (val_batches == 0) return {0.0, 0.0, 0.0};
    
    double accuracy = static_cast<double>(val_correct) / total_samples;
    double avg_val_loss = total_val_loss / total_samples;
    
    torch::Tensor full_outputs = torch::cat(all_outputs);
    torch::Tensor full_labels = torch::cat(all_labels);
    auto probs = torch::softmax(full_outputs, 1);
    auto predicted = probs.argmax(1);
    
    std::vector<std::vector<int>> conf(kNumClasses, std::vector<int>(kNumClasses, 0));
    for (int i = 0; i < total_samples; ++i) {
        int t = full_labels[i].item<int64_t>(), p = predicted[i].item<int64_t>();
        if (t >= 0 && t < kNumClasses && p >= 0 && p < kNumClasses) conf[t][p]++;
    }
    
    std::vector<double> precision(kNumClasses, 0.0), recall(kNumClasses, 0.0);
    std::vector<int> support(kNumClasses, 0);
    double recall_sum = 0.0;
    int recall_count = 0;
    
    for (int c = 0; c < kNumClasses; ++c) {
        int tp = conf[c][c], fp = 0, fn = 0;
        for (int t = 0; t < kNumClasses; ++t) { fp += conf[t][c]; fn += conf[c][t]; }
        fp -= tp; fn -= tp;
        support[c] = tp + fn;
        precision[c] = (tp + fp > 0) ? static_cast<double>(tp) / (tp + fp) : 0.0;
        recall[c] = (tp + fn > 0) ? static_cast<double>(tp) / (tp + fn) : 0.0;
        if (support[c] > 0) { recall_sum += recall[c]; recall_count++; }
    }
    double macro_recall = (recall_count > 0) ? recall_sum / recall_count : 0.0;
    
    std::cout << "\n=== Per-class evaluation (" << split_name << ") ===\n";
    std::cout << std::left << std::setw(24) << "class" << std::right << std::setw(10) << "precision" << std::setw(10) << "recall" << std::setw(8) << "support" << "\n";
    std::cout << std::string(56, '-') << "\n";
    for (int c = 0; c < kNumClasses; ++c) {
        std::cout << std::left << std::setw(24) << class_names[c] << std::right << std::setw(10) << std::fixed << std::setprecision(4) << precision[c] << std::setw(10) << recall[c] << std::setw(8) << support[c] << "\n";
    }
    std::cout << std::string(56, '-') << "\noverall accuracy: " << accuracy << " macro recall: " << macro_recall << " val loss: " << avg_val_loss << "\n";
    
    std::ofstream conf_csv(out_csv_prefix + "/confusion_" + split_name + ".csv");
    if (conf_csv.is_open()) {
        conf_csv << "true\\predicted";
        for (int c = 0; c < kNumClasses; ++c) conf_csv << "," << class_names[c];
        conf_csv << "\n";
        for (int t = 0; t < kNumClasses; ++t) {
            conf_csv << class_names[t];
            for (int p = 0; p < kNumClasses; ++p) conf_csv << "," << conf[t][p];
            conf_csv << "\n";
        }
    }

    std::ofstream pred_csv(out_csv_prefix + "/preds_" + split_name + ".csv");
    if (pred_csv.is_open()) {
        pred_csv << "idx,true,pred,confidence\n";
        for (int i = 0; i < total_samples; ++i) {
            int t = full_labels[i].item<int64_t>();
            int p = predicted[i].item<int64_t>();
            double conf_val = probs[i][p].item<double>();
            pred_csv << i << "," << t << "," << p << "," << std::fixed << std::setprecision(6) << conf_val << "\n";
        }
    }
    
    return {accuracy, macro_recall, avg_val_loss};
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

    const char* env_data = std::getenv("DATA_DIR");
    std::string data_dir = env_data ? env_data : std::string(std::getenv("HOME")) + "/crop-cache/v2/ready";

    std::cout << "DEBUG: data_dir = " << data_dir << "\n";    const char* env_model = std::getenv("MODEL_DIR");
    std::string model_dir = env_model ? env_model : std::string(std::getenv("HOME")) + "/crop-cache/model_v2_run1";

    if (eval_mode) {
        if (eval_checkpoint.empty()) return 1;
        torch::jit::script::Module backbone;
        torch::nn::Linear head(1280, 0); 
        try { 
            backbone = torch::jit::load(eval_checkpoint + ".backbone"); 
            std::string head_path = eval_checkpoint + ".head";
            torch::load(head, head_path);
        } catch (...) { return 1; }
        backbone.eval();
        head->eval();
        const std::string split = (eval_split == "test") ? "test" : "val";
        std::string x_path = data_dir + "/" + split + "_x.u8";
        std::string y_path = data_dir + "/" + split + "_y.i32";
        
        uintmax_t num_samples = fs::file_size(y_path) / sizeof(int32_t);
        if (fs::file_size(x_path) != num_samples * 224 * 224 * 3) {
            std::cerr << "Error: size mismatch in " << x_path << " (expected " << num_samples * 224 * 224 * 3 << " bytes)" << std::endl;
            return 1;
        }
        DataLoader loader(x_path, y_path, {num_samples, 224, 224, 3}, 32);
        evaluate_model_full(backbone, head, loader, data_dir + "/classes.txt", model_dir, 0, split);
        return 0;
    }

    const size_t BATCH_SIZE = 32, H = 224, W = 224, C = 3;
    const size_t kSeed = 42;

    int epochs = 10;
    const char* env_epochs = std::getenv("EPOCHS");
    if (env_epochs) epochs = std::stoi(env_epochs);
    double lr = 3e-4;
    const char* env_lr = std::getenv("LR");
    if (env_lr) lr = std::stod(env_lr);
    double label_smoothing = 0.1;
    const char* env_ls = std::getenv("LABEL_SMOOTHING");
    if (env_ls) label_smoothing = std::stod(env_ls);
    int start_epoch = 0;
    const char* env_start = std::getenv("START_EPOCH");
    if (env_start) start_epoch = std::stoi(env_start);
    std::string resume_from = "";
    const char* env_resume = std::getenv("RESUME_FROM");
    if (env_resume) resume_from = env_resume;

    bool augment = true;
    const char* env_aug = std::getenv("AUGMENT");
    if (env_aug) augment = std::stoul(env_aug) != 0;
    bool dump_aug = false;
    const char* env_dump = std::getenv("DUMP_AUG");
    if (env_dump) dump_aug = std::stoul(env_dump) != 0;

    std::cout << "EPOCHS: " << epochs << " LR: " << lr << " LABEL_SMOOTHING: " << label_smoothing << " START_EPOCH: " << start_epoch << " AUGMENT: " << augment << " DUMP_AUG: " << dump_aug << "\n";
    if (!resume_from.empty()) std::cout << "RESUME_FROM: " << resume_from << "\n";

    std::string train_x = data_dir + "/train_x.u8";
    std::string train_y = data_dir + "/train_y.i32";
    std::string val_x = data_dir + "/val_x.u8";
    std::string val_y = data_dir + "/val_y.i32";

    uintmax_t train_num_samples = fs::file_size(train_y) / sizeof(int32_t);
    uintmax_t val_num_samples = fs::file_size(val_y) / sizeof(int32_t);

    DataLoader train_loader(train_x, train_y, {train_num_samples, H, W, C}, BATCH_SIZE);
    DataLoader val_loader(val_x, val_y, {val_num_samples, H, W, C}, BATCH_SIZE);

    std::vector<std::string> class_names = load_classes(data_dir + "/classes.txt");
    const int kNumClasses = (int)class_names.size();
    if (kNumClasses == 0) return 1;

    torch::jit::script::Module backbone;
    try { backbone = torch::jit::load(model_dir + "/mobilenetv2_init.pt"); } catch (...) { return 1; }
    
    torch::nn::Linear head(1280, kNumClasses);
    
    std::vector<torch::Tensor> params;
    params.push_back(head->weight);
    params.push_back(head->bias);
    torch::optim::Adam optimizer(params, torch::optim::AdamOptions(lr));

    std::cout << "Class weight table:\n";
    std::vector<int> counts(kNumClasses, 0);
    std::ifstream y_train_f(train_y, std::ios::binary);
    int label_val;
    while (y_train_f.read(reinterpret_cast<char*>(&label_val), sizeof(int))) {
        if (label_val >= 0 && label_val < kNumClasses) counts[label_val]++;
    }
    y_train_f.close();
    std::vector<double> raw_weights(kNumClasses);
    double weight_sum = 0;
    for (int i = 0; i < kNumClasses; ++i) {
        raw_weights[i] = (counts[i] > 0) ? 1.0 / std::sqrt(counts[i]) : 1.0;
        weight_sum += raw_weights[i];
    }
    double mean_w = weight_sum / kNumClasses;
    std::vector<double> final_weights(kNumClasses);
    for (int i = 0; i < kNumClasses; ++i) {
        final_weights[i] = std::min(5.0, raw_weights[i] / mean_w);
    }
    for (int i = 0; i < kNumClasses; ++i) {
        std::cout << std::left << std::setw(24) << class_names[i] << " : " << final_weights[i] << "\n";
    }
    torch::Tensor weights_tensor = torch::tensor(final_weights, torch::kFloat32);

    size_t max_train_batches = 0;
    const char* env_train = std::getenv("MAX_TRAIN_BATCHES");
    if (env_train) max_train_batches = std::stoul(env_train);
    size_t max_val_batches = 0;
    const char* env_val = std::getenv("MAX_VAL_BATCHES");
    if (env_val) max_val_batches = std::stoul(env_val);
    bool skip_warmup = false;
    const char* env_skip = std::getenv("SKIP_WARMUP");
    if (env_skip) skip_warmup = std::stoul(env_skip) != 0;

    if (!skip_warmup) {
        for (int i = 0; i < 100; ++i) {
            auto batch = train_loader.next();
            backbone.forward({normalize_tensor(to_tensor_unnormalized(batch))}).toTensor();
        }
    }

    double best_macro_recall = -1.0;
    for (int epoch = start_epoch; epoch < epochs; ++epoch) {
        double lr_val = lr * 0.5 * (1.0 + std::cos(std::numbers::pi * epoch / epochs));
        if (lr_val < 1e-5) lr_val = 1e-5;
        
        for (auto& param_group : optimizer.param_groups()) {
            static_cast<torch::optim::AdamOptions&>(param_group.options()).lr(lr_val);
        }
        
        std::cout << "epoch " << epoch << " LR: " << lr_val << " augmentation: " << (augment ? "on" : "off") << "\n";
        
        train_loader.shuffle(kSeed + epoch);
        auto t_epoch = std::chrono::high_resolution_clock::now();

        int batch_count = 0;
        double epoch_loss_sum = 0.0;
        while (train_loader.has_next()) {
            if (max_train_batches > 0 && batch_count >= max_train_batches) break;
            auto batch = train_loader.next();
            if (batch.batch_size < BATCH_SIZE) break;
            
            auto input = to_tensor_unnormalized(batch);
            if (augment) input = augment_tensor(input, kSeed + epoch + batch_count, dump_aug);
            auto normalized = normalize_tensor(input);
            
            if (dump_aug && batch_count == 0 && epoch == 0) {
                for (int i = 0; i < 10 && i < BATCH_SIZE; ++i) {
                    auto unaug_sample = to_tensor_unnormalized(batch);
                    auto unaug_sample_i = unaug_sample[i];
                    dump_ppm("/tmp/aug3/unaug_" + std::to_string(i) + ".ppm", unaug_sample_i);
                    auto aug_sample_i = augment_tensor(unaug_sample[i].unsqueeze(0), kSeed + epoch + batch_count, true);
                    dump_ppm("/tmp/aug3/aug_" + std::to_string(i) + ".ppm", aug_sample_i[0]);
                }
                std::cout << "Dumped samples to /tmp/aug3/\n";
                return 0;
            }

            auto features = backbone.forward({normalized}).toTensor();
            auto output = head->forward(features);
            torch::Tensor labels = torch::from_blob(batch.y.data(), {static_cast<int64_t>(batch.y.size())}, torch::kInt32).to(torch::kLong);
            
            optimizer.zero_grad();
            torch::Tensor loss = torch::nn::functional::cross_entropy(output, labels, torch::nn::functional::CrossEntropyFuncOptions().weight(weights_tensor));
            loss.backward();
            optimizer.step();
            epoch_loss_sum += loss.item<float>();
            
            if (batch_count % 50 == 0) {
                std::cout << "batch " << batch_count << " running avg train loss: " << std::fixed << std::setprecision(4) << epoch_loss_sum / (batch_count + 1) << "\n";
                std::cout << std::flush;
            }
            batch_count++;
        }
        
        double train_loss = epoch_loss_sum / batch_count;
        auto t_epoch_end = std::chrono::high_resolution_clock::now();
        double epoch_seconds = std::chrono::duration<double> (t_epoch_end - t_epoch).count();

        val_loader.reset();
        EvalResult res = evaluate_model_full(backbone, head, val_loader, data_dir + "/classes.txt", model_dir, max_val_batches, "validation");
        
        std::cout << "epoch " << epoch << " train loss: " << train_loss << " val acc: " << res.accuracy << " macro recall: " << res.macro_recall << " time: " << epoch_seconds << " s\n";
        
        if (std::isnan(res.val_loss)) {
            std::cerr << "Abort: val loss is nan\n";
            return 1;
        }
        if (epoch >= 3 && res.macro_recall < 0.05) {
            std::cerr << "Abort: macro recall < 0.05 after epoch 3\n";
            return 1;
        }
        
        save_checkpoint(model_dir + "/ckpt_epoch" + std::to_string(epoch + 1), backbone, head);
        if (res.macro_recall > best_macro_recall) {
            best_macro_recall = res.macro_recall;
            save_checkpoint(model_dir + "/best", backbone, head);
        }
    }
    return 0;
}