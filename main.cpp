/**
 * onnx_bench.cpp
 * Fast batch inference benchmark for FlatModel ONNX export.
 *
 * Build (Linux, ONNX Runtime installed to /opt/onnxruntime):
 *   g++ -O3 -march=native -std=c++17 onnx_bench.cpp \
 *       -I/opt/onnxruntime/include \
 *       -L/opt/onnxruntime/lib -lonnxruntime \
 *       -Wl,-rpath,/opt/onnxruntime/lib \
 *       -o onnx_bench
 *
 * Run:
 *   ./onnx_bench flat_model.onnx [batch_size] [num_runs] [num_threads]
 *
 * Model I/O (as exported from FlatModel):
 *   Input  "hand_weights"  : float32 [B, 169, 8]
 *   Input  "player_count"  : float32 [B, 1]
 *   Output "output"        : float32 [B, 169, 2]
 */

#include <onnxruntime/cpu_provider_factory.h>
#include <onnxruntime/onnxruntime_cxx_api.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

// ─── helpers ────────────────────────────────────────────────────────────────

using Clock = std::chrono::high_resolution_clock;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               Clock::now().time_since_epoch())
        .count();
}

static void print_stats(const std::vector<double>& times_ms, int64_t batch) {
    std::vector<double> s = times_ms;
    std::sort(s.begin(), s.end());
    double sum  = std::accumulate(s.begin(), s.end(), 0.0);
    double mean = sum / s.size();
    double p50  = s[s.size() * 50 / 100];
    double p95  = s[s.size() * 95 / 100];
    double p99  = s[s.size() * 99 / 100];
    double tput = 1000.0 * batch / mean;

    std::cout << "\n─── Inference Stats (" << s.size() << " runs, "
              << "batch=" << batch << ") ───\n"
              << "  Mean      : " << mean        << " ms\n"
              << "  p50       : " << p50         << " ms\n"
              << "  p95       : " << p95         << " ms\n"
              << "  p99       : " << p99         << " ms\n"
              << "  Min       : " << s.front()   << " ms\n"
              << "  Max       : " << s.back()    << " ms\n"
              << "  Throughput: " << tput        << " samples/s\n\n";
}

// ─── main ────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    // ── args ──────────────────────────────────────────────────────────────
    const std::string model_path  = argc > 1 ? argv[1] : "model.onnx";
    const int64_t     batch_size  = argc > 2 ? std::stoll(argv[2]) : 20480;
    const int         num_runs    = argc > 3 ? std::stoi(argv[3])  : 20;
    const int         num_threads = argc > 4 ? std::stoi(argv[4])  : std::thread::hardware_concurrency();
    const int         warmup_runs = 20;

    std::cout << "Model      : " << model_path  << "\n"
              << "Batch size : " << batch_size  << "\n"
              << "Runs       : " << num_runs    << "\n"
              << "Threads    : " << num_threads << "\n";

    // ── ORT environment & session ─────────────────────────────────────────
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "onnx_bench");

    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(num_threads);
    opts.SetInterOpNumThreads(num_threads);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.EnableMemPattern();
    opts.EnableCpuMemArena();

    Ort::Session session(env, model_path.c_str(), opts);

    // ── inspect model I/O ─────────────────────────────────────────────────
    Ort::AllocatorWithDefaultOptions allocator;
    const size_t num_inputs  = session.GetInputCount();
    const size_t num_outputs = session.GetOutputCount();

    std::vector<std::string> input_names_str, output_names_str;
    std::vector<const char*> input_names,     output_names;

    for (size_t i = 0; i < num_inputs; ++i) {
        auto name = session.GetInputNameAllocated(i, allocator);
        input_names_str.emplace_back(name.get());
    }
    for (size_t i = 0; i < num_outputs; ++i) {
        auto name = session.GetOutputNameAllocated(i, allocator);
        output_names_str.emplace_back(name.get());
    }
    for (auto& n : input_names_str)  input_names.push_back(n.c_str());
    for (auto& n : output_names_str) output_names.push_back(n.c_str());

    std::cout << "Inputs  : ";
    for (auto& n : input_names_str)  std::cout << n << "  ";
    std::cout << "\nOutputs : ";
    for (auto& n : output_names_str) std::cout << n << "  ";
    std::cout << "\n";

    // ── allocate all buffers once, never touched again ────────────────────
    const int64_t H = 169, F = 8;
    const size_t hw_elems  = static_cast<size_t>(batch_size * H * F); // [B,169,8]
    const size_t pc_elems  = static_cast<size_t>(batch_size);         // [B,1]
    const size_t out_elems = static_cast<size_t>(batch_size * H * 2); // [B,169,2]

    std::vector<float> hw_buf(hw_elems);
    std::vector<float> pc_buf(pc_elems);
    std::vector<float> out_buf(out_elems); // pre-allocated output — ORT writes directly here

    // Fill inputs with random data once
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (auto& v : hw_buf) v = dist(rng);
    for (int64_t b = 0; b < batch_size; ++b)
        pc_buf[b] = static_cast<float>(rng() % 9 + 2); // 2..10 players

    // ── ORT memory info (CPU arena) ───────────────────────────────────────
    auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // ── tensor shapes ─────────────────────────────────────────────────────
    std::array<int64_t, 3> hw_shape  = {batch_size, H, F};
    std::array<int64_t, 2> pc_shape  = {batch_size, 1};
    std::array<int64_t, 3> out_shape = {batch_size, H, 2};

    // ── build tensors as zero-copy views into our buffers ─────────────────
    // Created once outside the loop — no heap allocation in the hot path.
    Ort::Value hw_tensor = Ort::Value::CreateTensor<float>(
        mem_info, hw_buf.data(), hw_elems, hw_shape.data(), hw_shape.size());

    Ort::Value pc_tensor = Ort::Value::CreateTensor<float>(
        mem_info, pc_buf.data(), pc_elems, pc_shape.data(), pc_shape.size());

    Ort::Value out_tensor = Ort::Value::CreateTensor<float>(
        mem_info, out_buf.data(), out_elems, out_shape.data(), out_shape.size());

    // ── IOBinding — bind inputs/output once, reuse every run ──────────────
    // Eliminates ORT's internal data-movement and output malloc on every
    // Run() call. The session reads/writes directly into our flat buffers.
    Ort::IoBinding binding(session);
    binding.BindInput(input_names_str[0].c_str(), hw_tensor);    // "hand_weights"
    binding.BindInput(input_names_str[1].c_str(), pc_tensor);    // "player_count"
    binding.BindOutput(output_names_str[0].c_str(), out_tensor); // "output"

    // ── spot-check output shape ───────────────────────────────────────────
    {
        auto info  = out_tensor.GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        std::cout << "Output shape: [";
        for (size_t d = 0; d < shape.size(); ++d)
            std::cout << shape[d] << (d + 1 < shape.size() ? ", " : "");
        std::cout << "]\n";
        assert(shape[0] == batch_size);
        assert(shape[1] == 169);
        assert(shape[2] == 2);
    }

    Ort::RunOptions run_opts{nullptr};

    // ── warmup ────────────────────────────────────────────────────────────
    std::cout << "Warming up (" << warmup_runs << " runs)…\n";
    for (int i = 0; i < warmup_runs; ++i) {
        session.Run(run_opts, binding);
        binding.SynchronizeOutputs(); // no-op on CPU; needed for GPU parity
    }

    // ── benchmark loop ────────────────────────────────────────────────────
    // Hot path: one Run() call, zero allocations, zero copies.
    std::cout << "Benchmarking (" << num_runs << " runs)…\n";
    std::vector<double> times;
    times.reserve(num_runs);

    for (int i = 0; i < num_runs; ++i) {
        const double t0 = now_ms();
        session.Run(run_opts, binding);
        binding.SynchronizeOutputs();
        times.push_back(now_ms() - t0);
    }

    print_stats(times, batch_size);

    // Results are in out_buf — access directly, no copy needed:
    //   float win_prob = out_buf[sample * 169 * 2 + hand * 2 + 0];
    //   float tie_prob = out_buf[sample * 169 * 2 + hand * 2 + 1];

    return 0;
}