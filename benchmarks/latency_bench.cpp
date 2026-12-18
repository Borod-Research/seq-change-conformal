#include <borod/seq_change_conformal.hpp>
#include <benchmark/benchmark.h>

#include <random>
#include <vector>

namespace {

std::vector<double> GenerateStream(std::size_t n) {
    std::mt19937_64 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<double> data(n);
    for (auto& x : data) {
        x = dist(rng);
    }
    return data;
}

static void BM_BoundedECusum_Update(benchmark::State& state) {
    const auto stream = GenerateStream(65536);
    borod::BoundedECusum detector(0.5, 0.01);
    std::size_t idx = 0;

    for (auto _ : state) {
        bool alarm = detector.update(stream[idx & 65535]);
        benchmark::DoNotOptimize(alarm);
        ++idx;
    }
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_BoundedECusum_Update);

template <std::size_t WindowSize>
static void BM_AdaptiveConformal_Step(benchmark::State& state) {
    const auto stream = GenerateStream(65536);
    borod::AdaptiveConformalPredictor<WindowSize> aci(0.05, 0.01);
    std::size_t idx = 0;

    // Warmup circular buffer to full capacity
    for (std::size_t i = 0; i < WindowSize; ++i) {
        benchmark::DoNotOptimize(aci.update(0.0, stream[i]));
    }

    for (auto _ : state) {
        bool covered = aci.update(0.0, stream[idx & 65535]);
        benchmark::DoNotOptimize(covered);
        ++idx;
    }
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK_TEMPLATE(BM_AdaptiveConformal_Step, 64);
BENCHMARK_TEMPLATE(BM_AdaptiveConformal_Step, 128);
BENCHMARK_TEMPLATE(BM_AdaptiveConformal_Step, 512);

template <std::size_t WindowSize>
static void BM_ChangeAwarePipeline_Step(benchmark::State& state) {
    const auto stream = GenerateStream(65536);
    borod::ChangeAwareConformalPredictor<WindowSize> pipeline(0.05, 0.02, 0.5, 0.01, 1.0);
    std::size_t idx = 0;

    for (std::size_t i = 0; i < WindowSize; ++i) {
        benchmark::DoNotOptimize(pipeline.step(0.0, stream[i]));
    }

    for (auto _ : state) {
        auto res = pipeline.step(0.0, stream[idx & 65535]);
        benchmark::DoNotOptimize(res);
        ++idx;
    }
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK_TEMPLATE(BM_ChangeAwarePipeline_Step, 128);

} // namespace

BENCHMARK_MAIN();
