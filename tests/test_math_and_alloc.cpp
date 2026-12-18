#include <borod/seq_change_conformal.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <new>
#include <random>

namespace {
std::atomic<std::size_t> g_alloc_count{0};
} // namespace

[[nodiscard]] void* operator new(std::size_t size) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    if (void* ptr = std::malloc(size == 0 ? 1 : size)) {
        return ptr;
    }
    throw std::bad_alloc();
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

TEST_CASE("Hot-path executes with strictly zero heap allocations", "[memory][determinism]") {
    borod::ChangeAwareConformalPredictor<128> model(0.05, 0.02, 0.5, 0.01, 1.0);

    std::mt19937_64 rng(12345);
    std::normal_distribution<double> noise(0.0, 1.0);

    g_alloc_count.store(0, std::memory_order_seq_cst);

    for (int t = 0; t < 50'000; ++t) {
        const double shift = (t > 25'000) ? 3.5 : 0.0;
        const auto res = model.step(0.0, shift + noise(rng));
        REQUIRE(std::isfinite(res.radius));
        REQUIRE(std::isfinite(res.log_wealth));
    }

    REQUIRE(g_alloc_count.load(std::memory_order_seq_cst) == 0);
}

TEST_CASE("BoundedECusum maintains martingale property under H0 and detects shift under H1", "[math][ecusum]") {
    std::mt19937_64 rng(42);
    std::normal_distribution<double> h0_dist(0.0, 1.0);

    constexpr double alpha = 0.01; // Theoretical ARL0 >= 100
    borod::BoundedECusum detector(0.5, alpha);

    int false_alarms = 0;
    constexpr int steps = 10'000;
    for (int t = 0; t < steps; ++t) {
        if (detector.update(h0_dist(rng))) {
            ++false_alarms;
            detector.reset();
        }
    }
    REQUIRE(false_alarms < 130);

    // Abrupt mean shift +3.0 sigma
    detector.reset();
    std::normal_distribution<double> h1_dist(3.0, 1.0);
    int detection_delay = -1;
    for (int t = 1; t <= 100; ++t) {
        if (detector.update(h1_dist(rng))) {
            detection_delay = t;
            break;
        }
    }
    REQUIRE(detection_delay > 0);
    REQUIRE(detection_delay < 25);
}

TEST_CASE("ChangeAwareConformalPredictor achieves target long-run coverage under regime shift", "[math][conformal]") {
    constexpr double target_alpha = 0.05; // 95% target coverage
    borod::ChangeAwareConformalPredictor<128> predictor(target_alpha, 0.02, 0.5, 0.005, 1.0);

    std::mt19937_64 rng(777);
    std::normal_distribution<double> dist_pre(0.0, 1.0);
    // Regime 1: abrupt 4x volatility shock + transient uncalibrated mean shift before model recalibration
    std::normal_distribution<double> dist_shock(3.0, 4.0);
    std::normal_distribution<double> dist_post_recal(0.0, 4.0);

    constexpr int total_steps = 20'000;
    int covered_count = 0;

    for (int t = 0; t < total_steps; ++t) {
        double y_obs = 0.0;
        if (t < 10'000) {
            y_obs = dist_pre(rng);
        } else if (t < 10'050) {
            // 50-step uncalibrated shock before upstream forecaster adapts
            y_obs = dist_shock(rng);
        } else {
            // Post-recalibration high-volatility regime
            y_obs = dist_post_recal(rng);
        }

        const auto res = predictor.step(0.0, y_obs);
        if (t >= 200 && res.covered) {
            ++covered_count;
        }
    }

    const double empirical_coverage = static_cast<double>(covered_count) / (total_steps - 200);
    REQUIRE_THAT(empirical_coverage, Catch::Matchers::WithinAbs(1.0 - target_alpha, 0.015));
}

