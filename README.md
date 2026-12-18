# `seq-change-conformal`

**Deterministic, Zero-Allocation C++20 Library for Online Change-Point Detection & Adaptive Conformal Inference**  
*Part of [Borod Research](https://borod.dev) · Sequential Statistics & Low-Latency Systems*

---

### Overview
`seq-change-conformal` provides header-only, deterministic C++20 primitives for real-time uncertainty quantification and sequential hypothesis testing over noisy, non-stationary data streams. Designed for hard real-time execution budgets (robotics state estimation, sensor spoofing detection, and low-latency telemetry), all hot-path operations execute with **zero dynamic memory allocations** (`noexcept`, stack-allocated ring buffers) and sub-microsecond latency.

The library couples two modern distribution-free frameworks:
1. **Nonparametric e-CUSUM Detector** (Shin, Ramdas & Rinaldo, 2024) operating in the log-wealth domain for sequential change-point detection under heavy-tailed noise without parametric tail assumptions.
2. **Adaptive Conformal Inference (ACI)** (Gibbs & Candès, 2021) for distribution-free prediction intervals with guaranteed long-run coverage even under adversarial distribution shifts.

---

### Mathematical Foundations

#### 1. Log-Domain Bounded e-CUSUM Detector
Given a sequential stream of centered residuals \(X_1, X_2, \dots\), we construct a bounded odd e-variable valid across all distributions symmetric around zero (\(\mathbb{E}_{P_0}[\tanh(X_t)] = 0 \implies \mathbb{E}_{P_0}[E_t] = 1\)):

\[E_t = 1 + \lambda \tanh(X_t), \quad \lambda \in (0, 1]\]

To prevent floating-point overflow under sustained regime shifts, the restarted wealth process is maintained strictly in the log-wealth domain (\(W_t = \log S_t\), \(W_0 = 0\)):

\[W_t = \max(0, W_{t-1}) + \log\left(1 + \lambda \tanh(X_t)\right)\]

An alarm is triggered at \(T_e = \inf \{t \ge 1 : W_t \ge \log(1/\alpha)\}\), satisfying the e-detector property and guaranteeing an Average Run Length \(\mathrm{ARL}_0 \ge 1/\alpha\) without sub-Gaussian or moment assumptions.

#### 2. Adaptive Conformal Inference (ACI)
To construct distribution-free prediction intervals \(\hat{C}_t(\alpha_t) = [\hat{y}_t - q_t,\; \hat{y}_t + q_t]\) that adapt to non-stationary drift, ACI maintains a rolling window of nonconformity scores \(s_i = \vert{}y_i - \hat{y}_i\vert{}\) of fixed size \(W\) and updates the effective miscoverage level \(\alpha_t\) online via gradient descent on the pinball loss:

\[\alpha_{t+1} = \alpha_t + \gamma \left(\alpha - \mathbb{I}\{y_t \notin \hat{C}_t(\alpha_t)\}\right)\]

where \(\alpha \in (0, 1)\) is the target miscoverage rate (e.g., \(\alpha = 0.05\) for \(95\%\) coverage) and \(\gamma > 0\) is the adaptation step size. Over long horizons, empirical miscoverage converges strictly to \(\alpha\) under arbitrary distribution shifts.

#### 3. Change-Aware Coupling (`ChangeAwareConformalPredictor<W>`)
When `BoundedECusum` detects a structural break, stale pre-change nonconformity scores in the circular buffer are purged (`count = 0`) while preserving the online gradient state \(\alpha_t\). This eliminates pre-change calibration lag immediately without violating ACI's asymptotic coverage guarantees.

---

### Architecture & Guarantees
* **Zero Heap Allocations on Hot Path:** `AdaptiveConformalPredictor<W>` and `ChangeAwareConformalPredictor<W>` rely exclusively on compile-time fixed-capacity `std::array<double, W>` ring buffers, verified via global `operator new` instrumentation in `Catch2` (`0 bytes` allocated across \(50{,}000\) streaming steps).
* **Deterministic Execution:** No locks, exceptions (`noexcept`), or system calls during `step()` / `update()` cycles.
* **Header-Only C++20:** Drop-in integration (`#include <borod/seq_change_conformal.hpp>`) with zero third-party dependencies for library consumers.

```text
seq-change-conformal/
├── include/borod/seq_change_conformal.hpp  # Header-only C++20 core (zero dependencies)
├── tests/test_math_and_alloc.cpp          # Catch2 martingale, coverage & 0-alloc proofs
├── benchmarks/latency_bench.cpp           # Google Benchmark microsecond/nanosecond suite
├── python/bindings.cpp                    # Zero-copy NumPy bindings via nanobind
└── experiments/evaluate_shift.py          # Reproducible regime-shift benchmark & plots
```

---

### Quick Start (C++20)

```cpp
#include <borod/seq_change_conformal.hpp>
#include <iostream>

int main() {
    // Coupled pipeline: window W = 128, 95% target coverage, ARL_0 >= 100
    borod::ChangeAwareConformalPredictor<128> model(
        /*target_alpha=*/0.05,
        /*aci_gamma=*/0.02,
        /*cusum_lambda=*/0.5,
        /*cusum_alpha=*/0.01,
        /*scale_estimate=*/1.0
    );

    double y_hat = 10.0;
    double y_obs = 10.4;

    const auto res = model.step(y_hat, y_obs);

    std::cout << "Interval: [" << y_hat - res.radius << ", " << y_hat + res.radius << "]"
              << " | Covered: " << res.covered
              << " | Alarm: " << res.change_alarm
              << " | Log-wealth: " << res.log_wealth << "\n";
    return 0;
}
```

---

### Latency Benchmarks

Benchmarked single-threaded via **Google Benchmark v1.9.1** (`-O3 -march=native`, GCC 15.2.0) on x86_64 (8 × 2496 MHz, L1d 32 KiB, L2 256 KiB, L3 8 MiB):

| Component | Operation | CPU Time / Op | Throughput | Heap Allocations |
| :--- | :--- | :---: | :---: | :---: |
| `BoundedECusum` | `update(x_t)` | **33.8 ns** | **29.59M ops/s** | `0 bytes` |
| `AdaptiveConformalPredictor<64>` | `update(y_hat, y_obs)` | **171 ns** | **5.85M ops/s** | `0 bytes` |
| `AdaptiveConformalPredictor<128>` | `update(y_hat, y_obs)` | **295 ns** | **3.39M ops/s** | `0 bytes` |
| `AdaptiveConformalPredictor<512>` | `update(y_hat, y_obs)` | **1046 ns** | **955.7k ops/s** | `0 bytes` |
| `ChangeAwareConformalPredictor<128>` | `step(y_hat, y_obs)` | **500 ns** | **2.00M ops/s** | `0 bytes` |

---

### Empirical Validation (Regime-Shift Benchmark)

To validate the coupled architecture under non-stationary conditions, `experiments/evaluate_shift.py` simulates an abrupt regime transition at $t = 1000$ (a transient mean shock followed by a $4\times$ increase in noise scale, $\sigma: 0.8 \to 3.2$) with window size $W = 128$ and target coverage $1 - \alpha = 95.0\%$:

![Regime Shift Benchmark](experiments/assets/regime_shift_benchmark.png)

* **Detection Delay:** `BoundedECusum` detects the regime transition in **8 steps** ($\mathrm{ARL}_0 \ge 200$).
* **Long-Run Calibration:** `ChangeAwareConformalPredictor` achieves **94.9%** overall empirical coverage across the non-stationary horizon, matching the theoretical $95.0\%$ guarantee while purging pre-change calibration memory upon alarm.

---

### Limitations & Failure Modes

To ensure safe deployment in real-time control and estimation pipelines, the theoretical assumptions and known failure modes of the coupled architecture are explicitly documented below:

1. **Persistent Uncalibrated Forecaster Bias (Repeated Alarm Loop):**
   The bounded e-variable $E_t = 1 + \lambda \tanh(X_t)$ tests the null hypothesis that residuals $X_t = y_t - \hat{y}_t$ are symmetrically distributed around zero. If an abrupt shift introduces a **permanent non-zero mean bias** ($\mathbb{E}[X_t] = \mu \neq 0$) and the upstream point forecaster $\hat{y}_t$ is never recalibrated, `BoundedECusum` will continuously accumulate positive drift and trigger repeated alarms every $\approx \log(1/\alpha) / \log(1 + \lambda \tanh(\mu))$ steps.
   * *Mitigation:* A change-point alarm should trigger upstream model recalibration or bias subtraction. Furthermore, `reset_history()` purges stale nonconformity scores $s_i$ while deliberately preserving the online gradient state $\alpha_t$, preventing repeated resets from breaking ACI's long-run coverage guarantee.

2. **Transient Undercoverage During Buffer Refill:**
   Purging the circular buffer upon a change-point alarm eliminates pre-change bias immediately, but reduces the effective sample size $n_t$ to zero. For the first few steps post-reset ($n_t < 1/\alpha$), empirical quantile estimation has high variance and defaults to the maximum observed post-change residual until sufficient samples accumulate.

3. **Pure Symmetric Scale Shifts ($\sigma_0 \to \sigma_1$ without Mean Drift):**
   Because $\tanh(X_t)$ is an odd function, any zero-mean symmetric distribution satisfies $\mathbb{E}[\tanh(X_t)] = 0$ regardless of variance. Consequently, `BoundedECusum` is insensitive to pure symmetric variance explosions unless paired with a second-moment e-variable (e.g., testing squared or absolute standardized residuals $|X_t| - \mathbb{E}_0[|X_t|]$). In pure scale-shift regimes, coverage recovery relies primarily on ACI's online pinball gradient step.

---

### Building, Testing & Experiments

```bash
# Configure and build tests + benchmarks in Release mode
cmake -B build -DCMAKE_BUILD_TYPE=Release -DSCC_BUILD_TESTS=ON -DSCC_BUILD_BENCHMARKS=ON
cmake --build build --config Release -j

# Run Catch2 mathematical invariant & zero-allocation tests
ctest --test-dir build --output-on-failure

# Run Google Benchmark suite
./build/latency_bench
```

To reproduce the regime-shift recovery simulation (`Vanilla ACI` vs. `Change-Aware ACI`):
```bash
python experiments/evaluate_shift.py
```

---

### References
1. Shin, J., Ramdas, A., & Rinaldo, A. (2024). *E-detectors: A nonparametric framework for sequential change-point detection*. New England Journal of Statistics and Data Science, 2(1), 1–28.
2. Gibbs, I., & Candès, E. (2021). *Adaptive conformal inference under distribution shift*. Advances in Neural Information Processing Systems (NeurIPS), 34, 1660–1672.
