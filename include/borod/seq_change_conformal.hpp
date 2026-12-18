#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace borod {

/**
 * @brief Nonparametric e-CUSUM change-point detector (Shin, Ramdas & Rinaldo, 2024).
 *
 * Operates strictly in the log-wealth domain to prevent floating-point overflow
 * under sustained distribution shifts. Uses bounded odd e-variables:
 * E_t = 1 + lambda * tanh(x_t), valid across all distributions symmetric around zero.
 */
class BoundedECusum {
public:
    explicit constexpr BoundedECusum(double lambda = 0.5, double alpha = 0.01)
        : lambda_(lambda),
          log_threshold_(std::log(1.0 / alpha)),
          log_wealth_(0.0) {
        if (lambda <= 0.0 || lambda > 1.0) {
            throw std::invalid_argument("lambda must be in (0, 1]");
        }
        if (alpha <= 0.0 || alpha >= 1.0) {
            throw std::invalid_argument("alpha must be in (0, 1)");
        }
    }

    /**
     * @brief Updates the log-wealth process with a new centered residual x_t.
     * @return true if the e-CUSUM threshold log(1 / alpha) is crossed.
     */
    [[nodiscard]] inline bool update(double x_t) noexcept {
        // log(E_t) = log(1 + lambda * tanh(x_t)) computed accurately near 0 via log1p
        const double log_e_t = std::log1p(lambda_ * std::tanh(x_t));
        const double base = (log_wealth_ > 0.0) ? log_wealth_ : 0.0;
        log_wealth_ = base + log_e_t;
        return log_wealth_ >= log_threshold_;
    }

    constexpr void reset() noexcept {
        log_wealth_ = 0.0;
    }

    [[nodiscard]] inline double wealth() const noexcept { return std::exp(log_wealth_); }
    [[nodiscard]] constexpr double log_wealth() const noexcept { return log_wealth_; }
    [[nodiscard]] inline double threshold() const noexcept { return std::exp(log_threshold_); }
    [[nodiscard]] constexpr double log_threshold() const noexcept { return log_threshold_; }

private:
    double lambda_;
    double log_threshold_;
    double log_wealth_;
};

/**
 * @brief Adaptive Conformal Inference (ACI) predictor (Gibbs & Candes, 2021).
 *
 * Maintains a compile-time fixed-capacity circular buffer of nonconformity scores
 * on the stack and updates alpha_t via online pinball gradient descent.
 */
template <std::size_t WindowSize>
class AdaptiveConformalPredictor {
    static_assert(WindowSize > 0, "WindowSize must be strictly positive");

public:
    explicit constexpr AdaptiveConformalPredictor(double target_alpha = 0.05, double gamma = 0.01)
        : target_alpha_(target_alpha),
          alpha_t_(target_alpha),
          gamma_(gamma),
          count_(0),
          head_(0) {
        if (target_alpha <= 0.0 || target_alpha >= 1.0) {
            throw std::invalid_argument("target_alpha must be in (0, 1)");
        }
        if (gamma <= 0.0) {
            throw std::invalid_argument("gamma must be strictly positive");
        }
    }

    /**
     * @brief Computes the current calibrated prediction interval radius (half-width).
     */
    [[nodiscard]] double predict_radius() const noexcept {
        if (count_ == 0) {
            return 0.0;
        }

        const double eff_alpha = std::clamp(alpha_t_, 0.0, 1.0);
        const double quantile_level = 1.0 - eff_alpha;

        // Uninitialized stack buffer: overwritten immediately for [0, count_)
        std::array<double, WindowSize> scratch;
        for (std::size_t i = 0; i < count_; ++i) {
            scratch[i] = scores_[i];
        }

        const std::size_t idx = static_cast<std::size_t>(
            std::ceil(quantile_level * static_cast<double>(count_))
        );
        const std::size_t target_idx = (idx == 0) ? 0 : std::min(idx - 1, count_ - 1);

        std::nth_element(scratch.begin(), scratch.begin() + target_idx, scratch.begin() + count_);
        return scratch[target_idx];
    }

    /**
     * @brief Updates nonconformity history and adapts alpha_t using pinball gradient step.
     * @return true if y_obs fell inside [y_hat - radius, y_hat + radius].
     */
    bool update(double y_hat, double y_obs) noexcept {
        const double radius = predict_radius();
        const double score = std::abs(y_obs - y_hat);
        const bool covered = (score <= radius);
        const double err_t = covered ? 0.0 : 1.0;

        scores_[head_] = score;
        head_ = (head_ + 1) % WindowSize;
        if (count_ < WindowSize) {
            ++count_;
        }

        alpha_t_ += gamma_ * (target_alpha_ - err_t);
        alpha_t_ = std::clamp(alpha_t_, 0.0, 1.0);

        return covered;
    }

    /**
     * @brief Flushes stale pre-change nonconformity scores and resets alpha_t.
     */
    constexpr void reset_history() noexcept {
        count_ = 0;
        head_ = 0;
    }

    [[nodiscard]] constexpr double effective_alpha() const noexcept { return alpha_t_; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return count_; }

private:
    double target_alpha_;
    double alpha_t_;
    double gamma_;
    std::array<double, WindowSize> scores_{};
    std::size_t count_;
    std::size_t head_;
};

/**
 * @brief Coupled Change-Aware Adaptive Conformal Predictor.
 *
 * Bridges sequential change-point detection (BoundedECusum) with online conformal
 * calibration (ACI). Upon detecting a structural regime shift, stale pre-change
 * residuals are purged to prevent coverage collapse during abrupt distribution shifts.
 */
template <std::size_t WindowSize>
class ChangeAwareConformalPredictor {
public:
    struct StepResult {
        double radius;       // Calibrated interval half-width BEFORE observing y_obs
        bool covered;        // Whether y_obs fell inside [y_hat - radius, y_hat + radius]
        bool change_alarm;   // Whether e-CUSUM triggered a regime reset on this step
        double log_wealth;   // Current e-CUSUM log-wealth statistic
        double alpha_t;      // Current effective miscoverage level
    };

    explicit constexpr ChangeAwareConformalPredictor(
        double target_alpha = 0.05,
        double aci_gamma = 0.02,
        double cusum_lambda = 0.5,
        double cusum_alpha = 0.01,
        double scale_estimate = 1.0)
        : detector_(cusum_lambda, cusum_alpha),
          aci_(target_alpha, aci_gamma),
          inv_scale_(1.0 / scale_estimate) {
        if (scale_estimate <= 0.0) {
            throw std::invalid_argument("scale_estimate must be strictly positive");
        }
    }

    /**
     * @brief Executes a single deterministic prediction-update-detection cycle.
     */
    [[nodiscard]] StepResult step(double y_hat, double y_obs) noexcept {
        const double radius = aci_.predict_radius();
        const double signed_residual = (y_obs - y_hat) * inv_scale_;

        const bool covered = aci_.update(y_hat, y_obs);
        const bool alarm = detector_.update(signed_residual);
        const double current_log_wealth = detector_.log_wealth();

        if (alarm) {
            aci_.reset_history();
            detector_.reset();
        }

        return StepResult{
            .radius = radius,
            .covered = covered,
            .change_alarm = alarm,
            .log_wealth = current_log_wealth,
            .alpha_t = aci_.effective_alpha()
        };
    }

    [[nodiscard]] constexpr const BoundedECusum& detector() const noexcept { return detector_; }
    [[nodiscard]] constexpr const AdaptiveConformalPredictor<WindowSize>& aci() const noexcept { return aci_; }

private:
    BoundedECusum detector_;
    AdaptiveConformalPredictor<WindowSize> aci_;
    double inv_scale_;
};

} // namespace borod
