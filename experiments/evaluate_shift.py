"""
Borod Research — Reproducible Regime-Shift Experiment
Compares Vanilla Adaptive Conformal Inference (ACI) against
Change-Aware ACI (Bounded e-CUSUM + ACI) under abrupt regime shift.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


class PyBoundedECusum:
    def __init__(self, lam: float = 0.5, alpha: float = 0.005) -> None:
        self.lam = lam
        self.log_threshold = np.log(1.0 / alpha)
        self.log_wealth = 0.0

    def update(self, x_t: float) -> bool:
        log_e = np.log1p(self.lam * np.tanh(x_t))
        self.log_wealth = max(0.0, self.log_wealth) + log_e
        return self.log_wealth >= self.log_threshold

    def reset(self) -> None:
        self.log_wealth = 0.0


class PyChangeAwareACI:
    def __init__(
        self,
        window: int = 128,
        target_alpha: float = 0.05,
        gamma: float = 0.02,
        lam: float = 0.5,
        cusum_alpha: float = 0.005,
        change_aware: bool = True,
    ) -> None:
        self.window = window
        self.target_alpha = target_alpha
        self.alpha_t = target_alpha
        self.gamma = gamma
        self.change_aware = change_aware
        self.detector = PyBoundedECusum(lam=lam, alpha=cusum_alpha)
        self.scores: list[float] = []

    def predict_radius(self) -> float:
        if not self.scores:
            return 0.0
        q = float(np.clip(1.0 - self.alpha_t, 0.0, 1.0))
        return float(np.quantile(self.scores, q, method="higher"))

    def step(self, y_hat: float, y_obs: float) -> tuple[float, bool, bool, float]:
        radius = self.predict_radius()
        err_signed = y_obs - y_hat
        score = abs(err_signed)
        covered = score <= radius
        err_ind = 0.0 if covered else 1.0

        self.scores.append(score)
        if len(self.scores) > self.window:
            self.scores.pop(0)

        self.alpha_t = float(
            np.clip(self.alpha_t + self.gamma * (self.target_alpha - err_ind), 0.0, 1.0)
        )

        alarm = self.detector.update(err_signed)
        lw = self.detector.log_wealth
        if alarm:
            if self.change_aware:
                # Purge stale pre-change scores while preserving online gradient state alpha_t
                self.scores.clear()
            self.detector.reset()

        return radius, covered, alarm, lw


def rolling_mean(arr: np.ndarray, w: int = 80) -> np.ndarray:
    kernel = np.ones(w) / w
    return np.convolve(arr, kernel, mode="same")


def main() -> None:
    rng = np.random.default_rng(42)
    n_steps = 2500
    t_shift = 1000

    # Regime 0: N(0, 0.8) -> Regime 1 (t >= 1000): abrupt shock + upstream model recalibration
    # with 4x higher noise regime N(0, 3.2)
    y_hat = np.zeros(n_steps)
    y_obs = np.empty(n_steps)
    y_obs[:t_shift] = rng.normal(0.0, 0.8, size=t_shift)
    y_obs[t_shift : t_shift + 25] = rng.normal(4.5, 3.2, size=25)
    y_obs[t_shift + 25 :] = rng.normal(0.0, 3.2, size=n_steps - t_shift - 25)

    vanilla = PyChangeAwareACI(window=128, target_alpha=0.05, gamma=0.02, change_aware=False)
    coupled = PyChangeAwareACI(window=128, target_alpha=0.05, gamma=0.02, change_aware=True)

    r_van, cov_van = np.zeros(n_steps), np.zeros(n_steps)
    r_cpl, cov_cpl = np.zeros(n_steps), np.zeros(n_steps)
    alarms = np.zeros(n_steps, dtype=bool)
    log_w = np.zeros(n_steps)

    for t in range(n_steps):
        r_van[t], cov_van[t], _, _ = vanilla.step(y_hat[t], y_obs[t])
        r_cpl[t], cov_cpl[t], alarms[t], log_w[t] = coupled.step(y_hat[t], y_obs[t])

    # Transient adaptation window (first 150 steps after regime shift)
    post_slice = slice(t_shift, t_shift + 150)
    first_alarm = int(np.argmax(alarms[t_shift:])) + t_shift
    print("=== Borod Research: Regime Shift Benchmark (t_shift = 1000) ===")
    print(f"e-CUSUM Detection Delay           : {first_alarm - t_shift} steps")
    print(f"Transient Coverage (Vanilla ACI)  : {cov_van[post_slice].mean() * 100:.1f}% (target 95.0%)")
    print(f"Transient Coverage (e-CUSUM+ACI)  : {cov_cpl[post_slice].mean() * 100:.1f}% (target 95.0%)")
    print(f"Overall Coverage   (e-CUSUM+ACI)  : {cov_cpl[150:].mean() * 100:.1f}%")

    # Plot 3-panel research figure
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, dpi=150)
    t_axis = np.arange(n_steps)

    # Panel 1: Signal & Prediction Intervals
    axes[0].plot(t_axis, y_obs, color="#2b2d42", alpha=0.45, lw=0.8, label="Observed stream $y_t$")
    axes[0].fill_between(t_axis, -r_van, r_van, color="#ef476f", alpha=0.22, label="Vanilla ACI (95%)")
    axes[0].fill_between(t_axis, -r_cpl, r_cpl, color="#118ab2", alpha=0.30, label="Change-Aware ACI (e-CUSUM reset)")
    axes[0].axvline(t_shift, color="#d90429", ls="--", lw=1.2, label="Regime Shift ($t=1000$)")
    axes[0].set_ylabel("Value / Interval")
    axes[0].set_title(
        "Borod Research: Online Uncertainty Calibration under Abrupt Regime Shift",
        fontweight="bold",
    )
    axes[0].legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel 2: Rolling Empirical Coverage (80-step window)
    axes[1].plot(
        t_axis[80:-40],
        rolling_mean(cov_van, 80)[80:-40],
        color="#ef476f",
        lw=1.6,
        label="Vanilla ACI Rolling Coverage",
    )
    axes[1].plot(
        t_axis[80:-40],
        rolling_mean(cov_cpl, 80)[80:-40],
        color="#118ab2",
        lw=1.8,
        label="Change-Aware ACI Rolling Coverage",
    )
    axes[1].axhline(0.95, color="#06d6a0", ls=":", lw=1.5, label="Target Coverage ($1 - \\alpha = 0.95$)")
    axes[1].axvline(t_shift, color="#d90429", ls="--", lw=1.2)
    axes[1].set_ylim(0.3, 1.05)
    axes[1].set_ylabel("Rolling Coverage")
    axes[1].legend(loc="lower left", frameon=True, fontsize=8.5)

    # Panel 3: Bounded e-CUSUM Log-Wealth Process
    axes[2].plot(t_axis, log_w, color="#073b4c", lw=1.2, label="e-CUSUM Log-Wealth $W_t$")
    axes[2].axhline(np.log(1.0 / 0.005), color="#f77f00", ls="--", lw=1.2, label="Threshold $\\log(1/\\alpha)$")
    axes[2].axvline(t_shift, color="#d90429", ls="--", lw=1.2)
    axes[2].set_ylabel("Log-Wealth")
    axes[2].set_xlabel("Time step $t$")
    axes[2].legend(loc="upper left", frameon=True, fontsize=8.5)

    plt.tight_layout()
    out_dir = Path(__file__).resolve().parent / "assets"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "regime_shift_benchmark.png"
    plt.savefig(out_path)
    print(f"Saved figure to: {out_path}")


if __name__ == "__main__":
    main()
