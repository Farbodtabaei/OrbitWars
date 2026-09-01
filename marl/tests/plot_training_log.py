"""
Parses train.py's stdout log (plain text) and plots reward, entropy,
value_loss, policy_loss, and total_loss trends over iterations, with a
rolling average overlaid to make real trends visible through the noise.

Usage:
    python3 marl/tests/plot_training_log.py path/to/training_log.txt

If you didn't redirect train.py's output to a file yet, do so going
forward with:
    python3 marl/training/train.py 2>&1 | tee training_log.txt
and re-run this script periodically against the growing log file.
"""
import sys
import re
import matplotlib
matplotlib.use("Agg")  # headless-safe backend, works in Docker without a display
import matplotlib.pyplot as plt
import numpy as np

LINE_PATTERN = re.compile(
    r"iter\s+(\d+)\s+"
    r"loss=([-\d.]+)\s+"
    r"policy=([-\d.]+)\s+"
    r"value=([-\d.]+)\s+"
    r"entropy=([-\d.]+)\s+"
    r"mean_reward=([-\d.]+)\s+"
    r"time=([-\d.]+)s"
)


def parse_log(path: str):
    iterations, total_loss, policy_loss, value_loss, entropy, reward, times = [], [], [], [], [], [], []

    with open(path, "r") as f:
        for line in f:
            m = LINE_PATTERN.search(line)
            if m:
                iterations.append(int(m.group(1)))
                total_loss.append(float(m.group(2)))
                policy_loss.append(float(m.group(3)))
                value_loss.append(float(m.group(4)))
                entropy.append(float(m.group(5)))
                reward.append(float(m.group(6)))
                times.append(float(m.group(7)))

    return {
        "iteration": np.array(iterations),
        "total_loss": np.array(total_loss),
        "policy_loss": np.array(policy_loss),
        "value_loss": np.array(value_loss),
        "entropy": np.array(entropy),
        "reward": np.array(reward),
        "time": np.array(times),
    }


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    # 'valid' mode shortens the array; pad the front with NaN so x-axis alignment is easy
    smoothed = np.convolve(x, kernel, mode="valid")
    pad = np.full(window - 1, np.nan)
    return np.concatenate([pad, smoothed])


def plot_metric(ax, iterations, values, label, color, window):
    ax.plot(iterations, values, alpha=0.25, color=color, linewidth=0.8, label=f"{label} (raw)")
    smoothed = rolling_mean(values, window)
    ax.plot(iterations, smoothed, color=color, linewidth=2.0, label=f"{label} (avg-{window})")
    ax.set_xlabel("iteration")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 plot_training_log.py path/to/training_log.txt")
        sys.exit(1)

    log_path = sys.argv[1]
    data = parse_log(log_path)

    n = len(data["iteration"])
    if n == 0:
        print(f"No matching 'iter N loss=... policy=... value=... entropy=... "
              f"mean_reward=... time=...' lines found in {log_path}. "
              f"Check the log format matches train.py's print statement.")
        sys.exit(1)

    print(f"Parsed {n} iterations from {log_path} "
          f"(iteration {data['iteration'][0]} to {data['iteration'][-1]})")

    window = max(5, min(20, n // 5))  # adaptive smoothing window based on how much data exists
    print(f"Using rolling average window = {window}")

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle(f"Training progress ({n} iterations, window={window})", fontsize=14)

    plot_metric(axes[0, 0], data["iteration"], data["reward"], "mean_reward", "tab:green", window)
    axes[0, 0].set_title("Mean Reward (higher = better, watch for upward trend)")

    plot_metric(axes[0, 1], data["iteration"], data["entropy"], "entropy", "tab:orange", window)
    axes[0, 1].set_title("Entropy (should decline SLOWLY — fast drop = premature convergence risk)")

    plot_metric(axes[1, 0], data["iteration"], data["value_loss"], "value_loss", "tab:red", window)
    axes[1, 0].set_title("Value Loss (should trend DOWN over time)")

    plot_metric(axes[1, 1], data["iteration"], data["policy_loss"], "policy_loss", "tab:blue", window)
    axes[1, 1].set_title("Policy Loss (near zero / stable is normal for PPO)")

    plot_metric(axes[2, 0], data["iteration"], data["total_loss"], "total_loss", "tab:purple", window)
    axes[2, 0].set_title("Total Loss")

    plot_metric(axes[2, 1], data["iteration"], data["time"], "time (s)", "tab:gray", window)
    axes[2, 1].set_title("Per-iteration wall-clock time (sanity check — should be roughly flat)")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = log_path.rsplit(".", 1)[0] + "_plots.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved plots to {out_path}")

    # Also print a quick numeric summary comparing first-third vs last-third
    # of the data, as a cheap trend indicator without needing to eyeball the plot
    third = max(1, n // 3)
    print(f"\n--- Trend summary (first {third} vs last {third} iterations) ---")
    for name in ["reward", "entropy", "value_loss", "policy_loss"]:
        first_avg = np.mean(data[name][:third])
        last_avg = np.mean(data[name][-third:])
        direction = "UP" if last_avg > first_avg else "DOWN"
        pct_change = 100.0 * (last_avg - first_avg) / (abs(first_avg) + 1e-8)
        print(f"  {name:<12} first={first_avg:.4f}  last={last_avg:.4f}  "
              f"{direction} {abs(pct_change):.1f}%")


if __name__ == "__main__":
    main()