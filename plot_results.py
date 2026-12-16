import argparse
import csv
import os
import matplotlib.pyplot as plt


def read_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "frame": int(r["frame"]),
                "lw_avg": float(r["lw_avg"]),
                "lw_smooth": float(r["lw_smooth"]),
                "ms_total": float(r["ms_total"]),
                "ms_gauss": float(r["ms_gauss"]),
                "flicker": float(r["flicker"]),
            })
    return rows


def plot_temporal(series, out_path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ref_rows = next(iter(series.values()))
    frames = [r["frame"] for r in ref_rows]
    ax1.plot(frames, [r["lw_avg"] for r in ref_rows], label="Raw log-avg Lw", alpha=0.75)

    for label, rows in series.items():
        if "temporal" in label.lower():
            ax1.plot(
                [r["frame"] for r in rows],
                [r["lw_smooth"] for r in rows],
                label=f"Smoothed Lw ({label})",
                linewidth=1.8,
            )
            break

    ax1.set_ylabel("Scene luminance")
    ax1.set_title("Global exposure tracking")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    for label, rows in series.items():
        fs = [r["frame"] for r in rows[1:]]
        fl = [r["flicker"] for r in rows[1:]]
        mean_fl = sum(fl) / len(fl) if fl else 0.0
        ax2.plot(fs, fl, label=f"{label} (mean {mean_fl:.2f})")

    ax2.set_xlabel("Frame")
    ax2.set_ylabel("Mean abs luma delta (0-255)")
    ax2.set_title("Frame-to-frame temporal flicker")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_speedup(cpu_rows, gpu_rows, out_path):
    cpu_total = sum(r["ms_total"] for r in cpu_rows) / len(cpu_rows)
    cpu_gauss = sum(r["ms_gauss"] for r in cpu_rows) / len(cpu_rows)

    gpu_slice = gpu_rows[1:] if len(gpu_rows) > 1 else gpu_rows
    gpu_total = sum(r["ms_total"] for r in gpu_slice) / len(gpu_slice)
    gpu_gauss = sum(r["ms_gauss"] for r in gpu_slice) / len(gpu_slice)

    labels = ["Total frame time", "Multi-scale Gaussian"]
    cpu_vals = [cpu_total, cpu_gauss]
    gpu_vals = [gpu_total, gpu_gauss]
    x = [0, 1]
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([i - width / 2 for i in x], cpu_vals, width, label="CPU")
    ax.bar([i + width / 2 for i in x], gpu_vals, width, label="CUDA")

    for i in x:
        if gpu_vals[i] > 0:
            sp = cpu_vals[i] / gpu_vals[i]
            top = max(cpu_vals[i], gpu_vals[i])
            ax.text(i, top * 1.03, f"{sp:.1f}x", ha="center", va="bottom", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Time per frame (ms)")
    ax.set_title("CPU vs CUDA runtime")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--global-csv", dest="g_csv")
    ap.add_argument("--global-t-csv", dest="gt_csv")
    ap.add_argument("--local-csv", dest="l_csv")
    ap.add_argument("--local-t-csv", dest="lt_csv")
    ap.add_argument("--cpu-csv", dest="cpu_csv")
    ap.add_argument("--gpu-csv", dest="gpu_csv")
    ap.add_argument("--out-dir", default="plots")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    series = {}
    if args.g_csv:
        series["Global"] = read_csv(args.g_csv)
    if args.gt_csv:
        series["Global + Temporal"] = read_csv(args.gt_csv)
    if args.l_csv:
        series["Local"] = read_csv(args.l_csv)
    if args.lt_csv:
        series["Local + Temporal"] = read_csv(args.lt_csv)

    if series:
        out = os.path.join(args.out_dir, "temporal_stability.png")
        plot_temporal(series, out)
        print("Wrote", out)

    if args.cpu_csv and args.gpu_csv:
        out = os.path.join(args.out_dir, "speedup.png")
        plot_speedup(read_csv(args.cpu_csv), read_csv(args.gpu_csv), out)
        print("Wrote", out)


if __name__ == "__main__":
    main()
