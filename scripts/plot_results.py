import argparse
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_csv(path):
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--global-csv")
    ap.add_argument("--global-t-csv")
    ap.add_argument("--local-csv")
    ap.add_argument("--local-t-csv")
    ap.add_argument("--cpu-csv")
    ap.add_argument("--gpu-csv")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    series = {}
    for label, path in [
        ("Global", args.global_csv),
        ("Global + Temporal", args.global_t_csv),
        ("Local", args.local_csv),
        ("Local + Temporal", args.local_t_csv),
    ]:
        if path:
            series[label] = load_csv(path)

    if series:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
        ref = next(iter(series.values()))
        ax1.plot([r["frame"] for r in ref], [r["lw_avg"] for r in ref], label="Raw Lw")
        for label, rows in series.items():
            if "Temporal" in label:
                ax1.plot([r["frame"] for r in rows], [r["lw_smooth"] for r in rows], label="Smoothed Lw")
                break
        ax1.set_ylabel("Luminance")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        for label, rows in series.items():
            fl = [r["flicker"] for r in rows[1:]]
            mean_fl = sum(fl) / len(fl) if fl else 0.0
            ax2.plot([r["frame"] for r in rows[1:]], fl, label=f"{label} ({mean_fl:.2f})")
        ax2.set_xlabel("Frame")
        ax2.set_ylabel("Mean abs luma delta")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "temporal_stability.png"), dpi=150)
        plt.close(fig)

    if args.cpu_csv and args.gpu_csv:
        cpu = load_csv(args.cpu_csv)
        gpu = load_csv(args.gpu_csv)
        gpu = gpu[1:] if len(gpu) > 1 else gpu
        c_vals = [sum(r["ms_total"] for r in cpu) / len(cpu), sum(r["ms_gauss"] for r in cpu) / len(cpu)]
        g_vals = [sum(r["ms_total"] for r in gpu) / len(gpu), sum(r["ms_gauss"] for r in gpu) / len(gpu)]

        fig, ax = plt.subplots(figsize=(6.5, 4))
        x = [0, 1]
        ax.bar([i - 0.18 for i in x], c_vals, 0.35, label="CPU")
        ax.bar([i + 0.18 for i in x], g_vals, 0.35, label="CUDA")
        for i in x:
            if g_vals[i] > 0:
                ax.text(i, max(c_vals[i], g_vals[i]) * 1.03, f"{c_vals[i] / g_vals[i]:.1f}x", ha="center")
        ax.set_ylim(0, max(c_vals + g_vals) * 1.15)
        ax.set_xticks(x)
        ax.set_xticklabels(["Total frame", "Multi-scale Gaussian"])
        ax.set_ylabel("ms / frame")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "speedup.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
