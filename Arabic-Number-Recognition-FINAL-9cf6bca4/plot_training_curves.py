"""The training-curve figure the assignment asks for (Phase 3: loss and accuracy),
drawn from the JSON log that train_custom_cnn.py / transfer_train.py already write.

python plot_training_curves.py models/custom_cnn_log.json -o figures/training_curves.png
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(log_path, out_path, title=None):
    d = json.load(open(log_path))
    h = d["history"]
    ep = [r["epoch"] for r in h]
    tl = [r["train_loss"] for r in h]
    vl = [r["val_loss"] for r in h]
    ta = [r["train_acc"] * 100 for r in h]
    va = [r["val_acc"] * 100 for r in h]
    best_i = max(range(len(h)), key=lambda i: va[i])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True)
    ax1.plot(ep, tl, "o-", ms=3, lw=1.6, label="train loss")
    ax1.plot(ep, vl, "s-", ms=3, lw=1.6, label="validation loss")
    ax1.set_ylabel("loss (cross-entropy)")
    ax1.set_title(title or f"Training curves - {os.path.basename(log_path)}")
    ax1.grid(alpha=.3)
    ax1.legend(loc="upper right")

    ax2.plot(ep, ta, "o-", ms=3, lw=1.6, label="train accuracy")
    ax2.plot(ep, va, "s-", ms=3, lw=1.6, label="validation accuracy")
    ax2.set_ylabel("accuracy (%)")
    ax2.set_xlabel("epoch")
    ax2.grid(alpha=.3)
    ax2.legend(loc="lower right")

    for ax in (ax1, ax2):
        ax.axvline(ep[best_i], color="green", ls="--", lw=1.2, alpha=.8,
                   label=f"best checkpoint (epoch {ep[best_i]}, val {va[best_i]:.2f}%)")
        ax.set_xticks(ep if len(ep) <= 20 else list(range(ep[0], ep[-1] + 1, 5)))
    ax1.legend(loc="upper right")
    ax2.legend(loc="lower right")

    t = d.get("train_time_sec")
    p_ = d.get("n_params")
    bits = []
    if t:
        bits.append(f"training time {t:.0f} s")
    if p_:
        bits.append(f"{p_:,} parameters")
    if bits:
        fig.text(0.5, 0.008, "  |  ".join(bits), ha="center", fontsize=8.5, alpha=.75)

    fig.tight_layout(rect=(0, 0.02, 1, 1))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print("written:", out_path, f"(best epoch {ep[best_i]}, val acc {va[best_i]:.2f}%)")


def _default_out(log_path):
    stem = os.path.splitext(os.path.basename(log_path))[0]
    return os.path.join("figures", f"training_curves_{stem}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("-o", "--out", default=None,
                   help="default: figures/training_curves_<log name>.png, so a run never "
                        "overwrites another run's curve")
    p.add_argument("--title", default=None)
    a = p.parse_args()
    out = a.out or _default_out(a.log)
    plot(a.log, out, a.title)
