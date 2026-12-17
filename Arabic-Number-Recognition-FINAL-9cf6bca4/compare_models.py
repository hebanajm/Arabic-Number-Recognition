"""Phase 3 comparison table: reads the evaluation JSONs written by evaluate.py and the
training logs, prints one markdown table ready to paste into the report.

python compare_models.py
python compare_models.py --custom-eval models/custom_cnn_best_eval_test.json \
                         --transfer-eval models/transfer_resnet18_best_eval_test.json
"""
import argparse, json, os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--custom-eval", default=os.path.join(HERE, "models", "custom_cnn_best_eval_test.json"))
    p.add_argument("--transfer-eval", default=os.path.join(HERE, "models", "transfer_resnet18_best_eval_test.json"))
    p.add_argument("--custom-log", default=os.path.join(HERE, "models", "custom_cnn_log.json"))
    p.add_argument("--transfer-log", default=os.path.join(HERE, "models", "transfer_resnet18_log.json"))
    p.add_argument("--custom-holdout", default=os.path.join(HERE, "models", "custom_cnn_best_eval_holdout.json"))
    p.add_argument("--transfer-holdout", default=os.path.join(HERE, "models", "transfer_resnet18_best_eval_holdout.json"))
    p.add_argument("--out", default=None)
    a = p.parse_args()

    rows = [
        ("Test accuracy (MADBase, unseen)", lambda e, l: f"{e['accuracy']*100:.2f}%" if e else "not run"),
        ("Worst class accuracy on test", lambda e, l: f"{min(e['per_class_acc'])*100:.2f}%" if e else "not run"),
        ("Real-handwriting accuracy (465 held-out crops)", lambda e, l: f"{e['accuracy']*100:.2f}%" if e else "not run"),
        ("Validation loss, final epoch", lambda e, l: f"{l['history'][-1]['val_loss']:.4f}" if l else "not run"),
        ("Training time (same machine)", lambda e, l: f"{l['train_time_sec']:.0f} s" if l else "not run"),
        ("Model file size", lambda e, l: f"{e['model_size_mb']:.2f} MB" if e else "not run"),
        ("Parameters", lambda e, l: f"{e['n_params']:,}" if e else "not run"),
        ("Inference time per digit", lambda e, l: f"{e['ms_per_image']:.3f} ms" if e else "not run"),
    ]
    ce, te = load(a.custom_eval), load(a.transfer_eval)
    cl, tl = load(a.custom_log), load(a.transfer_log)
    cv, tv = load(a.custom_holdout), load(a.transfer_holdout)

    lines = ["| Metric | Custom CNN | ResNet18 (transfer) |", "|---|---|---|"]
    for name, fn in rows:
        if "handwriting" in name.lower():
            left, right = fn(cv, cl), fn(tv, tl)
        else:
            left, right = fn(ce, cl), fn(te, tl)
        lines.append(f"| {name} | {left} | {right} |")
    table = "\n".join(lines)
    print(table)
    if a.out:
        open(a.out, "w").write(table + "\n")
        print("\nwritten:", a.out)


if __name__ == "__main__":
    main()
