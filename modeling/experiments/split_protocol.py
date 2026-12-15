"""Selection / report protocol for every choice the paper makes on test images (reviewer comment M4).

Neither teacher leaves a clean validation split: both were trained on their full training sets.  So each test set is split
once, by index: test_a = the first half (MNIST 0..4999, CIFAR-10 0..4999) is the only data any choice may look at, and
test_b = the second half reports the chosen configuration.  This script recomputes, from the saved models and runs:

  LeNet-5  direct gate training (no choice), gradient-free conversion (no choice), soft refinement (the learning-rate /
           step choice among G, G2, H, H2, formerly made on the full test set) -> exact integer predictions per image.
  VGG16    direct gate training (checkpoint among epochs 26-29 was picked on the full test set; only the picked one is
           kept, so its test_b number still carries that bias), conversion (no choice), gate sets and reference-stream
           arrangements (choices made here on test_a).

    ../.venv/bin/python experiments/split_protocol.py        # -> results/split_protocol.json, printed table
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glob, json
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = 5000


def halves(pred, label):
    pred, label = np.asarray(pred), np.asarray(label)
    return dict(test=100 * float((pred == label).mean()), test_a=100 * float((pred[:H] == label[:H]).mean()),
                test_b=100 * float((pred[H:] == label[H:]).mean()))


def lenet():
    from conversion.lenet import load_fp, load_converted, mnist, to_level, export_cfg
    from stochastic.exact_inference_cnn import run_closed
    out = {}
    g = np.load(os.path.join(ROOT, "completed_cpsnn_lenet5/data/golden_all_L16.npz"))
    out["direct gate training"] = halves(g["pred"], g["label"])
    fp = load_fp(os.path.join(ROOT, "results/lenet5/mnist_float_lenet5_s0.pt"))
    x, y, _ = mnist(os.path.join(ROOT, "data"), False)
    m0 = to_level(x)[:, 0]
    assert np.array_equal(y.numpy(), g["label"])
    for tag in ("E_layer_recon", "G_soft_recon_100", "G2_soft_recon_100_lr5e-2", "H_soft_recon_300",
                "H2_soft_recon_300_lr5e-2"):
        model, _ = load_converted(os.path.join(ROOT, "results/lenet_conversion/runs", tag + ".pt"), fp)
        cfg = export_cfg(model)
        pred = torch.cat([run_closed(cfg, m0[i:i + 1000])[1] for i in range(0, len(m0), 1000)])
        out[tag] = halves(pred.numpy(), y.numpy())
    soft = [k for k in out if "soft" in k]
    best = max(soft, key=lambda k: out[k]["test_a"])
    out["_choice_soft_refinement"] = dict(chosen_on_test_a=best, formerly_chosen_on_test="H2_soft_recon_300_lr5e-2")
    return out


def vgg():
    out = {}
    g = np.load(os.path.join(ROOT, "completed_cpsnn_vgg16/data/golden_all_L16.npz"))
    out["direct gate training (ckpt picked on full test)"] = halves(g["pred"], g["label"])
    runs = {"conversion (all 16 gates, deployed)": "results/vgg_stream_lengths/runs/L16_regression.json"}
    for f in sorted(glob.glob(os.path.join(ROOT, "results/vgg_gate_sets/runs/G*.json"))):
        runs["gate set " + os.path.basename(f)[1:-5]] = os.path.relpath(f, ROOT)
    for f in sorted(glob.glob(os.path.join(ROOT, "results/vgg_conversion/streams/layer_recon_n4096_*.json"))):
        runs["reference " + os.path.basename(f)[len("layer_recon_n4096_"):-5]] = os.path.relpath(f, ROOT)
    for k, f in runs.items():
        a = json.load(open(os.path.join(ROOT, f)))["accuracy"]
        if "exact_test_a" in a:
            out[k] = dict(test=100 * a["exact"], test_a=100 * a["exact_test_a"], test_b=100 * a["exact_test_b"])
    ref = {k: v for k, v in out.items() if k.startswith("reference ") and "lfsr" not in k}
    ref["conversion (all 16 gates, deployed)"] = out["conversion (all 16 gates, deployed)"]
    out["_choice_reference"] = dict(chosen_on_test_a=max(ref, key=lambda k: ref[k]["test_a"]))
    gs = {k: v for k, v in out.items() if k.startswith("gate set ")}
    full = out["conversion (all 16 gates, deployed)"]["test_a"]
    ok = [k for k in gs if gs[k]["test_a"] >= full - 0.1]
    out["_choice_gate_set_within_0.1pt_on_test_a"] = dict(sets=ok)
    return out


def main():
    res = {"split": "test_a = first 5,000 test images (choices only), test_b = last 5,000 (reports)",
           "LeNet-5": lenet(), "VGG16": vgg()}
    json.dump(res, open(os.path.join(ROOT, "results/split_protocol.json"), "w"), indent=1)
    for net in ("LeNet-5", "VGG16"):
        print(f"\n{net}: {'':46s} {'test':>6s} {'test_a':>6s} {'test_b':>6s}")
        for k, v in res[net].items():
            if k.startswith("_"):
                print(f"  {k}: {v}")
            else:
                print(f"  {k:52s} {v['test']:6.2f} {v['test_a']:6.2f} {v['test_b']:6.2f}")


if __name__ == "__main__":
    main()
