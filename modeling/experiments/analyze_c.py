"""Stage 17: what did the network learn?  Reads a results/*.json log (and .pt) and prints
c histograms, W-C joint statistics, prototype-like vs multiplication-like synapse counts,
and (for model F) operator selections.  Writes a markdown summary next to the json."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, torch
from models.baseline import build_model

p = argparse.ArgumentParser()
p.add_argument("--log", required=True); p.add_argument("--model", default="D")
p.add_argument("--hidden", type=int, nargs="+", default=[256])
args = p.parse_args()
log = json.load(open(args.log))
model = build_model(args.model, hidden=tuple(args.hidden))
model.load_state_dict(torch.load(args.log.replace(".json", ".pt"), map_location="cpu"))
lines = [f"# analysis of {args.log}", f"params={log['n_params']}  final val acc={log['epochs'][-1]['val_acc']:.4f}", ""]
bars = "▁▂▃▄▅▆▇█"
for i, m in enumerate(model.correlation_layers()):
    w = m.weight.detach().clamp(-1, 1).flatten()
    lines.append(f"## layer {i}  ({m.in_features}->{m.out_features}) c_mode={m.c_mode}")
    if isinstance(m.theta, torch.nn.Parameter):
        c = torch.tanh(m.theta.detach()).flatten()
        h = torch.histc(c, 20, -1, 1); h = h / h.max()
        lines.append("c histogram [-1..+1]: " + "".join(bars[min(7, int(v * 7.999))] for v in h))
        lines.append(f"mean c={c.mean():.3f}  mean|c|={c.abs().mean():.3f}  frac c<-0.5={(c<-0.5).float().mean():.3f}  "
                     f"frac |c|<0.2={(c.abs()<0.2).float().mean():.3f}  frac c>0.5={(c>0.5).float().mean():.3f}")
        lines.append(f"corr(|w|, c) = {torch.corrcoef(torch.stack([w.abs(), c]))[0,1]:.3f}   "
                     f"mean|w| where c>0.5: {w.abs()[c>0.5].mean():.3f}   where |c|<0.2: {w.abs()[c.abs()<0.2].mean():.3f}")
        per_neuron = torch.tanh(m.theta.detach()).abs().mean(1)
        lines.append(f"per-neuron mean|c|: min={per_neuron.min():.3f} median={per_neuron.median():.3f} max={per_neuron.max():.3f}")
    if m.operator:
        pi = m.operator_probs(hard=False).detach()
        from models.correlation_synapse import OPERATOR_CLASSES
        frac = torch.bincount(pi.argmax(-1).flatten(), minlength=len(OPERATOR_CLASSES)).float() / pi[..., 0].numel()
        lines.append("operator argmax fractions: " + ", ".join(f"{n}={f:.3f}" for n, f in zip(OPERATOR_CLASSES, frac)))
    lines.append(f"frac |w|>0.99 = {(w.abs()>0.99).float().mean():.3f}")
    lines.append("")
lines.append("## headroom mean(1-|x|) per epoch: " + ", ".join(f"{e['headroom']:.3f}" for e in log["epochs"]))
out = args.log.replace(".json", "_analysis.md")
open(out, "w").write("\n".join(lines)); print("\n".join(lines)); print("->", out)
