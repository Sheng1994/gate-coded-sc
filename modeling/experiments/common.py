import json, os, time, torch
from torch.utils.data import DataLoader, TensorDataset


def get_device(pref=None):
    if pref:
        return torch.device(pref)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def mnist_loaders(root, batch=128, fashion=False, synthetic=False, subset=None):
    """Inputs are mapped to bipolar [-1,1] (SC-compatible).  synthetic=True builds random
    data of the same shape so the pipeline can be tested without downloading anything."""
    if synthetic:
        n = subset or 2048
        xtr, ytr = torch.rand(n, 1, 28, 28) * 2 - 1, torch.randint(0, 10, (n,))
        xte, yte = torch.rand(512, 1, 28, 28) * 2 - 1, torch.randint(0, 10, (512,))
        return (DataLoader(TensorDataset(xtr, ytr), batch, shuffle=True),
                DataLoader(TensorDataset(xte, yte), 512))
    from torchvision import datasets, transforms
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    ds = datasets.FashionMNIST if fashion else datasets.MNIST
    tr, te = ds(root, train=True, download=True, transform=tf), ds(root, train=False, download=True, transform=tf)
    if subset:
        tr = torch.utils.data.Subset(tr, range(subset))
    return DataLoader(tr, batch, shuffle=True, num_workers=0), DataLoader(te, 512, num_workers=0)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    tot, correct, loss = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss += loss_fn(out, y).item()
        correct += (out.argmax(1) == y).sum().item()
        tot += y.numel()
    return loss / tot, correct / tot


def correlation_stats(model):
    """Per-layer histogram of c, mean |c|, fraction near {-1,0,+1}, operator choice distribution."""
    from models.correlation_linear import CorrelationLinear
    stats = []
    for i, m in enumerate(mod for mod in model.modules() if isinstance(mod, CorrelationLinear)):
        s = {"layer": i, "c_mode": m.c_mode}
        if isinstance(m.theta, torch.nn.Parameter):
            c = torch.tanh(m.theta.detach()).flatten().cpu()
            s.update(mean_abs_c=c.abs().mean().item(),
                     frac_near_m1=(c < -0.9).float().mean().item(),
                     frac_near_0=(c.abs() < 0.1).float().mean().item(),
                     frac_near_p1=(c > 0.9).float().mean().item(),
                     hist=torch.histc(c, bins=20, min=-1, max=1).tolist(),
                     theta_grad_norm=(m.theta.grad.norm().item() if m.theta.grad is not None else None))
        if m.operator:
            pi = m.operator_probs(hard=False).detach()
            s["operator_hard_fraction"] = torch.bincount(pi.argmax(-1).flatten(), minlength=pi.shape[-1]).float().div(pi[..., 0].numel()).tolist()
            s["operator_mean_max_prob"] = pi.max(-1).values.mean().item()
        w = m.weight.detach().clamp(-1, 1)
        s["frac_w_saturated"] = (w.abs() > 0.99).float().mean().item()
        s["mean_abs_w"] = w.abs().mean().item()
        stats.append(s)
    return stats


class SaturationMonitor:
    """Hooks every SCActivation: records mean(1 - |x|) = the correlation 'headroom'."""
    def __init__(self, model):
        from models.baseline import SCActivation
        self.vals = []
        self.handles = [m.register_forward_hook(self._hook) for m in model.modules() if isinstance(m, SCActivation)]

    def _hook(self, mod, inp, out):
        self.vals.append((1 - out.detach().abs()).mean().item())

    def pop(self):
        v = sum(self.vals) / max(len(self.vals), 1)
        self.vals = []
        return v


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def cifar_loaders(root, batch=128, subset=None, augment=True):
    """CIFAR-10 as bipolar [-1, 1] pixels (hardware: level = #{k : 255(2k+1) < 32 p} per colour channel).
    root is the directory holding cifar-10-batches-py (python_scnn/data has it)."""
    from torchvision import datasets, transforms
    norm = [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
    aug = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if augment else []
    tr = datasets.CIFAR10(root, train=True, download=False, transform=transforms.Compose(aug + norm))
    te = datasets.CIFAR10(root, train=False, download=False, transform=transforms.Compose(norm))
    if subset:
        tr = torch.utils.data.Subset(tr, range(subset))
    return DataLoader(tr, batch, shuffle=True, num_workers=0), DataLoader(te, 500, num_workers=0)


class Cutout:
    """Zero (= mid-grey after normalisation) one random size x size square, clipped at the border."""
    def __init__(self, size):
        self.size = size

    def __call__(self, x):
        h, w = x.shape[1:]
        cy, cx = torch.randint(h, (1,)).item(), torch.randint(w, (1,)).item()
        y0, y1, x0, x1 = max(cy - self.size // 2, 0), min(cy + self.size // 2, h), max(cx - self.size // 2, 0), min(cx + self.size // 2, w)
        x = x.clone(); x[:, y0:y1, x0:x1] = 0
        return x


CIFAR_SPLIT_SEED = 20260912


def cifar_split_loaders(root, batch=128, subset=None, n_val=5000, aug="cropflip", cutout=0, bn_images=10240):
    """Train / validation split of the CIFAR-10 training set (a fixed permutation, the same for every run):
    n_val images for choosing checkpoints, the rest for training (subset = its first N).  Returns
    {"train": augmented+shuffled, "val": plain, "bn": plain training images in a fixed order for BN re-estimation}.
    The test set is deliberately not here: cifar_test_loader() is for the one final report."""
    from torchvision import datasets, transforms as T
    tf = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()] if aug != "none" else []
    if aug == "autoaug":
        tf.append(T.AutoAugment(T.AutoAugmentPolicy.CIFAR10))
    tf += [T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)] + ([Cutout(cutout)] if cutout else [])
    plain = T.Compose([T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
    ds_aug = datasets.CIFAR10(root, train=True, download=False, transform=T.Compose(tf))
    ds_plain = datasets.CIFAR10(root, train=True, download=False, transform=plain)
    perm = torch.randperm(len(ds_plain), generator=torch.Generator().manual_seed(CIFAR_SPLIT_SEED)).tolist()
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    if subset:
        tr_idx = tr_idx[:subset]
    S = torch.utils.data.Subset
    return {"train": DataLoader(S(ds_aug, tr_idx), batch, shuffle=True, num_workers=0, drop_last=True),
            "val": DataLoader(S(ds_plain, val_idx), 500, num_workers=0),
            "bn": DataLoader(S(ds_plain, perm[n_val:][:bn_images]), 256, num_workers=0)}


def cifar_test_loader(root):
    from torchvision import datasets, transforms as T
    te = datasets.CIFAR10(root, train=False, download=False,
                          transform=T.Compose([T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)]))
    return DataLoader(te, 500, num_workers=0)


@torch.no_grad()
def recalibrate_bn(model, loader, device, n_batches=40):
    """Re-estimate every BatchNorm's running mean/var with the model as it is now (e.g. hard gates), without
    touching any parameter.  Needed before folding thresholds: statistics gathered under the soft gate mixture
    do not describe the hardened network, and 13 layers of that mismatch took a gate VGG16 from 70% to 12%."""
    bns = [m for m in model.modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
    saved = [bn.momentum for bn in bns]
    for bn in bns:
        bn.reset_running_stats(); bn.momentum = None          # cumulative average over the batches below
    was_training = model.training
    model.train()
    for i, (x, _) in enumerate(loader):
        if i == n_batches:
            break
        model(x.to(device))
    for bn, mo in zip(bns, saved):
        bn.momentum = mo
    model.train(was_training)
    return min(n_batches, len(loader)) * loader.batch_size
