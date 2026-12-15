"""uncert.py - uncertainty methods (Phase 1 M09 methods) on a small Crop36 classifier, S check.

    python p1/uncert.py --method ensembles   # ensembles | mcdropout | odin | conformal
Classifier: the fdnet CNN trained on the 10 Fashion classes only (letters = out-of-distribution).
  ensembles   5 independently seeded networks, predictive entropy (Lakshminarayanan et al. 2017)
  mcdropout   dropout 0.3 before the head kept on at test time, 20 samples, entropy (Gal & Ghahramani 2016)
  odin        temperature 1000 + input perturbation 0.0014, max softmax (Liang et al. 2018)
  conformal   split conformal prediction, alpha 0.1, score 1 - p(true class) (Vovk / Angelopoulos & Bates)
Pass: OOD AUROC (fashion vs letters) > 0.6 for the first three (single-model max-softmax AUROC in the notes);
conformal: empirical coverage within 0.03 of 0.90 on held-out in-distribution crops.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FDNet, Run, auroc, device, load_crops, seed_all  # noqa: E402


def train(xn, yn, dev, seed, drop=0.0, epochs=4):
    torch.manual_seed(seed)
    m = FDNet(10).to(dev)
    if drop:
        m.head = nn.Sequential(nn.Dropout(drop), m.head)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    losses = []
    for _ in range(epochs):
        perm = torch.randperm(len(xn), device=dev)
        for i in range(0, len(xn), 256):
            j = perm[i:i + 256]
            loss = F.cross_entropy(m(xn[j]), yn[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
    return m.eval(), losses


def probs(m, x, mc=False):
    if mc:
        for mod in m.modules():
            if isinstance(mod, nn.Dropout):
                mod.train()
    with torch.no_grad():
        return torch.cat([F.softmax(m(x[i:i + 2000]), 1) for i in range(0, len(x), 2000)])


def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["ensembles", "mcdropout", "odin", "conformal"])
    a = ap.parse_args()
    seed_all()
    dev = device()
    data, meta = load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    ids = torch.tensor([meta["classes"].index(c) for c in meta["normal_classes"]], device=dev)
    remap = torch.full((36,), -1, device=dev, dtype=torch.long)
    remap[ids] = torch.arange(len(ids), device=dev)
    ntr = torch.isin(ytr, ids)
    xn, yn = xtr[ntr], remap[ytr[ntr]]
    ood = (~torch.isin(yte, ids)).long().cpu().numpy()
    run = Run(f"unc_{a.method}", "UNCERT", "S-method", 60)
    base, losses = train(xn, yn, dev, 777, drop=0.3 if a.method == "mcdropout" else 0.0)
    for k, l in enumerate(losses[::10]):
        run.log(k * 10, loss=l)
    msp = auroc((-probs(base, xte).max(1).values).cpu().numpy(), ood)
    if a.method == "conformal":
        nte = torch.isin(yte, ids)
        xi, yi = xte[nte], remap[yte[nte]]
        g = torch.Generator(device="cpu").manual_seed(777)
        perm = torch.randperm(len(xi), generator=g).to(dev)
        cal, tst = perm[: len(xi) // 2], perm[len(xi) // 2:]
        p = probs(base, xi)
        s = 1 - p[cal, yi[cal]]
        n = len(cal)
        q = torch.quantile(s, min(1.0, (n + 1) * 0.9 / n))
        sets = (1 - p[tst]) <= q
        cov = sets[torch.arange(len(tst)), yi[tst]].float().mean().item()
        size = sets.sum(1).float().mean().item()
        ok = abs(cov - 0.9) < 0.03
        return run.finish("pass" if ok else "fail", "coverage at target" if ok else "coverage off target",
                          "coverage", cov, 0.9, f"mean set size {size:.2f} of 10 classes; calibration {n}")
    if a.method == "ensembles":
        ms = [base] + [train(xn, yn, dev, 777 + k)[0] for k in range(1, 5)]
        score = entropy(torch.stack([probs(m, xte) for m in ms]).mean(0))
    elif a.method == "mcdropout":
        score = entropy(torch.stack([probs(base, xte, mc=True) for _ in range(20)]).mean(0))
    else:
        xs = xte.clone().requires_grad_(True)
        out = []
        for i in range(0, len(xs), 1000):
            xb = xte[i:i + 1000].clone().requires_grad_(True)
            lo = base(xb) / 1000
            loss = F.cross_entropy(lo, lo.argmax(1))
            loss.backward()
            xp = xb - 0.0014 * xb.grad.sign()
            with torch.no_grad():
                out.append(F.softmax(base(xp) / 1000, 1).max(1).values)
        score = -torch.cat(out)
    v = auroc(score.detach().cpu().numpy(), ood)
    ok = v > 0.6
    run.finish("pass" if ok else "fail", "OOD detected above 0.6" if ok else "OOD AUROC not above 0.6", "OOD AUROC",
               v, 0.5, f"single-model max-softmax AUROC {msp:.3f}")


if __name__ == "__main__":
    main()
