"""
Run:
    python arda.py --fold 0
    python arda.py --fold 1
    python arda.py --fold both
"""

import argparse
import glob
import os
import random
from collections import defaultdict

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.utils.data import DataLoader, Dataset


NUM_CLASSES = 12
FINE_IDS = [0, 2, 3, 7] 
FINE_to_local = {g: i for i, g in enumerate(FINE_IDS)}

class SSeq(Dataset):
    def __init__(self, files, T=40, augment=False):
        self.files = files
        self.T = T
        self.augment = augment
        self.meta = []
        for f in files:
            g, s, _ = map(int, os.path.basename(f)[:-3].split('_'))
            self.meta.append((g, s))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        g, s = self.meta[idx]
        with h5py.File(path, 'r') as h:
            ch = np.stack([np.asarray(h[f'ch{c}']) for c in range(4)], axis=0)
        ch = ch.reshape(4,ch.shape[1], 32, 32)
        T_full = ch.shape[1]

        if T_full >= self.T:
            start = (np.random.randint(0, T_full- self.T + 1) if self.augment else (T_full -self.T) // 2)
            ch = ch[:, start:start + self.T]
        else:
            pad = self.T - T_full
            ch = np.pad(ch,((0, 0),(0, pad),(0, 0),(0, 0)),mode = 'constant')
        x = torch.from_numpy(ch).permute(1,0,2, 3).contiguous().float()
        return x, g, s


class FineFrames(Dataset):
    def __init__(self, files, max_frames_per_file=20):
        self.frames = []
        self.cache = {}
        for f in files:
            g, _s, _i = map(int, os.path.basename(f)[:-3].split('_'))
            if g not in FINE_to_local:
                continue
            with h5py.File(f, 'r') as h:
                T_full = h['ch0'].shape[0]
            step = max(1, T_full // max_frames_per_file)
            for t in range(0, T_full, step):
                self.frames.append((f, t, FINE_to_local[g]))

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        path, t, y = self.frames[idx]
        if path not in self.cache:
            with h5py.File(path, 'r') as h:
                arr = np.stack([np.asarray(h[f'ch{c}']) for c in range(4)], axis=0)
            arr = arr.reshape(4, arr.shape[1], 32, 32)
            self.cache[path] = arr
        frame = self.cache[path][:, t]
        return torch.from_numpy(frame).float(), y


def two_fold_split(root, fold):
    files = sorted(glob.glob(os.path.join(root, '*.h5')))
    by_sub = defaultdict(list)
    for f in files:
        s = int(os.path.basename(f).split('_')[1])
        by_sub[s].append(f)
    subs = sorted(by_sub.keys())
    half = len(subs) // 2
    if fold == 0:
        tr_subs, te_subs = subs[:half], subs[half:]
    else:
        tr_subs, te_subs = subs[half:], subs[:half]
    tr = [f for s in tr_subs for f in by_sub[s]]
    te = [f for s in te_subs for f in by_sub[s]]
    return tr, te, tr_subs, te_subs

class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_o):
        return -ctx.lam * grad_o, None


def grad_reverse(x, lam=1.0):
    return GradReverse.apply(x, lam)


class FrameCNN(nn.Module):
    def __init__(self, in_ch=4, feat=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, feat)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


class Encoder(nn.Module):
    def __init__(self, feat=128, hid=128):
        super().__init__()
        self.frame = FrameCNN(4, feat)
        self.gru = nn.GRU(feat, hid, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(hid * 2, hid)

    def forward(self, seq):
        B, T = seq.shape[:2]
        f = self.frame(seq.reshape(B * T, 4, 32, 32)).reshape(B, T, -1)
        out, _ = self.gru(f)
        return self.proj(out.mean(1))


class Classifier(nn.Module):
    def __init__(self, hid=128, n_cls=NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hid, n_cls),
        )

    def forward(self, z):
        return self.net(z)


class SubDisc(nn.Module):
    def __init__(self, hid=128, n_sub=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, n_sub),
        )

    def forward(self, z):
        return self.net(z)


class FrameG(nn.Module):
    def __init__(self, z_dim=64, n_cls=4):
        super().__init__()
        self.z_dim = z_dim
        self.emb = nn.Embedding(n_cls, 32)
        self.fc = nn.Linear(z_dim + 32, 256 * 4 * 4)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64),  nn.ReLU(),
            nn.ConvTranspose2d(64, 4, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, z, y):
        h = torch.cat([z, self.emb(y)], dim=1)
        return self.up(self.fc(h).view(-1, 256, 4, 4))


class FrameD(nn.Module):
    def __init__(self, n_cls=4):
        super().__init__()
        self.emb = nn.Embedding(n_cls, 32)
        self.cnn = nn.Sequential(
            nn.Conv2d(4, 64, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = nn.Linear(256 * 4 * 4 + 32, 1)

    def forward(self, x, y):
        h = self.cnn(x).flatten(1)
        return self.fc(torch.cat([h, self.emb(y)], dim=1))

def focal_ce(logits, target, weight=None, gamma=2.0):
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    pt = p.gather(1, target[:, None]).squeeze(1).clamp_(1e-8, 1.0)
    logpt = logp.gather(1, target[:, None]).squeeze(1)
    w = torch.ones_like(pt) if weight is None else weight[target]
    return (-w * (1.0 - pt).pow(gamma) * logpt).mean()


def cross_entropy_m(logits, target):
    logp = F.log_softmax(logits, dim=-1)
    return -logp.gather(1, target[:, None]).squeeze(1).mean()


def gradient_penalty(D, real, fake, y, lam=10.0):
    eps = torch.rand(real.size(0), 1, 1, 1, device=real.device)
    inter = (eps * real + (1.0 - eps) * fake).requires_grad_(True)
    d_inter = D(inter, y)
    grads = torch.autograd.grad(
        outputs=d_inter.sum(), inputs=inter,
        create_graph=True, retain_graph=True,
    )[0]
    return ((grads.flatten(1).norm(2, dim=1) - 1.0) ** 2).mean() * lam


def train_gan(G, D, loader, device, epochs=10, n_critic=3, lr=1e-4):
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    optD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.9))
    G.train(); D.train()
    step = 0
    for ep in range(epochs):
        for real, y in loader:
            real = real.to(device); y = y.to(device)
            B = real.size(0)
            z = torch.randn(B, G.z_dim, device=device)
            with torch.no_grad():
                fake = G(z, y)
            d_real = D(real, y).mean()
            d_fake = D(fake, y).mean()
            gp = gradient_penalty(D, real, fake, y)
            d_loss = d_fake - d_real + gp
            optD.zero_grad(); d_loss.backward(); optD.step()
            if step % n_critic == 0:
                z = torch.randn(B, G.z_dim, device=device)
                fake = G(z, y)
                g_loss = -D(fake, y).mean()
                optG.zero_grad(); g_loss.backward(); optG.step()
            step += 1
        print(f"  [GAN ep {ep+1}/{epochs}] D={d_loss.item():.3f} "
              f"G={g_loss.item():.3f}")
    return G, D


@torch.no_grad()
def synth_s(G, T, n, device):
    G.eval()
    local_y = torch.randint(0, len(FINE_IDS), (n,), device=device)
    z_a = torch.randn(n, G.z_dim, device=device)
    z_b = torch.randn(n, G.z_dim, device=device)
    seqs = []
    for t in range(T):
        a = t / max(T - 1, 1)
        z_t = (1.0 - a) * z_a + a * z_b
        seqs.append(G(z_t, local_y))
    seq = torch.stack(seqs, dim=1)
    real_y = torch.tensor([FINE_IDS[i] for i in local_y.tolist()], device = device, dtype=torch.long)
    return seq, real_y

def class_weights(train_files, device):
    counts = np.zeros(NUM_CLASSES)
    for f in train_files:
        g = int(os.path.basename(f).split('_')[0])
        counts[g] += 1
    w = counts.sum() / (NUM_CLASSES * np.maximum(counts, 1))
    for g in FINE_IDS:
        w[g] *= 1.5
    return torch.tensor(w / w.mean(), dtype=torch.float32, device = device)

def remap_subjects(subs):
    uniq = sorted(set(subs))
    return {s: i for i, s in enumerate(uniq)}, len(uniq)


def evaluate(E, C, loader, device, n_cls=NUM_CLASSES):
    E.eval(); C.eval()
    correct = np.zeros(n_cls); total = np.zeros(n_cls)
    overall_c = overall_t = 0
    with torch.no_grad():
        for x, y, _s in loader:
            x = x.to(device); y = y.to(device)
            z = E(x)
            pred = C(z).argmax(1)
            for yi, pi in zip(y.tolist(), pred.tolist()):
                total[yi] += 1
                if yi == pi:
                    correct[yi] += 1
            overall_c += (pred == y).sum().item()
            overall_t += y.numel()
    per_cls = correct / np.maximum(total, 1)
    return overall_c / overall_t, per_cls, total

def train_main(E, C, Ds, G, loader_tr, loader_te, sub_map, n_sub, device, epochs=20, w_cls=None, lam_dann_max=1.0, n_synth=8, T=40, warmup=0):
    optE = torch.optim.Adam(E.parameters(), lr=2e-4)
    optC = torch.optim.Adam(C.parameters(), lr=2e-4)
    optD = torch.optim.Adam(Ds.parameters(), lr=2e-4)
    n_iter_post = max(epochs - warmup, 1) * max(len(loader_tr), 1)
    step = 0
    for ep in range(epochs):
        E.train(); C.train(); Ds.train()
        in_warmup = ep < warmup
        for x, y, s in loader_tr:
            if in_warmup:
                lam = 0.0
            else:
                p = step / max(n_iter_post - 1, 1)
                lam = lam_dann_max * (2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)
                step += 1

            x = x.to(device)
            y = y.to(device)
            s = torch.tensor([sub_map[int(si)] for si in s.tolist()], device = device, dtype=torch.long)

            use_synth = (G is not None) and (n_synth > 0) and (not in_warmup)
            if use_synth:
                with torch.no_grad():
                    syn_x, syn_y = synth_s(G, T, n_synth, device)
                x_all = torch.cat([x, syn_x], 0)
                y_all = torch.cat([y, syn_y], 0)
            else:
                x_all, y_all = x, y

            z = E(x_all)
            logits_c = C(z)
            loss_cls = focal_ce(logits_c, y_all, weight = w_cls, gamma=2.0)
            B_real = x.size(0)
            z_real = z[:B_real]
            z_rev = grad_reverse(z_real, lam)
            logits_s = Ds(z_rev)
            loss_sub = cross_entropy_m(logits_s, s)

            loss = loss_cls + loss_sub
            optE.zero_grad(); optC.zero_grad(); optD.zero_grad()
            loss.backward()
            optE.step(); optC.step(); optD.step()

        acc, per_cls, totals = evaluate(E, C, loader_te, device)
        fine_acc = np.mean([per_cls[g] for g in FINE_IDS
                            if totals[g] > 0])
        print(f"[ep {ep+1:02d}/{epochs}] lam={lam:.2f}  "
              f"L_cls={loss_cls.item():.3f}  L_sub={loss_sub.item():.3f}  "
              f"test_acc={acc:.3f}  fine_acc={fine_acc:.3f}")
    return acc, per_cls, totals


GESTURE_NAMES = ['pinch_index', 'palm_tilt', 'finger_slide', 'pinch_pinky', 'slow_swipe', 'swipe', 'call', 'finger_rub', 'circle', 'palm_hold', 'push', 'no_gesture']

def run_one_fold(args, fold):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    print('device:', device, ' use_dann:', not args.no_dann, ' use_gan:', not args.no_gan)

    train_files, test_files, tr_subs, te_subs = two_fold_split(args.root, fold)
    if args.limit > 0 and len(train_files) > args.limit:
        rng = np.random.RandomState(args.seed)
        idx = rng.permutation(len(train_files))[:args.limit]
        train_files = [train_files[i] for i in sorted(idx)]
    if args.test_limit > 0 and len(test_files) > args.test_limit:
        rng = np.random.RandomState(args.seed + 1)
        idx = rng.permutation(len(test_files))[:args.test_limit]
        test_files = [test_files[i] for i in sorted(idx)]
    print(f"train subjects: {tr_subs}  ({len(train_files)} files)")
    print(f"test  subjects: {te_subs}  ({len(test_files)} files)")

    sub_map, n_sub = remap_subjects([int(os.path.basename(f).split('_')[1]) for f in train_files])
    G = None
    if not args.no_gan and args.gan_epochs > 0:
        print("\n-- Phase 1: training conditional WGAN-GP on fine-grained frames --")
        fine_ds = FineFrames(train_files, max_frames_per_file=20)
        print(f"  fine-grained frames: {len(fine_ds)}")
        if len(fine_ds) >= args.gan_batch:
            fine_loader = DataLoader(fine_ds, batch_size = args.gan_batch, shuffle=True, num_workers = args.workers, drop_last=True)
            G = FrameG(z_dim=64, n_cls=len(FINE_IDS)).to(device)
            D = FrameD(n_cls=len(FINE_IDS)).to(device)
            train_gan(G, D, fine_loader, device, epochs = args.gan_epochs)
    else:
        print("\n-- Phase 1: SKIPPED (no_gan / gan_epochs=0) --")

    print("\n-- Phase 2: classifier"
          f"{' + DANN' if not args.no_dann else ''}"
          f"{' + GAN-aug' if G is not None else ''} --")
    train_ds = SSeq(train_files, T=args.T, augment=True)
    test_ds  = SSeq(test_files,  T=args.T, augment=False)
    tr_loader = DataLoader(train_ds, batch_size = args.batch, shuffle = True, num_workers = args.workers, drop_last=True)
    te_loader = DataLoader(test_ds,  batch_size = args.batch, shuffle = False, num_workers = args.workers)

    E = Encoder().to(device)
    C = Classifier(n_cls=NUM_CLASSES).to(device)
    Ds = SubDisc(n_sub=n_sub).to(device)
    w = class_weights(train_files, device) if not args.no_focal else None

    n_synth = args.n_synth if G is not None else 0
    lam_max = 0.0 if args.no_dann else args.lam_dann

    acc, per_cls, totals = train_main(
        E, C, Ds, G, tr_loader, te_loader,
        sub_map, n_sub, device,
        epochs=args.epochs, w_cls=w, n_synth=n_synth, T=args.T,
        lam_dann_max=lam_max, warmup=args.warmup,
    )

    fine_mean = np.mean([per_cls[g] for g in FINE_IDS if totals[g] > 0])
    print(f"  mean accuracy: {fine_mean:.4f}")
    return acc, per_cls, totals


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='SoliData/dsp')
    p.add_argument('--fold', default='both', choices=['0', '1', 'both'])
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--gan_epochs', type=int, default=10)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--gan_batch', type=int, default=64)
    p.add_argument('--T', type=int, default=40)
    p.add_argument('--n_synth', type=int, default=8)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no_dann',  action='store_true')
    p.add_argument('--no_gan',   action='store_true')
    p.add_argument('--no_focal', action='store_true')
    p.add_argument('--lam_dann', type=float, default=1.0)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--limit',    type=int, default=0)
    p.add_argument('--test_limit', type=int, default=0)
    p.add_argument('--name', default='full')
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    folds = [0, 1] if args.fold == 'both' else [int(args.fold)]
    results = []
    for f in folds:
        results.append(run_one_fold(args, f))

    if len(results) > 1:
        accs = [r[0] for r in results]
        per_cls_stack = np.stack([r[1] for r in results])
        total_stack = np.stack([r[2] for r in results])
        per_cls_mean = (per_cls_stack * (total_stack > 0)).sum(0) / np.maximum((total_stack > 0).sum(0), 1)
        print(f"overall accuracy: {np.mean(accs):.4f}")
        fine_mean = np.mean([per_cls_mean[g] for g in FINE_IDS])
        print(f"mean fine-grained accuracy: {fine_mean:.4f}")

if __name__ == '__main__':
    main()