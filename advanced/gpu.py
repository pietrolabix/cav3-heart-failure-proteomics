"""GPU (MPS / CUDA) engines: batched PLS1 / OPLS cross-validation with permutations in the batch dimension
(same idea as the user's run_gpu_pls_cv_batch in foxo/9-res3.py), signed TOM, batched correlations, RWR."""
import numpy as np
import torch
from tqdm.auto import tqdm

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
DT = torch.float32
print(f"[*] GPU engine on: {DEVICE}", flush=True)


def T(a):
    if torch.is_tensor(a):
        return a.to(device=DEVICE, dtype=DT)
    return torch.as_tensor(np.asarray(a, dtype=np.float32), dtype=DT, device=DEVICE)


def _std_train(Xtr, Xte):
    mu = Xtr.mean(0)
    sd = Xtr.std(0, unbiased=False)
    sd = torch.where(sd == 0, torch.ones_like(sd), sd)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def pls1_cv(X, Y, folds, max_comp=2, desc=None):
    """Batched NIPALS PLS1 cross-validation.

    X: (N, p) shared design; Y: (B, N) responses (row 0 = observed, rows 1.. = permutations).
    folds: list of (train_idx, test_idx). Returns out-of-fold predictions (C, B, N) as a torch tensor.
    """
    X, Y = T(X), T(Y)
    B, N = Y.shape
    pred = torch.zeros((max_comp, B, N), dtype=DT, device=DEVICE)
    it = tqdm(folds, desc=desc, leave=False) if desc else folds
    for tr, te in it:
        tr_t = torch.as_tensor(tr, device=DEVICE)
        te_t = torch.as_tensor(te, device=DEVICE)
        Xtr, Xte = _std_train(X[tr_t], X[te_t])
        Xk = Xtr.unsqueeze(0).expand(B, -1, -1).clone()
        Xt = Xte.unsqueeze(0).expand(B, -1, -1).clone()
        ytr = Y[:, tr_t]
        ym = ytr.mean(1, keepdim=True)
        yk = ytr - ym
        acc = ym.expand(-1, len(te)).clone()
        for c in range(max_comp):
            w = torch.einsum("bnp,bn->bp", Xk, yk)
            w = w / w.norm(dim=1, keepdim=True).clamp_min(1e-12)
            t = torch.einsum("bnp,bp->bn", Xk, w)
            tt = (t * t).sum(1, keepdim=True).clamp_min(1e-12)
            p = torch.einsum("bnp,bn->bp", Xk, t) / tt
            q = (yk * t).sum(1, keepdim=True) / tt
            Xk = Xk - t.unsqueeze(2) * p.unsqueeze(1)
            yk = yk - q * t
            tte = torch.einsum("bnp,bp->bn", Xt, w)
            Xt = Xt - tte.unsqueeze(2) * p.unsqueeze(1)
            acc = acc + q * tte
            pred[c][:, te_t] = acc
    return pred


def q2_from_pred(pred, Y):
    Y = T(Y)
    ss = ((Y - Y.mean(1, keepdim=True)) ** 2).sum(1)
    return (1 - ((pred - Y.unsqueeze(0)) ** 2).sum(2) / ss.unsqueeze(0)).T.cpu().numpy()  # (B, C)


def opls_cv(X, Y, folds, n_orth=1, desc=None):
    """Batched OPLS (1 predictive + n_orth orthogonal) cross-validation; returns predictions (B, N)."""
    X, Y = T(X), T(Y)
    B, N = Y.shape
    pred = torch.zeros((B, N), dtype=DT, device=DEVICE)
    it = tqdm(folds, desc=desc, leave=False) if desc else folds
    for tr, te in it:
        tr_t, te_t = torch.as_tensor(tr, device=DEVICE), torch.as_tensor(te, device=DEVICE)
        Xtr, Xte = _std_train(X[tr_t], X[te_t])
        Xk = Xtr.unsqueeze(0).expand(B, -1, -1).clone()
        Xt = Xte.unsqueeze(0).expand(B, -1, -1).clone()
        ytr = Y[:, tr_t]
        ym = ytr.mean(1, keepdim=True)
        yk = ytr - ym
        w = torch.einsum("bnp,bn->bp", Xk, yk)
        w = w / w.norm(dim=1, keepdim=True).clamp_min(1e-12)
        for _ in range(n_orth):
            t = torch.einsum("bnp,bp->bn", Xk, w)
            p = torch.einsum("bnp,bn->bp", Xk, t) / (t * t).sum(1, keepdim=True).clamp_min(1e-12)
            wo = p - (w * p).sum(1, keepdim=True) * w
            wo = wo / wo.norm(dim=1, keepdim=True).clamp_min(1e-12)
            to = torch.einsum("bnp,bp->bn", Xk, wo)
            po = torch.einsum("bnp,bn->bp", Xk, to) / (to * to).sum(1, keepdim=True).clamp_min(1e-12)
            Xk = Xk - to.unsqueeze(2) * po.unsqueeze(1)
            tot = torch.einsum("bnp,bp->bn", Xt, wo)
            Xt = Xt - tot.unsqueeze(2) * po.unsqueeze(1)
        t = torch.einsum("bnp,bp->bn", Xk, w)
        c = (yk * t).sum(1, keepdim=True) / (t * t).sum(1, keepdim=True).clamp_min(1e-12)
        pred[:, te_t] = torch.einsum("bnp,bp->bn", Xt, w) * c + ym
    return pred


def batched_auc(pred, y):
    """AUC of each row of pred (B, N) against binary labels y (B, N) via rank statistic."""
    pred, y = T(pred), T(y)
    ranks = pred.argsort(1).argsort(1).to(DT) + 1
    n1 = y.sum(1)
    n0 = y.shape[1] - n1
    return (((ranks * y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)).cpu().numpy()


def corr_rows(A):
    """Pearson correlation between rows of A (genes x samples) on GPU; returns torch (G, G)."""
    A = T(A)
    A = A - A.mean(1, keepdim=True)
    A = A / A.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return A @ A.T


def signed_tom_gpu(expr, beta):
    r = corr_rows(expr)
    r.fill_diagonal_(1.0)
    adj = (0.5 * (1.0 + r)) ** beta
    adj.fill_diagonal_(0.0)
    L = adj @ adj
    k = adj.sum(1)
    kmin = torch.minimum(k.unsqueeze(0), k.unsqueeze(1))
    tom = (L + adj) / (kmin + 1.0 - adj)
    tom.fill_diagonal_(1.0)
    tom = (tom + tom.T) / 2
    return adj.cpu().numpy().astype(np.float64), tom.cpu().numpy().astype(np.float64)


def scale_free_fit_gpu(expr, powers=range(1, 21), nbreaks=10):
    from scipy import stats
    import pandas as pd
    r = corr_rows(expr)
    r.fill_diagonal_(1.0)
    base = 0.5 * (1.0 + r)
    rows = []
    for b in tqdm(list(powers), desc="soft-threshold", leave=False):
        a = base ** b
        a.fill_diagonal_(0.0)
        k = a.sum(1).cpu().numpy()
        hist, edges = np.histogram(k, bins=nbreaks)
        mids = 0.5 * (edges[1:] + edges[:-1])
        ok = hist > 0
        slope, _, rv, _, _ = stats.linregress(np.log10(mids[ok]), np.log10(hist[ok] / hist.sum()))
        rows.append({"power": b, "signed_R2": -np.sign(slope) * rv ** 2, "slope": slope, "mean_k": k.mean()})
    return pd.DataFrame(rows)


def rwr(W, p0, restart=0.3, n_iter=200):
    W, p0 = T(W), T(p0)
    p = p0.clone()
    for _ in range(n_iter):
        p_new = (1 - restart) * (W @ p) + restart * p0
        if (p_new - p).abs().sum() < 1e-9:
            p = p_new
            break
        p = p_new
    return p.cpu().numpy()


def two_block_loo_corr(H, P, perms):
    """LOO-validated first PLS-SVD latent correlation, batched over row permutations of P.

    Uses the kernel trick: leading singular pair of Ht' Pt from the n x n matrices Kh Kp (power iteration).
    perms: (B, N) index array (row 0 = identity). Returns (B,) correlations.
    """
    H = T(H)
    P0 = T(P)
    perms = torch.as_tensor(perms, device=DEVICE)
    B, N = perms.shape
    P = P0[perms]  # (B, N, q)
    t_out = torch.zeros((B, N), dtype=DT, device=DEVICE)
    s_out = torch.zeros((B, N), dtype=DT, device=DEVICE)
    for i in tqdm(range(N), desc="2B-PLS LOO", leave=False):
        tr = torch.as_tensor([j for j in range(N) if j != i], device=DEVICE)
        Htr, Hte = _std_train(H[tr], H[i:i + 1])
        Ptr = P[:, tr]
        mu = Ptr.mean(1, keepdim=True)
        sd = Ptr.std(1, unbiased=False, keepdim=True)
        sd = torch.where(sd == 0, torch.ones_like(sd), sd)
        Ptr = (Ptr - mu) / sd
        Pte = (P[:, i:i + 1] - mu) / sd
        Kh = Htr @ Htr.T  # (n-1, n-1)
        Kp = Ptr @ Ptr.transpose(1, 2)  # (B, n-1, n-1)
        M = Kh.unsqueeze(0) @ Kp
        z = torch.ones((B, N - 1, 1), dtype=DT, device=DEVICE)
        for _ in range(100):
            z = M @ z
            z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-20)
        u_proj = (Hte @ Htr.T).unsqueeze(0) @ (Kp @ z)  # x_i Ht' Kp z
        v_proj = Pte @ Ptr.transpose(1, 2) @ z  # y_i Pt' z
        t_out[:, i] = u_proj.squeeze()
        s_out[:, i] = v_proj.squeeze()
    t = t_out - t_out.mean(1, keepdim=True)
    s = s_out - s_out.mean(1, keepdim=True)
    return ((t * s).sum(1) / (t.norm(dim=1) * s.norm(dim=1)).clamp_min(1e-12)).cpu().numpy()


def soft(x, lam):
    return torch.sign(x) * torch.clamp(x.abs() - lam, min=0)


def keep_top(w, keep):
    if keep >= w.shape[0]:
        return w
    thr = torch.sort(w.abs())[0][-keep - 1]
    return soft(w, thr)
