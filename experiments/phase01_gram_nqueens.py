"""GRAM P1 — does stochastic guidance beat deterministic recursion on a MULTI-SOLUTION task?
Task: 8-Queens, generated from a fixed empty init (unconditional). Same tiny shared-transition
recursive core, two modes: deterministic (TRM-style) vs GRAM (h = u + eps, eps~N(mu,sigma) + KL).
Trained to minimize expected attacking-pairs (an energy with many valid minima).
Prediction: deterministic collapses to ~1 distinct solution; GRAM covers multiple."""
import time, itertools, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
N, D, K, HEADS, KL_BETA = 8, 64, 8, 4, 1e-3

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
    def forward(self, x):
        a, _ = self.attn(x, x, x); x = self.n1(x + a)
        return self.n2(x + self.mlp(x))

class Reasoner(nn.Module):
    def __init__(self, gram=True):
        super().__init__()
        self.gram = gram
        self.row_emb = nn.Parameter(torch.randn(N, D) * 0.02)
        self.block = Block(D, HEADS)                       # shared transition
        self.guid = nn.Linear(D, 2*D) if gram else None    # -> mu, logvar
        self.head = nn.Linear(D, N)                        # col logits per row
    def forward(self, B, sample=True):
        z = self.row_emb.unsqueeze(0).expand(B, -1, -1).contiguous()
        kl = z.new_zeros(())
        for _ in range(K):
            u = self.block(z)                              # deterministic proposal u
            if self.gram:
                mu, logvar = self.guid(u).chunk(2, dim=-1)
                std = (0.5 * logvar).exp()
                eps = mu + (std * torch.randn_like(std) if sample else torch.zeros_like(std))
                z = u + eps                                # h = u + eps
                kl = kl + 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).sum(-1).mean()
            else:
                z = u
        return self.head(z), kl                            # logits [B,N,N], kl

def conflict_energy(P):                                    # P [B,N,N] soft col-dist per row
    cols = torch.arange(N, device=P.device)
    diff = (cols.view(-1, 1) - cols.view(1, -1)).abs()     # [N,N]
    e = P.new_zeros(P.shape[0])
    for i, j in itertools.combinations(range(N), 2):
        same = (P[:, i, :] * P[:, j, :]).sum(-1)           # same column
        mask = (diff == abs(i - j)).float()                # diagonal attack pattern
        diag = torch.einsum("bc,cd,bd->b", P[:, i, :], mask, P[:, j, :])
        e = e + same + diag
    return e

def valid(cols):
    for i in range(N):
        for j in range(i+1, N):
            if cols[i] == cols[j] or abs(i-j) == abs(cols[i]-cols[j]): return False
    return True

def evaluate(model, S=64):
    model.eval()
    with torch.no_grad():
        logits, _ = model(S, sample=True)
        boards = logits.argmax(-1).cpu().tolist()
    v = [tuple(b) for b in boards if valid(b)]
    return len(v)/S, len(set(v))

def run(gram, steps=1500, B=256, lr=2e-3):
    m = Reasoner(gram=gram).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    last_e = last_kl = 0.0
    for t in range(steps):
        m.train()
        logits, kl = m(B, sample=True)
        energy = conflict_energy(logits.softmax(-1)).mean()
        loss = energy + (KL_BETA * kl if gram else 0.0)
        opt.zero_grad(); loss.backward(); opt.step()
        last_e, last_kl = energy.item(), (kl.item() if gram else 0.0)
    vr, dv = evaluate(m, S=64)
    return last_e, last_kl, vr, dv

if __name__ == "__main__":
    t0 = time.time()
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    for gram in (False, True):
        e, kl, vr, dv = run(gram=gram)
        print(f"{("GRAM   " if gram else "TRM-det")}: energy={e:.3f} kl={kl:.3f} valid_rate@64={vr:.3f} distinct_valid@64={dv}")
    print(f"done in {time.time()-t0:.1f}s")
    print("PHASE01_DONE")
