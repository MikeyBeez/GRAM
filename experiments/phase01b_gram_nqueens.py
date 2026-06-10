"""GRAM P1b — 8-Queens, fixing P1s no-commitment failure.
Adds temperature annealing + entropy penalty so the soft per-row distributions
commit to actual placements; more steps; higher lr. Same det-vs-GRAM comparison.
Prediction: deterministic finds ~1 valid board (collapse); GRAM covers several."""
import time, itertools, math, torch, torch.nn as nn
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
        self.block = Block(D, HEADS)
        self.guid = nn.Linear(D, 2*D) if gram else None
        self.head = nn.Linear(D, N)
    def forward(self, B, sample=True):
        z = self.row_emb.unsqueeze(0).expand(B, -1, -1).contiguous()
        kl = z.new_zeros(())
        for _ in range(K):
            u = self.block(z)
            if self.gram:
                mu, logvar = self.guid(u).chunk(2, dim=-1)
                std = (0.5 * logvar).exp()
                eps = mu + (std * torch.randn_like(std) if sample else torch.zeros_like(std))
                z = u + eps
                kl = kl + 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).sum(-1).mean()
            else:
                z = u
        return self.head(z), kl

def energy_from_P(P):
    cols = torch.arange(N, device=P.device)
    diff = (cols.view(-1, 1) - cols.view(1, -1)).abs()
    e = P.new_zeros(P.shape[0])
    for i, j in itertools.combinations(range(N), 2):
        same = (P[:, i, :] * P[:, j, :]).sum(-1)
        mask = (diff == abs(i - j)).float()
        diag = torch.einsum("bc,cd,bd->b", P[:, i, :], mask, P[:, j, :])
        e = e + same + diag
    return e

def valid(cols):
    for i in range(N):
        for j in range(i+1, N):
            if cols[i] == cols[j] or abs(i-j) == abs(cols[i]-cols[j]): return False
    return True

def evaluate(model, S=128):
    model.eval()
    with torch.no_grad():
        logits, _ = model(S, sample=True)
        boards = logits.argmax(-1).cpu().tolist()
    v = [tuple(b) for b in boards if valid(b)]
    return len(v)/S, len(set(v))

def run(gram, steps=4000, B=256, lr=3e-3, tag=""):
    m = Reasoner(gram=gram).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    for t in range(steps):
        m.train()
        temp = max(0.25, 1.0 - 0.75 * t / steps)          # anneal: sharpen over time
        ent_beta = 0.05 * min(1.0, t / (steps * 0.5))      # ramp commitment pressure
        logits, kl = m(B, sample=True)
        P = (logits / temp).softmax(-1)
        energy = energy_from_P(P).mean()
        ent = -(P * (P + 1e-9).log()).sum(-1).mean()        # penalize high entropy -> commit
        loss = energy + ent_beta * ent + (KL_BETA * kl if gram else 0.0)
        opt.zero_grad(); loss.backward(); opt.step()
        if t % 800 == 0 or t == steps - 1:
            vr, dv = evaluate(m)
            print(f"  [{tag}] step {t:4d} temp={temp:.2f} energy={energy.item():.3f} ent={ent.item():.3f} kl={(kl.item() if gram else 0):.3f} valid@128={vr:.3f} distinct={dv}", flush=True)
    vr, dv = evaluate(m)
    return energy.item(), (kl.item() if gram else 0.0), vr, dv

if __name__ == "__main__":
    t0 = time.time()
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)
    res = {}
    for gram in (False, True):
        tag = "GRAM" if gram else "DET"
        e, kl, vr, dv = run(gram=gram, tag=tag)
        res[tag] = (e, kl, vr, dv)
        print(f"{tag:7s} FINAL: energy={e:.3f} kl={kl:.3f} valid_rate@128={vr:.3f} distinct_valid@128={dv}", flush=True)
    print(f"done in {time.time()-t0:.1f}s", flush=True)
    print("PHASE01B_DONE", flush=True)
