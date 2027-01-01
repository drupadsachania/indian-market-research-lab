import numpy as np, torch
def fit(Xa, ya, Xv, yv, Xt, kind="mlp", hid=48, seeds=2, ep=8, bs=4096, lr=3e-3, drop=.1):
    out = []; T = lambda a: torch.tensor(a, dtype=torch.float32); Xa, ya, Xv, yv = map(T, (Xa, ya, Xv, yv))
    for s in range(seeds):
        torch.manual_seed(s)
        if kind == "mlp": m = torch.nn.Sequential(torch.nn.Linear(Xa.shape[-1], hid), torch.nn.GELU(), torch.nn.Dropout(drop), torch.nn.Linear(hid, hid//2), torch.nn.GELU(), torch.nn.Linear(hid//2, 1)); f = lambda x: m(x)[:, 0]
        else: g = torch.nn.GRU(Xa.shape[-1], hid, batch_first=True); h = torch.nn.Linear(hid, 1); m = torch.nn.ModuleList([g, h]); f = lambda x: h(g(x)[0][:, -1])[:, 0]
        op = torch.optim.AdamW(m.parameters(), lr, weight_decay=.01); best = 9e9; bad = 0
        for e in range(ep):
            m.train()
            for q in torch.randperm(len(Xa)).split(bs): op.zero_grad(); l = ((f(Xa[q])-ya[q])**2).mean(); l.backward(); op.step()
            m.eval()
            with torch.no_grad(): v = np.mean([((f(a)-b)**2).mean().item() for a, b in zip(Xv.split(20000), yv.split(20000))])
            if v < best: best, bad, sd = v, 0, {k: w.clone() for k, w in m.state_dict().items()}
            else: bad += 1
            if bad >= 3: break
        m.load_state_dict(sd); m.eval()
        with torch.no_grad(): out.append(np.concatenate([f(T(a)).numpy() for a in np.array_split(Xt, max(1, len(Xt)//20000))]))
    return np.mean(out, 0)
