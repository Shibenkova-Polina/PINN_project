"""v8: карта условий полезности физики на синтетических данных (предрегистрация: results/preregistration/v8_synthetic_conditions.md).

Синтетика проверяет условия, НЕ доказывает результаты на реальных скважинах.
"""
import itertools, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
import numpy as np, pandas as pd, torch
from scipy.optimize import least_squares
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

torch.set_num_threads(2)
DB = 0.2159
LOG = os.path.join(ROOT, "results", "logs")
HILL = dict(c=2.269, g=0.382, a=0.925, lw=2.192)   # параметры генератора; происхождение (подгонка на Volve) не подтверждено логами v6
WOB_LO, WOB_HI, RPM_LO, RPM_HI = 40.0, 200.0, 60.0, 180.0
Q50, Q85 = 120.0, 170.0


def log_rop_hill(wob, rpm, p=HILL):
    x = wob / DB
    return p["c"] + p["g"] * np.log(rpm) + p["a"] * np.log(x) - np.log(x ** p["a"] + np.exp(p["lw"]))


_REF = np.random.default_rng(0)
_RW, _RR = _REF.uniform(WOB_LO, WOB_HI, 20000), _REF.uniform(RPM_LO, RPM_HI, 20000)
# Неверная истина (поправка 1): вогнутость по log(WOB), падение ROP при высокой нагрузке.
# Не принадлежит Hill-семейству; константа совпадает со средним Hill-законом на эталонной выборке.
def _concave_core(wob, rpm):
    lx = np.log(wob / DB)
    return 0.382 * np.log(rpm) + 0.9 * lx - 0.075 * lx ** 2
C_CONCAVE = float(np.mean(log_rop_hill(_RW, _RR)) - np.mean(_concave_core(_RW, _RR)))


def log_rop_true(wob, rpm, misspec):
    if misspec == 0:
        return log_rop_hill(wob, rpm)
    return C_CONCAVE + _concave_core(wob, rpm)


def draw(n, rng, lo=WOB_LO, hi=WOB_HI):
    return rng.uniform(lo, hi, n), rng.uniform(RPM_LO, RPM_HI, n)


def fit_law_np(wob, rpm, logrop):
    x = wob / DB
    def res(p):
        c, g, a, lw = p
        return c + g * np.log(rpm) + a * np.log(x) - np.log(x ** a + np.exp(lw)) - logrop
    return least_squares(res, [0, 0.5, 1.0, 0.0],
                         bounds=([-50, 0, 0.05, -20], [50, 1.5, 3, 20])).x


def law_t(p, wob, rpm):
    c, g, a, lw = p
    x = wob / DB
    return c + g * torch.log(rpm) + a * torch.log(x) - torch.log(x ** a + torch.exp(lw))


class Net(torch.nn.Module):
    def __init__(self, base=None):
        super().__init__()
        self.base = base  # тензор параметров закона (фиксирован) или None
        self.f = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(),
                                     torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
        torch.nn.init.zeros_(self.f[-1].weight); torch.nn.init.zeros_(self.f[-1].bias)

    def forward(self, z, wob, rpm):
        out = self.f(z).squeeze(-1)
        if self.base is not None:
            out = out + law_t(self.base, wob, rpm)
        return out


def train_nn(wtr, rtr, ytr, phys_params, seed, max_ep=1500, patience=150):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(wtr)); nv = max(5, int(0.2 * len(wtr)))
    vi, ti = idx[:nv], idx[nv:]
    mu = np.array([np.log(wtr / DB).mean(), np.log(rtr).mean()]); sd = np.array([np.log(wtr / DB).std(), np.log(rtr).std()])
    def Z(w, r):
        return torch.tensor(np.column_stack([(np.log(w / DB) - mu[0]) / sd[0], (np.log(r) - mu[1]) / sd[1]]), dtype=torch.float32)
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    base = T(phys_params) if phys_params is not None else None
    net = Net(base)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    zt, zv = Z(wtr[ti], rtr[ti]), Z(wtr[vi], rtr[vi])
    wt, rt, yt = T(wtr[ti]), T(rtr[ti]), T(ytr[ti])
    wv, rv, yv = T(wtr[vi]), T(rtr[vi]), T(ytr[vi])
    best, best_state, bad = np.inf, None, 0
    for ep in range(max_ep):
        opt.zero_grad()
        loss = torch.mean((net(zt, wt, rt) - yt) ** 2)
        loss.backward(); opt.step()
        with torch.no_grad():
            vl = float(torch.mean((net(zv, wv, rv) - yv) ** 2))
        if vl < best - 1e-6:
            best, bad, best_state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    def predict(w, r):
        with torch.no_grad():
            return net(Z(w, r), T(w), T(r)).numpy()
    return predict


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def run_cell(N, split, noise, misspec, seed):
    rng = np.random.default_rng(seed * 1000 + 7)
    if split == "iid":
        w, r = draw(N, rng)
    else:
        pool_w, pool_r = draw(8 * N, rng)           # пул, из которого берём только WOB <= Q50
        keep = np.where(pool_w <= Q50)[0][:N]
        w, r = pool_w[keep], pool_r[keep]
    eps = rng.normal(0, 0.1, len(w)) if noise else np.zeros(len(w))
    ytr = log_rop_true(w, r, misspec) + eps            # шум только в метках обучения
    # тест: 1000 свежих точек, чистые метки
    tw, tr_ = draw(1000, rng) if split == "iid" else draw(1000, rng, lo=Q85, hi=WOB_HI)
    yte = np.exp(log_rop_true(tw, tr_, misspec))
    out = {}
    # RF на (log x, log rpm)
    X = np.column_stack([np.log(w / DB), np.log(r)])
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=1.0,
                               random_state=seed, n_jobs=2).fit(X, ytr)
    out["rf"] = rmse(yte, np.exp(rf.predict(np.column_stack([np.log(tw / DB), np.log(tr_)]))))
    # закон: подгонка на обучении (как в v6), без NN
    phys = fit_law_np(w, r, ytr)
    out["law_only"] = rmse(yte, np.exp(log_rop_hill(tw, tr_, dict(c=phys[0], g=phys[1], a=phys[2], lw=phys[3]))))
    # NN без физики
    p0 = train_nn(w, r, ytr, None, seed)
    out["nn_nophys"] = rmse(yte, np.exp(p0(tw, tr_)))
    # NN с физикой: остаток над законом
    p1 = train_nn(w, r, ytr, phys, seed)
    out["nn_phys"] = rmse(yte, np.exp(p1(tw, tr_)))
    return out


if __name__ == "__main__":
    rows = []
    cells = list(itertools.product([2000, 300, 60], ["iid", "extrap"], [0, 1], [0, 1]))
    for N, split, noise, misspec in cells:
        for seed in [42, 43, 44, 45, 46]:
            res = run_cell(N, split, noise, misspec, seed)
            for m, v in res.items():
                rows.append({"N": N, "split": split, "noise": noise, "misspec": misspec, "seed": seed, "model": m, "RMSE": v})
        print("cell", N, split, noise, misspec, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(LOG, "v8_synthetic_raw.csv"), index=False)
    print("written", flush=True)
