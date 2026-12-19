"""Fungsi inti analisis konformal, disalin apa adanya dari notebook
``notebook/pneumonia_konformal_colab.ipynb`` (sel 10, 22, dan 25) agar dapat diuji
dengan pytest tanpa GPU. ``tests/test_sinkron_notebook.py`` memastikan salinan ini
tetap identik dengan notebook. Fungsi ``sd_efek_desain`` adalah tambahan: menghitung
pemeriksaan pasca-hoc efek desain yang dilaporkan di artikel (Analisis 1).
"""
import math

import numpy as np
from scipy import stats

CLASSES = ["Normal", "Bakteri", "Virus"]


def group_split(df, fracs, seed):
    rng = np.random.default_rng(seed)
    gl = df.groupby("group").y.agg(lambda s: s.value_counts().idxmax())
    gsize = df.groupby("group").size()
    assign = {}
    names = list(fracs)
    for c in sorted(gl.unique()):
        gs = gl.index[gl == c].to_numpy().copy(); rng.shuffle(gs)   # .copy(): pandas >= 3 mengembalikan larik hanya-baca
        tot = gsize[gs].sum(); cum = 0; bounds = np.cumsum([fracs[n] for n in names]) * tot
        for g in gs:
            k = int(np.searchsorted(bounds, cum + gsize[g] / 2)); assign[g] = names[min(k, len(names) - 1)]; cum += gsize[g]
    return df.group.map(assign)


def qhat(scores, alpha):
    n = len(scores); k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else np.sort(scores)[k - 1]


def aps_all(p, u, lam=0.0, kreg=0):
    # skor APS/RAPS untuk SEMUA kelas: matriks n x K
    order = np.argsort(-p, 1); ps = np.take_along_axis(p, order, 1)
    cum = np.cumsum(ps, 1) - ps                       # massa kelas di atas
    rank = np.arange(1, p.shape[1] + 1)[None, :]
    sc_sorted = cum + u[:, None] * ps + lam * np.maximum(0, rank - kreg)
    sc = np.empty_like(sc_sorted); np.put_along_axis(sc, order, sc_sorted, 1); return sc


def score_matrix(p, method, u, raps=(0.0, 0)):
    if method in ("LAC", "Mondrian"): return 1 - p
    if method == "APS": return aps_all(p, u)
    if method == "RAPS": return aps_all(p, u, *raps)


def conformal_sets(p_cal, y_cal, p_te, method, alpha, u_cal, u_te, raps=(0.0, 0)):
    Sc, St = score_matrix(p_cal, method, u_cal, raps), score_matrix(p_te, method, u_te, raps)
    s_true = Sc[np.arange(len(y_cal)), y_cal]
    if method == "Mondrian":
        q = np.array([qhat(s_true[y_cal == k], alpha) for k in range(p_cal.shape[1])])[None, :]
    else:
        q = qhat(s_true, alpha)
    return St <= q


def set_metrics(S, y):
    size = S.sum(1); cov = S[np.arange(len(y)), y]; single = size == 1
    pneu = y > 0
    out = dict(cakupan=cov.mean(), ukuran=size.mean(), singleton=single.mean(), kosong=(size == 0).mean(),
               akurasi_singleton=(cov[single]).mean() if single.any() else np.nan,
               rujukan=(~single).mean(),
               pneumonia_terlewat=(S[pneu][:, 0] & ~S[pneu][:, 1] & ~S[pneu][:, 2]).mean() if pneu.any() else np.nan)
    for k in range(3): out[f"cakupan_{CLASSES[k]}"] = cov[y == k].mean() if (y == k).any() else np.nan
    return out


def beta_params(n, alpha): l = math.floor((n + 1) * alpha); return n + 1 - l, l


def prob_cov_ge(n, alpha, eps):
    a, b = beta_params(n, alpha)
    return 1.0 if b == 0 else 1 - stats.beta.cdf(1 - alpha - eps, a, b)


def min_n(alpha, eps, delta, nmax=20000):
    # n terkecil sehingga syarat berlaku untuk SEMUA n' >= n (fungsi tidak monoton karena pembulatan l)
    ok = np.array([prob_cov_ge(n, alpha, eps) >= 1 - delta for n in range(1, nmax + 1)])
    bad = np.where(~ok)[0]
    return 1 if len(bad) == 0 else int(bad[-1] + 2) if bad[-1] + 1 < nmax else None


def sd_efek_desain(n, alpha, n_uji, efek_desain):
    """Simpangan baku cakupan empiris yang dikoreksi efek desain.

    Ragam Beta (cakupan bersyarat-kalibrasi) ditambah ragam binomial set uji
    berukuran ``n_uji``, lalu dikalikan ``efek_desain`` (rata-rata citra per
    kelompok pasien). Ini pendekatan, bukan hasil formal.
    """
    a, b = beta_params(n, alpha)
    var_beta = a * b / ((a + b) ** 2 * (a + b + 1))
    p = 1 - alpha
    var_binom = p * (1 - p) / n_uji
    return math.sqrt(efek_desain * (var_beta + var_binom))
