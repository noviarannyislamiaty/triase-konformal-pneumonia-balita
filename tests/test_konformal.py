"""Uji fungsi inti konformal (tanpa GPU dan tanpa data rontgen).

Setiap uji membandingkan hasil fungsi dengan teori atau dengan angka yang
tercetak di keluaran notebook dan dilaporkan di artikel.
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.konformal import (  # noqa: E402
    beta_params, conformal_sets, group_split, min_n, prob_cov_ge, qhat, sd_efek_desain, set_metrics,
)


# ---------------------------------------------------------------- kuantil konformal
def test_qhat_statistik_terurut():
    s = np.arange(1, 101) / 100.0          # 0,01 ... 1,00
    # n = 100, alpha = 0,10 -> k = ceil(101 * 0,9) = 91 -> nilai ke-91
    assert qhat(s, 0.10) == pytest.approx(0.91)


def test_qhat_tak_hingga_bila_n_terlalu_kecil():
    # n = 5, alpha = 0,10 -> k = ceil(6 * 0,9) = 6 > 5 -> semua kelas masuk himpunan
    assert np.isinf(qhat(np.random.rand(5), 0.10))


# ---------------------------------------------------------------- jaminan cakupan
def _data_sintetis(n, rng, k=3):
    """Probabilitas Dirichlet dan label yang ditarik dari probabilitas itu (kalibrasi sempurna)."""
    p = rng.dirichlet(np.ones(k) * 0.7, size=n)
    y = np.array([rng.choice(k, p=pi) for pi in p])
    return p, y


@pytest.mark.parametrize("metode", ["LAC", "APS", "RAPS", "Mondrian"])
@pytest.mark.parametrize("alpha", [0.05, 0.10])
def test_cakupan_marginal_minimal_1_min_alpha(metode, alpha):
    rng = np.random.default_rng(0)
    cak = []
    for r in range(300):
        p, y = _data_sintetis(600, rng)
        u = rng.random(len(y))
        cal, te = np.arange(300), np.arange(300, 600)
        S = conformal_sets(p[cal], y[cal], p[te], metode, alpha, u[cal], u[te], (0.05, 1))
        cak.append(S[np.arange(len(te)), y[te]].mean())
    m = np.mean(cak)
    # teori: 1 - alpha <= E[cakupan] <= 1 - alpha + 1/(n+1); toleransi 3 galat baku Monte Carlo
    se = np.std(cak) / math.sqrt(len(cak))
    batas_atas = 1 - alpha + (1 / (300 + 1) if metode != "Mondrian" else 3 / (300 / 3))
    assert m >= 1 - alpha - 3 * se
    assert m <= batas_atas + 3 * se


def test_mondrian_menjaga_cakupan_tiap_kelas():
    rng = np.random.default_rng(1)
    cak = {k: [] for k in range(3)}
    for r in range(300):
        p, y = _data_sintetis(900, rng)
        # model sengaja bias: probabilitas kelas 2 diperkecil -> LAC kurang mencakup kelas 2
        p = p * np.array([1.0, 1.0, 0.4]); p = p / p.sum(1, keepdims=True)
        S = conformal_sets(p[:450], y[:450], p[450:], "Mondrian", 0.10, None, None)
        yt = y[450:]
        for k in range(3):
            cak[k].append(S[np.arange(len(yt)), yt][yt == k].mean())
    for k in range(3):
        assert np.mean(cak[k]) >= 0.90 - 0.01


# ---------------------------------------------------------------- metrik himpunan
def test_set_metrics_pneumonia_terlewat_dan_rujukan():
    # 4 kasus: Normal benar tunggal; Bakteri dengan himpunan {Normal} (terlewat);
    # Virus dengan {Bakteri, Virus} (dirujuk); Bakteri dengan himpunan kosong (dirujuk)
    S = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 1], [0, 0, 0]], bool)
    y = np.array([0, 1, 2, 1])
    m = set_metrics(S, y)
    assert m["pneumonia_terlewat"] == pytest.approx(1 / 3)
    assert m["rujukan"] == pytest.approx(0.5)
    assert m["singleton"] == pytest.approx(0.5)
    assert m["kosong"] == pytest.approx(0.25)
    assert m["akurasi_singleton"] == pytest.approx(0.5)
    assert m["cakupan"] == pytest.approx(0.5)


# ---------------------------------------------------------------- pembagian per kelompok pasien
def test_group_split_tanpa_kebocoran_dan_proporsi_mendekati_target():
    rng = np.random.default_rng(2)
    # kunci kelompok berupa teks seperti di data asli ("person12", "IM-0115", ...)
    gi = np.repeat(np.arange(1500), rng.integers(1, 4, 1500))
    y = rng.integers(0, 3, 1500)[gi]
    df = pd.DataFrame({"group": np.array([f"person{i}" for i in gi], dtype=object), "y": y})
    part = group_split(df, {"train": 0.60, "val": 0.10, "pool": 0.30}, 2026)
    df["part"] = part
    for a in ["train", "val", "pool"]:
        for b in ["train", "val", "pool"]:
            if a < b:
                assert not set(df.group[df.part == a]) & set(df.group[df.part == b])
    frac = df.part.value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.60, abs=0.01)
    assert frac["val"] == pytest.approx(0.10, abs=0.01)
    assert frac["pool"] == pytest.approx(0.30, abs=0.01)


# ---------------------------------------------------------------- Analisis 1: distribusi Beta
def test_parameter_beta():
    assert beta_params(100, 0.10) == (91, 10)
    assert beta_params(50, 0.05) == (49, 2)


def test_tabel5_n_minimum_sama_dengan_artikel():
    # Tabel 5 artikel = keluaran sel 25 notebook
    harapan = {(0.05, 0.01, 0.10): 801, (0.05, 0.01, 0.05): 1380, (0.05, 0.02, 0.10): 201,
               (0.05, 0.02, 0.05): 360, (0.05, 0.03, 0.10): 82, (0.05, 0.03, 0.05): 162,
               (0.10, 0.01, 0.10): 1500, (0.10, 0.01, 0.05): 2520, (0.10, 0.02, 0.10): 380,
               (0.10, 0.02, 0.05): 650, (0.10, 0.03, 0.10): 170, (0.10, 0.03, 0.05): 290}
    for (a, e, d), n in harapan.items():
        assert min_n(a, e, d, nmax=4000) == n, (a, e, d)


@pytest.mark.parametrize("n,alpha,p_teori", [
    (50, 0.05, 0.1265), (50, 0.10, 0.2680), (100, 0.05, 0.1632), (100, 0.10, 0.2257),
    (200, 0.05, 0.1010), (200, 0.10, 0.1638), (300, 0.05, 0.0646), (300, 0.10, 0.1222),
    (500, 0.05, 0.0280), (500, 0.10, 0.0713)])
def test_tabel6_peluang_teori_sama_dengan_notebook(n, alpha, p_teori):
    assert 1 - prob_cov_ge(n, alpha, 0.02) == pytest.approx(p_teori, abs=5e-5)


def test_beta_cocok_dengan_simulasi_konformal():
    # Cakupan bersyarat-kalibrasi untuk skor kontinu harus berdistribusi Beta(n+1-l, l)
    rng = np.random.default_rng(3); n, alpha = 100, 0.10
    cov = []
    for _ in range(4000):
        s = rng.random(n)
        cov.append(min(qhat(s, alpha), 1.0))     # skor Uniform(0,1): cakupan = F(q) = q
    a, b = beta_params(n, alpha)
    assert np.mean(cov) == pytest.approx(a / (a + b), abs=0.002)
    assert np.std(cov) == pytest.approx(math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1))), rel=0.05)


def test_efek_desain_sama_dengan_artikel():
    # Artikel: sb terkoreksi 0,042; 0,031; 0,022 untuk n = 100, 200, 500 (alpha = 0,10),
    # dengan efek desain 1,88 (5.856 citra / 3.118 kelompok) dan uji pada sisa pool (1.759 - n).
    efek = 5856 / 3118
    for n, harapan in [(100, 0.042), (200, 0.031), (500, 0.022)]:
        assert round(sd_efek_desain(n, 0.10, 1759 - n, efek), 3) == harapan
