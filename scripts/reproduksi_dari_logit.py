"""Menghitung ulang semua tabel analisis dari logit yang tersimpan, tanpa GPU dan tanpa data citra.

Skrip ini menjalankan kode yang sama persis dengan notebook (sel kalibrasi, kinerja,
konformal, ukuran kalibrasi, degradasi, dan kapasitas rujukan) memakai
``hasil/data/logits.pkl`` dan label di ``hasil/data/label_validasi_pool.txt``. Hasilnya
dibandingkan dengan tabel di ``hasil/tabel``. Bila ada satu angka saja yang berbeda,
skrip keluar dengan status gagal. Waktu jalan ±3 menit di CPU.

Pemakaian:  python scripts/reproduksi_dari_logit.py
"""
import json
import os
import pickle
import sys
import tempfile
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.show = lambda *a, **k: None

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NB = json.load(open(os.path.join(ROOT, "notebook", "pneumonia_konformal_colab.ipynb"), encoding="utf-8"))
KODE = ["".join(c["source"]) for c in NB["cells"] if c["cell_type"] == "code"]


def sel(awalan):
    hit = [k for k in KODE if k.lstrip().startswith(awalan)]
    assert len(hit) == 1, f"sel berawalan {awalan!r} tidak unik ({len(hit)})"
    return hit[0]


label = dict(l.split("=", 1) for l in open(os.path.join(ROOT, "hasil", "data", "label_validasi_pool.txt")).read().split())
Yv = np.array([int(c) for c in label["YV"]])
Yp = np.array([int(c) for c in label["YP"]])
Gp = np.array([int(x) for x in label["GP"].split(",")])   # indeks kelompok pasien (urutan np.unique kunci teks)

ruang = dict(
    np=np, pd=pd, plt=plt, math=__import__("math"), torch=__import__("torch"),
    F=__import__("torch.nn.functional", fromlist=["x"]), os=os, time=time,
    Yv=Yv, Yp=Yp, Gp=Gp, LOGITS=pickle.load(open(os.path.join(ROOT, "hasil", "data", "logits.pkl"), "rb")),
    CLASSES=["Normal", "Bakteri", "Virus"], ARCHS=["densenet121", "efficientnet_b0", "resnet50"], SEEDS=[0, 1, 2],
    ALPHAS=[0.01, 0.02, 0.05, 0.10, 0.15, 0.20], N_RESPLIT=1000, CAL_SIZES=[50, 100, 200, 300, 500], N_BOOT=2000,
    SEVERITY={"jpeg": [50, 30, 15], "blur": [0.8, 1.6, 2.8], "noise": [6, 12, 20], "contrast": [0.80, 0.65, 0.50],
              "lowres": [0.60, 0.40, 0.25], "photo": [1, 2, 3]},
)
ruang["CONDITIONS"] = [("bersih", 0)] + [(k, s) for k in ruang["SEVERITY"] for s in (1, 2, 3)]
OUT = tempfile.mkdtemp(prefix="reproduksi_")
ruang["OUT_DIR"] = OUT

kalibrasi = sel("def softmax").replace('Yv, Yp, Gp = Y[idx["val"]], Y[idx["pool"]], G[idx["pool"]]', "")
langkah = [("kalibrasi", kalibrasi), ("kinerja", sel("from sklearn.metrics")), ("konformal", sel("def qhat")),
           ("gambar", sel("# Gambar: cakupan")), ("ukuran kalibrasi", sel("from scipy import stats")),
           ("degradasi", sel("shift_rows = []")), ("kapasitas", sel("cap_rows = []"))]
for nama, kode in langkah:
    t0 = time.time()
    exec(kode, ruang)
    print(f"== {nama}: {time.time() - t0:.0f} detik", flush=True)

ACUAN = os.path.join(ROOT, "hasil", "tabel")
beda = 0
for f in sorted(os.listdir(OUT)):
    if not f.endswith(".csv"):
        continue
    hdr = [0, 1] if f == "tabel8_kapasitas_rujukan.csv" else 0
    a = pd.read_csv(os.path.join(ACUAN, f), header=hdr)
    b = pd.read_csv(os.path.join(OUT, f), header=hdr)
    num = a.select_dtypes("number").columns
    ok = a.shape == b.shape and all((a[c].astype(str) == b[c].astype(str)).all() for c in a.columns if c not in num) \
        and np.allclose(a[num].values, b[num].values, rtol=0, atol=1e-12, equal_nan=True)
    print(("SAMA " if ok else "BEDA ") + f)
    beda += not ok
for f in ["konformal_semua_resplit.csv.gz", "degradasi_semua.csv.gz"]:
    a = pd.read_csv(os.path.join(ROOT, "hasil", "data", f)); b = pd.read_csv(os.path.join(OUT, f))
    num = a.select_dtypes("number").columns
    ok = a.shape == b.shape and np.allclose(a[num].values, b[num].values, rtol=0, atol=1e-12, equal_nan=True)
    print(("SAMA " if ok else "BEDA ") + f)
    beda += not ok
sys.exit(f"{beda} berkas berbeda" if beda else 0)
