"""Memastikan src/konformal.py identik dengan notebook, dan angka utama di
README sama dengan keluaran notebook yang tersimpan (hasil Colab T4)."""
import json
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
NB = json.load(open(os.path.join(ROOT, "notebook", "pneumonia_konformal_colab.ipynb"), encoding="utf-8"))
SRC = open(os.path.join(ROOT, "src", "konformal.py"), encoding="utf-8").read()
KODE = "\n".join("".join(c["source"]) for c in NB["cells"] if c["cell_type"] == "code")


def _keluaran():
    teks = []
    for c in NB["cells"]:
        for o in c.get("outputs", []):
            t = o.get("text") or o.get("data", {}).get("text/plain", "")
            teks.append("".join(t) if isinstance(t, list) else t)
    return "\n".join(teks)


OUT = _keluaran()


def test_fungsi_identik_dengan_notebook():
    nama = ["group_split", "qhat", "aps_all", "score_matrix", "conformal_sets", "set_metrics",
            "beta_params", "prob_cov_ge", "min_n"]
    for n in nama:
        m = re.search(rf"^def {n}\(.*?(?=^\S|\Z)", SRC, re.S | re.M)
        assert m, n
        assert m.group(0).rstrip() in KODE, f"{n} berbeda dengan notebook"


def test_notebook_dijalankan_penuh_di_gpu_bukan_mode_uji():
    assert "QUICK_TEST = False" in OUT
    assert "GPU: Tesla T4" in OUT


def test_tabel_hasil_sama_dengan_keluaran_notebook():
    import pandas as pd
    t = pd.read_csv(os.path.join(ROOT, "hasil", "tabel", "tabel2_kinerja_diskriminatif.csv"))
    baris = t[t.model == "resnet50_ens"].iloc[0]
    assert baris.macroF1 == "0.8274 [0.8047, 0.8512]"
    t4 = pd.read_csv(os.path.join(ROOT, "hasil", "tabel", "tabel4_konformal_ringkasan.csv"))
    q = t4[(t4.model == "densenet121_ens") & (t4.metode == "LAC") & (t4.alpha == 0.1)].iloc[0]
    assert f"{q.cakupan_Virus_rerata:.4f}" == "0.8478" and f"{q.singleton_rerata:.4f}" == "0.8062"


def test_angka_utama_readme_ada_di_keluaran_notebook():
    harus_ada = [
        "Hugging Face hf-vision/chest-xray-pneumonia @ c1a67c18df: 5856 citra",
        "Kunci pasien yang muncul di train bawaan DAN test bawaan: 170",
        '"n_groups": 3118',
        "pool       842     475    442  1759       906",
        "KELOMPOK_DHASH 440 KUNCI 3119",
        "efficientnet_b0_ens 0.8351 [0.8102, 0.8601] 0.8231 [0.7993, 0.8466] 0.9377 [0.9225, 0.9518]",
        "densenet121_ens 0.8277 [0.8038, 0.8520] 0.8254 [0.8032, 0.8476] 0.9384 [0.9218, 0.9531]",
        "resnet50_ens 0.8385 [0.8137, 0.8635] 0.8274 [0.8047, 0.8512] 0.9348 [0.9158, 0.9518]",
        "0.10          0.8478  1.1935     0.8062",      # LAC alpha 0,10: cakupan Virus, |C|, otomatis
        "0.10          0.8984  1.2434     0.7261",      # Mondrian alpha 0,10
        "8    0.10     0.02   0.10    380",             # n_min
        "0.2               0.1048  0.0149  0.8968",     # kapasitas rujukan 20%
        "Total pelatihan + inferensi: 35.2 menit",
    ]
    for s in harus_ada:
        assert s in OUT, s
