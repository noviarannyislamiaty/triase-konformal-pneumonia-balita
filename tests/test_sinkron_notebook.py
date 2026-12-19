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


def test_angka_utama_readme_ada_di_keluaran_notebook():
    harus_ada = [
        "Hugging Face hf-vision/chest-xray-pneumonia @ c1a67c18df: 5856 citra",
        "Kunci pasien yang muncul di train bawaan DAN test bawaan: 170",
        '"n_groups": 3118',
        "pool       842     475    442  1759       906",
        "efficientnet_b0_ens 0.8391 [0.8157, 0.8626] 0.8267 [0.8050, 0.8491] 0.9399 [0.9253, 0.9531]",
        "densenet121_ens 0.8283 [0.8025, 0.8526] 0.8214 [0.7973, 0.8437] 0.9373 [0.9211, 0.9525]",
        "resnet50_ens 0.8272 [0.8024, 0.8518] 0.8204 [0.7967, 0.8430] 0.9349 [0.9171, 0.9501]",
        "0.10          0.8157  1.1736     0.8251",      # LAC alpha 0,10: cakupan Virus, |C|, otomatis
        "0.10          0.8975  1.2570     0.7228",      # Mondrian alpha 0,10
        "8    0.10     0.02   0.10    380",             # n_min
        "0.2               0.0983  0.0165  0.9040",     # kapasitas rujukan 20%
        "Total pelatihan + inferensi: 36.5 menit",
    ]
    for s in harus_ada:
        assert s in OUT, s
