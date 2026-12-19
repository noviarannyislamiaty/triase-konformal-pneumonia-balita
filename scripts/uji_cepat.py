"""Menjalankan seluruh notebook dari awal sampai akhir dalam mode uji (QUICK_TEST=1).

Mode uji memakai data sintetis kecil, model tanpa bobot ImageNet, dan CPU,
sehingga angkanya tidak bermakna. Tujuannya hanya memastikan setiap sel berjalan.
Notebook asli tidak diubah; hasil eksekusi disimpan di hasil_uji_cepat/.
"""
import os
import sys
import time

import nbformat
from nbclient import NotebookClient

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "hasil_uji_cepat")
os.makedirs(OUT, exist_ok=True)
os.environ["QUICK_TEST"] = "1"

nb = nbformat.read(os.path.join(ROOT, "notebook", "pneumonia_konformal_colab.ipynb"), as_version=4)
for c in nb.cells:
    if c.cell_type == "code":
        c.outputs, c.execution_count = [], None
t0 = time.time()
NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": OUT}}).execute()
nbformat.write(nb, os.path.join(OUT, "notebook_mode_uji.ipynb"))
hasil = sorted(os.listdir(os.path.join(OUT, "kerja", "hasil")))
wajib = {"tabel4_konformal_ringkasan.csv", "tabel6_ukuran_kalibrasi.csv", "tabel7_degradasi_ringkasan.csv",
         "tabel8_kapasitas_rujukan.csv", "ringkasan.json"}
kurang = wajib - set(hasil)
print(f"Selesai dalam {time.time() - t0:.0f} detik; {len(hasil)} berkas hasil.")
if kurang:
    sys.exit(f"Berkas hasil tidak lengkap: {sorted(kurang)}")
