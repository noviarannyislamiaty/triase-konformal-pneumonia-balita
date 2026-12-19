"""Menulis hasil/ringkasan_angka.md langsung dari tabel di hasil/tabel (tanpa angka ketikan tangan)."""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
T = lambda f, **k: pd.read_csv(os.path.join(ROOT, "hasil", "tabel", f), **k)
f = lambda x, d=3: f"{x:.{d}f}".replace(".", ",")
r = lambda s: s.replace(".", ",")
nama = {"densenet121": "DenseNet-121", "efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50"}
L = []
w = L.append
au = json.load(open(os.path.join(ROOT, "hasil", "tabel", "audit_kebocoran.json")))
w("# Ringkasan angka hasil eksekusi\n")
w("Dibuat otomatis oleh `scripts/buat_ringkasan.py` dari berkas di `hasil/tabel`, yang berasal dari eksekusi penuh "
  "`notebook/pneumonia_konformal_colab.ipynb` di Google Colab (GPU T4). Pembulatan sama dengan artikel. Semua tabel ini "
  "dapat dihitung ulang dari logit dengan `python scripts/reproduksi_dari_logit.py`.\n")
w("## Data dan audit kebocoran\n")
ribu = lambda n: f"{n:,}".replace(",", ".")
w(f"- Citra: {ribu(au['n_images'])}; kunci nama berkas: {ribu(au['n_keys'])}; kelompok pasien: {ribu(au['n_groups'])}")
w(f"- Kunci di set latih dan set uji bawaan: {au['keys_shared_by_original_train_and_test']}")
w(f"- Duplikat persis: {au['exact_duplicates']}; pasangan nyaris identik (r ≥ 0,98): {au['near_duplicate_pairs']} (berbeda label: {au['near_duplicate_pairs_with_different_label']})")
w(f"- dHash Hamming ≤ 2: {ribu(au['dhash_hamming_le2_pairs'])} pasangan, {ribu(au['dhash_hamming_le2_pairs_with_different_label'])} berbeda label; bila dipakai, kunci menyusut menjadi 440 kelompok (keluaran sel tambahan di notebook)\n")
t1 = T("tabel1_pembagian_data.csv", index_col=0)
w("| Bagian | Normal | Bakteri | Virus | Citra | Kelompok |\n|---|---|---|---|---|---|")
for k, lab in [("train", "Latih"), ("val", "Validasi"), ("pool", "*Pool* konformal")]:
    x = t1.loc[k]; w(f"| {lab} | {ribu(x.Normal)} | {ribu(x.Bakteri)} | {ribu(x.Virus)} | {ribu(x.All)} | {ribu(x.kelompok)} |")
w("\n## Kinerja diskriminatif, *pool* bersih (SK 95% *bootstrap* klaster)\n")
t2 = T("tabel2_kinerja_diskriminatif.csv")
w("| Model | Akurasi | Macro-F1 | AUROC makro | AUROC pneumonia | Sensitivitas pneumonia |\n|---|---|---|---|---|---|")
for a in nama:
    x = t2[t2.model == f"{a}_ens"].iloc[0]
    w(f"| {nama[a]} (ensembel) | " + " | ".join(r(x[c]) for c in ["akurasi", "macroF1", "AUROC_macro", "AUROC_pneumonia", "sens_pneumonia"]) + " |")
w("\nNilai empat desimal seperti di keluaran notebook. Uji beda berpasangan (`tabel2b_uji_beda_arsitektur.csv`):\n")
t2b = T("tabel2b_uji_beda_arsitektur.csv")
w("| Pasangan | Metrik | Selisih | SK 95% | p |\n|---|---|---|---|---|")
for _, x in t2b.iterrows():
    w(f"| {x.pasangan} | {x.metrik} | {f(x.rerata, 4)} | {f(x.lo, 4)} sampai {f(x.hi, 4)} | {f(x.p_dua_sisi)} |")
w("\n## Kalibrasi (rerata tiga benih; rentang T̂ dalam kurung)\n")
t3 = T("tabel3_kalibrasi.csv"); s = t3[t3.seed != "ens"]
w("| Model | T̂ | ECE sebelum | ECE sesudah | NLL sesudah | Brier sesudah | ECE ensembel |\n|---|---|---|---|---|---|---|")
for a in nama:
    A = s[(s.model == a) & (s.kondisi == "sebelum TS")]; B = s[(s.model == a) & (s.kondisi == "sesudah TS")]
    e = t3[(t3.model == a) & (t3.seed == "ens")].ECE.iloc[0]
    w(f"| {nama[a]} | {f(A['T'].mean(), 2)} ({f(A['T'].min(), 2)}–{f(A['T'].max(), 2)}) | {f(A.ECE.mean())} | {f(B.ECE.mean())} | {f(B.NLL.mean())} | {f(B.Brier.mean())} | {f(e)} |")
w("\n## Prediksi konformal (rerata 1.000 pembagian ulang)\n")
t4 = T("tabel4_konformal_ringkasan.csv")
w("| Ensembel | α | Metode | Cakupan | Normal | Bakteri | Virus | \\|C\\| | Otomatis | Akurasi otomatis | Pneumonia terlewat |\n|---|---|---|---|---|---|---|---|---|---|---|")
for a in nama:
    for al in (0.05, 0.10):
        for m in ["LAC", "APS", "RAPS", "Mondrian"]:
            x = t4[(t4.model == f"{a}_ens") & (t4.metode == m) & np.isclose(t4.alpha, al)].iloc[0]
            w(f"| {nama[a]} | {f(al, 2)} | {m} | {f(x.cakupan_rerata)} | {f(x.cakupan_Normal_rerata)} | {f(x.cakupan_Bakteri_rerata)} | {f(x.cakupan_Virus_rerata)} | {f(x.ukuran_rerata, 2)} | {f(x.singleton_rerata)} | {f(x.akurasi_singleton_rerata)} | {f(x.pneumonia_terlewat_rerata)} |")
w("\n## Ukuran kalibrasi lokal\n")
t5 = T("tabel5_n_minimum_teori.csv")
w("*n* minimum (teori Beta): " + "; ".join(f"α = {f(x.alpha, 2)}, ε = {f(x.epsilon, 2)}, δ = {f(x.delta, 2)} → {x.n_min}" for _, x in t5.iterrows()) + "\n")
t6 = T("tabel6_ukuran_kalibrasi.csv")
w("| n | α | Rerata empiris | Rerata teori | Sb empiris | Sb teori | P(< 1 − α − 0,02) empiris | teori |\n|---|---|---|---|---|---|---|---|")
for _, x in t6.iterrows():
    w(f"| {x.n} | {f(x.alpha, 2)} | {f(x.cov_rerata_emp)} | {f(x.cov_rerata_teori)} | {f(x.cov_sd_emp)} | {f(x.cov_sd_teori)} | {f(x.P_kurang_dari_target_minus_2pp_emp)} | {f(x.P_kurang_dari_target_minus_2pp_teori)} |")
q = (t6.cov_sd_emp / t6.cov_sd_teori) ** 2
w(f"\nRasio ragam empiris terhadap teori: {f(q.min(), 1)}–{f(q.max(), 1)}.\n")
w("## Penurunan mutu citra (LAC, α = 0,10, 200 pembagian ulang pertama)\n")
t7 = T("tabel7_degradasi_ringkasan.csv"); L7 = t7[t7.metode == "LAC"]
w("| Gangguan | Tingkat | Cakupan, kalibrasi bersih | Rujukan, kalibrasi bersih | Cakupan, rekalibrasi n = 100 | Rujukan, rekalibrasi n = 100 |\n|---|---|---|---|---|---|")
for _, x in L7[L7.skenario == "kalibrasi bersih"].iterrows():
    y = L7[(L7.kondisi == x.kondisi) & (L7.tingkat == x.tingkat) & (L7.skenario == "rekalibrasi lokal n=100")].iloc[0]
    w(f"| {x.kondisi} | {x.tingkat} | {f(x.cakupan)} | {f(x.rujukan)} | {f(y.cakupan)} | {f(y.rujukan)} |")
w("\n## Kapasitas rujukan (LAC, 300 pembagian ulang; rerata ± sb)\n")
t8 = T("tabel8_kapasitas_rujukan.csv", header=[0, 1], index_col=0)
w("| Kapasitas | α terpilih | 1 − α terpilih | Cakupan | Laju rujukan | Akurasi otomatis | Pneumonia terlewat |\n|---|---|---|---|---|---|---|")
for k, x in t8.iterrows():
    c = lambda n: f"{f(x[(n, 'mean')])} ± {f(x[(n, 'std')])}"
    w(f"| {int(round(float(k) * 100))}% | {c('alpha_terpilih')} | {f(1 - x[('alpha_terpilih', 'mean')])} | {c('cakupan')} | {c('rujukan')} | {c('akurasi_singleton')} | {c('pneumonia_terlewat')} |")
open(os.path.join(ROOT, "hasil", "ringkasan_angka.md"), "w").write("\n".join(L) + "\n")
print("ok")
