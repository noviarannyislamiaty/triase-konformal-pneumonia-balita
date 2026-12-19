# Ringkasan angka dari keluaran notebook

Semua angka di bawah ini dibaca langsung dari keluaran `notebook/pneumonia_konformal_colab.ipynb` (eksekusi penuh di Colab dengan GPU T4, `QUICK_TEST = False`). Pembulatan ke tiga desimal sama dengan yang dipakai di artikel.

## Data dan audit kebocoran (sel 6, 8, 10)

| Butir | Nilai |
|---|---|
| Citra (Normal / Bakteri / Virus) | 5.856 (1.583 / 2.780 / 1.493), sama dengan rilis Mendeley V2 |
| Kunci pasien di set latih **dan** set uji bawaan | 170 |
| Kunci nama berkas / kelompok setelah penggabungan duplikat | 3.119 / 3.118 |
| Duplikat persis (MD5) | 32 |
| Pasangan nyaris identik (r ≥ 0,98) / berbeda label | 34 / 0 |
| Kepekaan ambang r = 0,97 / 0,95 | 50 pasangan (5 berbeda label) / 1.532 (470) |
| *dHash* Hamming ≤ 2 / berbeda label | 199.537 / 91.576 |

| Bagian | Normal | Bakteri | Virus | Citra | Kelompok |
|---|---|---|---|---|---|
| Latih | 950 | 1.676 | 884 | 3.510 | 1.894 |
| Validasi | 158 | 262 | 167 | 587 | 318 |
| *Pool* konformal | 475 | 842 | 442 | 1.759 | 906 |

## Kinerja diskriminatif, *pool* bersih (sel 20; SK 95% *bootstrap* klaster)

| Model | Akurasi | Macro-F1 | AUROC makro | Sensitivitas pneumonia |
|---|---|---|---|---|
| DenseNet-121 (ensembel) | 0,828 (0,803–0,853) | 0,821 (0,797–0,844) | 0,937 (0,921–0,953) | 0,968 (0,959–0,978) |
| EfficientNet-B0 (ensembel) | 0,839 (0,816–0,863) | 0,827 (0,805–0,849) | 0,940 (0,925–0,953) | 0,961 (0,950–0,972) |
| ResNet-50 (ensembel) | 0,827 (0,802–0,852) | 0,820 (0,797–0,843) | 0,935 (0,917–0,950) | 0,977 (0,969–0,985) |

Uji beda berpasangan (macro-F1): EfficientNet-B0 − ResNet-50 = 0,007 (−0,008 sampai 0,021; p = 0,383); EfficientNet-B0 − DenseNet-121 = 0,005 (−0,010 sampai 0,020; p = 0,485). AUROC makro EfficientNet-B0 − ResNet-50 = 0,005 (−0,0001 sampai 0,011; p = 0,059).

## Kalibrasi (sel 18; rerata tiga benih)

| Model | T̂ | ECE sebelum | ECE sesudah | NLL sesudah | Brier sesudah | ECE ensembel |
|---|---|---|---|---|---|---|
| DenseNet-121 | 1,29 | 0,041 | 0,020 | 0,445 | 0,270 | 0,045 |
| EfficientNet-B0 | 1,29 | 0,035 | 0,035 | 0,442 | 0,262 | 0,053 |
| ResNet-50 | 1,33 | 0,046 | 0,031 | 0,449 | 0,271 | 0,051 |

## Prediksi konformal, α = 0,10 (sel 22; rerata 1.000 pembagian ulang; cakupan empat desimal seperti di keluaran)

| Ensembel | Cakupan Virus LAC | Cakupan Virus Mondrian | \|C\| LAC | \|C\| Mondrian |
|---|---|---|---|---|
| DenseNet-121 (model utama) | 0,8157 | 0,8975 | 1,17 | 1,26 |
| EfficientNet-B0 | 0,7981 | 0,9007 | 1,17 | 1,24 |
| ResNet-50 | 0,8114 | 0,9015 | 1,18 | 1,27 |

Parameter RAPS terpilih di set validasi (λ, k_reg): DenseNet-121 (0,2; 1), EfficientNet-B0 (0,2; 1), ResNet-50 (0,2; 0).

## Ukuran kalibrasi lokal (sel 25)

*n* minimum (teori Beta): α = 0,10, ε = 0,02 → 380 (δ = 0,10) dan 650 (δ = 0,05); α = 0,05, ε = 0,02 → 201 dan 360.

| n | α | Rerata empiris | Rerata teori | Sb empiris | Sb teori | P(cakupan < 1 − α − 0,02) empiris | teori |
|---|---|---|---|---|---|---|---|
| 100 | 0,10 | 0,896 | 0,901 | 0,041 | 0,030 | 0,340 | 0,226 |
| 200 | 0,10 | 0,899 | 0,900 | 0,032 | 0,021 | 0,269 | 0,164 |
| 500 | 0,10 | 0,900 | 0,900 | 0,023 | 0,013 | 0,201 | 0,071 |

Rasio ragam empiris terhadap ragam teori di kesepuluh baris tabel: 1,6–3,1. Koreksi efek desain pasca-hoc (`src/konformal.py::sd_efek_desain`, efek desain 5.856 / 3.118 = 1,88) memberi sb 0,042; 0,031; dan 0,022 untuk n = 100, 200, dan 500.

## Penurunan mutu citra (sel 27; ensembel DenseNet-121)

| Kondisi | Akurasi | AUROC pneumonia | *Recall* Normal | ECE |
|---|---|---|---|---|
| Bersih | 0,828 | 0,995 | 0,964 | 0,045 |
| Kabur Gauss, tingkat 3 | 0,369 | 0,985 | 0,000 | 0,279 |
| Derau Gauss, tingkat 3 | 0,252 | 0,988 | 0,002 | 0,467 |

Cakupan per skenario ada di Gambar `gambar/gambar5_degradasi.png` dan di berkas `tabel7_degradasi_ringkasan.csv` yang dibuat notebook. Laju rujukan LAC pada citra bersih (200 pembagian ulang pertama) adalah 0,178.

## Kapasitas rujukan (sel 29; LAC, 300 pembagian ulang)

| Kapasitas | α terpilih | 1 − α terpilih | Cakupan | Laju rujukan | Akurasi otomatis | Pneumonia terlewat |
|---|---|---|---|---|---|---|
| 10% | 0,141 ± 0,020 | 0,859 | 0,863 ± 0,015 | 0,092 ± 0,022 | 0,859 ± 0,013 | 0,026 |
| 20% | 0,098 ± 0,016 | 0,902 | 0,904 ± 0,012 | 0,181 ± 0,030 | 0,887 ± 0,013 | 0,021 |
| 30% | 0,074 ± 0,014 | 0,926 | 0,928 ± 0,011 | 0,268 ± 0,035 | 0,910 ± 0,014 | 0,016 |
| 40% | 0,054 ± 0,012 | 0,946 | 0,947 ± 0,010 | 0,365 ± 0,039 | 0,928 ± 0,013 | 0,012 |
