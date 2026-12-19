# Ringkasan angka hasil eksekusi

Dibuat otomatis oleh `scripts/buat_ringkasan.py` dari berkas di `hasil/tabel`, yang berasal dari eksekusi penuh `notebook/pneumonia_konformal_colab.ipynb` di Google Colab (GPU T4). Pembulatan sama dengan artikel. Semua tabel ini dapat dihitung ulang dari logit dengan `python scripts/reproduksi_dari_logit.py`.

## Data dan audit kebocoran

- Citra: 5.856; kunci nama berkas: 3.119; kelompok pasien: 3.118
- Kunci di set latih dan set uji bawaan: 170
- Duplikat persis: 32; pasangan nyaris identik (r ≥ 0,98): 34 (berbeda label: 0)
- dHash Hamming ≤ 2: 199.537 pasangan, 91.576 berbeda label; bila dipakai, kunci menyusut menjadi 440 kelompok (keluaran sel tambahan di notebook)

| Bagian | Normal | Bakteri | Virus | Citra | Kelompok |
|---|---|---|---|---|---|
| Latih | 950 | 1.676 | 884 | 3.510 | 1.894 |
| Validasi | 158 | 262 | 167 | 587 | 318 |
| *Pool* konformal | 475 | 842 | 442 | 1.759 | 906 |

## Kinerja diskriminatif, *pool* bersih (SK 95% *bootstrap* klaster)

| Model | Akurasi | Macro-F1 | AUROC makro | AUROC pneumonia | Sensitivitas pneumonia |
|---|---|---|---|---|---|
| DenseNet-121 (ensembel) | 0,8277 [0,8038, 0,8520] | 0,8254 [0,8032, 0,8476] | 0,9384 [0,9218, 0,9531] | 0,9949 [0,9914, 0,9975] | 0,9735 [0,9642, 0,9822] |
| EfficientNet-B0 (ensembel) | 0,8351 [0,8102, 0,8601] | 0,8231 [0,7993, 0,8466] | 0,9377 [0,9225, 0,9518] | 0,9956 [0,9932, 0,9975] | 0,9579 [0,9468, 0,9689] |
| ResNet-50 (ensembel) | 0,8385 [0,8137, 0,8635] | 0,8274 [0,8047, 0,8512] | 0,9348 [0,9158, 0,9518] | 0,9951 [0,9923, 0,9974] | 0,9774 [0,9688, 0,9849] |

Nilai empat desimal seperti di keluaran notebook. Uji beda berpasangan (`tabel2b_uji_beda_arsitektur.csv`):

| Pasangan | Metrik | Selisih | SK 95% | p |
|---|---|---|---|---|
| densenet121 - efficientnet_b0 | dF1 | 0,0022 | -0,0135 sampai 0,0172 | 0,784 |
| densenet121 - efficientnet_b0 | dAUROC | 0,0008 | -0,0047 sampai 0,0063 | 0,762 |
| densenet121 - resnet50 | dF1 | -0,0021 | -0,0172 sampai 0,0130 | 0,790 |
| densenet121 - resnet50 | dAUROC | 0,0036 | -0,0020 sampai 0,0094 | 0,218 |
| efficientnet_b0 - resnet50 | dF1 | -0,0041 | -0,0159 sampai 0,0079 | 0,512 |
| efficientnet_b0 - resnet50 | dAUROC | 0,0029 | -0,0025 sampai 0,0093 | 0,352 |

## Kalibrasi (rerata tiga benih; rentang T̂ dalam kurung)

| Model | T̂ | ECE sebelum | ECE sesudah | NLL sesudah | Brier sesudah | ECE ensembel |
|---|---|---|---|---|---|---|
| DenseNet-121 | 1,31 (1,07–1,56) | 0,052 | 0,032 | 0,454 | 0,273 | 0,044 |
| EfficientNet-B0 | 1,24 (1,17–1,39) | 0,032 | 0,029 | 0,448 | 0,266 | 0,049 |
| ResNet-50 | 1,03 (0,95–1,08) | 0,027 | 0,028 | 0,436 | 0,258 | 0,041 |

## Prediksi konformal (rerata 1.000 pembagian ulang)

| Ensembel | α | Metode | Cakupan | Normal | Bakteri | Virus | \|C\| | Otomatis | Akurasi otomatis | Pneumonia terlewat |
|---|---|---|---|---|---|---|---|---|---|---|
| DenseNet-121 | 0,05 | LAC | 0,950 | 0,978 | 0,945 | 0,931 | 1,42 | 0,588 | 0,928 | 0,010 |
| DenseNet-121 | 0,05 | APS | 0,950 | 0,954 | 0,955 | 0,938 | 1,60 | 0,423 | 0,926 | 0,004 |
| DenseNet-121 | 0,05 | RAPS | 0,950 | 0,987 | 0,943 | 0,925 | 1,52 | 0,476 | 0,922 | 0,005 |
| DenseNet-121 | 0,05 | Mondrian | 0,950 | 0,952 | 0,951 | 0,948 | 1,47 | 0,534 | 0,918 | 0,007 |
| DenseNet-121 | 0,10 | LAC | 0,901 | 0,969 | 0,890 | 0,848 | 1,19 | 0,806 | 0,883 | 0,020 |
| DenseNet-121 | 0,10 | APS | 0,900 | 0,900 | 0,908 | 0,885 | 1,35 | 0,603 | 0,896 | 0,007 |
| DenseNet-121 | 0,10 | RAPS | 0,900 | 0,978 | 0,882 | 0,850 | 1,25 | 0,753 | 0,880 | 0,011 |
| DenseNet-121 | 0,10 | Mondrian | 0,901 | 0,903 | 0,901 | 0,898 | 1,24 | 0,726 | 0,886 | 0,008 |
| EfficientNet-B0 | 0,05 | LAC | 0,951 | 0,996 | 0,949 | 0,906 | 1,42 | 0,598 | 0,933 | 0,013 |
| EfficientNet-B0 | 0,05 | APS | 0,950 | 0,950 | 0,968 | 0,917 | 1,61 | 0,437 | 0,942 | 0,006 |
| EfficientNet-B0 | 0,05 | RAPS | 0,950 | 0,996 | 0,956 | 0,891 | 1,50 | 0,503 | 0,934 | 0,007 |
| EfficientNet-B0 | 0,05 | Mondrian | 0,950 | 0,953 | 0,950 | 0,947 | 1,48 | 0,521 | 0,916 | 0,008 |
| EfficientNet-B0 | 0,10 | LAC | 0,901 | 0,986 | 0,902 | 0,806 | 1,18 | 0,819 | 0,885 | 0,032 |
| EfficientNet-B0 | 0,10 | APS | 0,900 | 0,898 | 0,923 | 0,860 | 1,38 | 0,570 | 0,912 | 0,010 |
| EfficientNet-B0 | 0,10 | RAPS | 0,900 | 0,985 | 0,909 | 0,795 | 1,23 | 0,763 | 0,888 | 0,017 |
| EfficientNet-B0 | 0,10 | Mondrian | 0,902 | 0,902 | 0,901 | 0,902 | 1,25 | 0,715 | 0,886 | 0,008 |
| ResNet-50 | 0,05 | LAC | 0,950 | 0,982 | 0,961 | 0,896 | 1,39 | 0,628 | 0,931 | 0,008 |
| ResNet-50 | 0,05 | APS | 0,950 | 0,961 | 0,971 | 0,900 | 1,58 | 0,456 | 0,927 | 0,002 |
| ResNet-50 | 0,05 | RAPS | 0,950 | 0,985 | 0,965 | 0,885 | 1,52 | 0,482 | 0,926 | 0,002 |
| ResNet-50 | 0,05 | Mondrian | 0,950 | 0,952 | 0,950 | 0,949 | 1,52 | 0,483 | 0,913 | 0,003 |
| ResNet-50 | 0,10 | LAC | 0,900 | 0,962 | 0,928 | 0,782 | 1,17 | 0,827 | 0,885 | 0,017 |
| ResNet-50 | 0,10 | APS | 0,900 | 0,914 | 0,927 | 0,835 | 1,32 | 0,634 | 0,904 | 0,005 |
| ResNet-50 | 0,10 | RAPS | 0,900 | 0,977 | 0,921 | 0,778 | 1,21 | 0,790 | 0,889 | 0,008 |
| ResNet-50 | 0,10 | Mondrian | 0,902 | 0,903 | 0,901 | 0,901 | 1,26 | 0,731 | 0,875 | 0,007 |

## Ukuran kalibrasi lokal

*n* minimum (teori Beta): α = 0,05, ε = 0,01, δ = 0,10 → 801.0; α = 0,05, ε = 0,01, δ = 0,05 → 1380.0; α = 0,05, ε = 0,02, δ = 0,10 → 201.0; α = 0,05, ε = 0,02, δ = 0,05 → 360.0; α = 0,05, ε = 0,03, δ = 0,10 → 82.0; α = 0,05, ε = 0,03, δ = 0,05 → 162.0; α = 0,10, ε = 0,01, δ = 0,10 → 1500.0; α = 0,10, ε = 0,01, δ = 0,05 → 2520.0; α = 0,10, ε = 0,02, δ = 0,10 → 380.0; α = 0,10, ε = 0,02, δ = 0,05 → 650.0; α = 0,10, ε = 0,03, δ = 0,10 → 170.0; α = 0,10, ε = 0,03, δ = 0,05 → 290.0

| n | α | Rerata empiris | Rerata teori | Sb empiris | Sb teori | P(< 1 − α − 0,02) empiris | teori |
|---|---|---|---|---|---|---|---|
| 50.0 | 0,05 | 0,955 | 0,961 | 0,033 | 0,027 | 0,200 | 0,126 |
| 50.0 | 0,10 | 0,890 | 0,902 | 0,053 | 0,041 | 0,376 | 0,268 |
| 100.0 | 0,05 | 0,946 | 0,950 | 0,027 | 0,021 | 0,262 | 0,163 |
| 100.0 | 0,10 | 0,896 | 0,901 | 0,041 | 0,030 | 0,311 | 0,226 |
| 200.0 | 0,05 | 0,949 | 0,950 | 0,021 | 0,015 | 0,190 | 0,101 |
| 200.0 | 0,10 | 0,900 | 0,900 | 0,030 | 0,021 | 0,243 | 0,164 |
| 300.0 | 0,05 | 0,949 | 0,950 | 0,018 | 0,013 | 0,155 | 0,065 |
| 300.0 | 0,10 | 0,898 | 0,900 | 0,027 | 0,017 | 0,242 | 0,122 |
| 500.0 | 0,05 | 0,950 | 0,950 | 0,015 | 0,010 | 0,109 | 0,028 |
| 500.0 | 0,10 | 0,900 | 0,900 | 0,021 | 0,013 | 0,171 | 0,071 |

Rasio ragam empiris terhadap teori: 1,5–2,6.

## Penurunan mutu citra (LAC, α = 0,10, 200 pembagian ulang pertama)

| Gangguan | Tingkat | Cakupan, kalibrasi bersih | Rujukan, kalibrasi bersih | Cakupan, rekalibrasi n = 100 | Rujukan, rekalibrasi n = 100 |
|---|---|---|---|---|---|
| bersih | 0 | 0,902 | 0,197 | 0,901 | 0,207 |
| blur | 1 | 0,906 | 0,257 | 0,904 | 0,262 |
| blur | 2 | 0,718 | 0,396 | 0,900 | 0,950 |
| blur | 3 | 0,649 | 0,501 | 0,899 | 1,000 |
| contrast | 1 | 0,900 | 0,213 | 0,901 | 0,229 |
| contrast | 2 | 0,900 | 0,239 | 0,898 | 0,242 |
| contrast | 3 | 0,902 | 0,286 | 0,905 | 0,305 |
| jpeg | 1 | 0,908 | 0,251 | 0,905 | 0,254 |
| jpeg | 2 | 0,902 | 0,285 | 0,901 | 0,293 |
| jpeg | 3 | 0,875 | 0,379 | 0,903 | 0,508 |
| lowres | 1 | 0,892 | 0,285 | 0,901 | 0,336 |
| lowres | 2 | 0,772 | 0,396 | 0,902 | 0,840 |
| lowres | 3 | 0,663 | 0,476 | 0,903 | 1,000 |
| noise | 1 | 0,833 | 0,407 | 0,904 | 0,579 |
| noise | 2 | 0,603 | 0,385 | 0,904 | 0,969 |
| noise | 3 | 0,572 | 0,379 | 0,906 | 1,000 |
| photo | 1 | 0,900 | 0,282 | 0,900 | 0,293 |
| photo | 2 | 0,875 | 0,364 | 0,903 | 0,491 |
| photo | 3 | 0,774 | 0,527 | 0,900 | 0,938 |

## Kapasitas rujukan (LAC, 300 pembagian ulang; rerata ± sb)

| Kapasitas | α terpilih | 1 − α terpilih | Cakupan | Laju rujukan | Akurasi otomatis | Pneumonia terlewat |
|---|---|---|---|---|---|---|
| 10% | 0,139 ± 0,018 | 0,861 | 0,864 ± 0,013 | 0,092 ± 0,021 | 0,857 ± 0,013 | 0,023 ± 0,005 |
| 20% | 0,105 ± 0,015 | 0,895 | 0,897 ± 0,012 | 0,174 ± 0,033 | 0,879 ± 0,013 | 0,020 ± 0,004 |
| 30% | 0,080 ± 0,014 | 0,920 | 0,922 ± 0,012 | 0,272 ± 0,037 | 0,902 ± 0,014 | 0,017 ± 0,005 |
| 40% | 0,058 ± 0,011 | 0,942 | 0,943 ± 0,010 | 0,370 ± 0,036 | 0,921 ± 0,013 | 0,011 ± 0,003 |
