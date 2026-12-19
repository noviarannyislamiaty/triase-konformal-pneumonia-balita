# Prediksi Konformal Bersyarat Kelas untuk Triase Rontgen Dada Balita

[![Buka di Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/noviarannyislamiaty/triase-konformal-pneumonia-balita/blob/main/notebook/pneumonia_konformal_colab.ipynb)
[![Uji](https://github.com/noviarannyislamiaty/triase-konformal-pneumonia-balita/actions/workflows/uji.yml/badge.svg)](https://github.com/noviarannyislamiaty/triase-konformal-pneumonia-balita/actions/workflows/uji.yml)

Kode pendamping artikel:

> Noviaranny Islamiaty. *Prediksi Konformal Bersyarat Kelas untuk Triase Rontgen Dada Balita: Jaminan Cakupan, Ukuran Kalibrasi Lokal, dan Ketahanan terhadap Penurunan Mutu Citra.* Naskah dikirim ke StatMat: Jurnal Statistika dan Matematika, Universitas Pamulang.

Rontgen dada balita diklasifikasikan ke tiga kelas (normal, pneumonia bakteri, pneumonia virus) dengan CNN. Prediksi konformal *split* lalu mengubah keluarannya menjadi himpunan label. Kasus dengan himpunan berisi satu kelas diputuskan otomatis; kasus lain dirujuk ke dokter.

## Isi repositori

| Lokasi | Isi |
|---|---|
| `notebook/pneumonia_konformal_colab.ipynb` | Notebook lengkap **beserta keluaran** dari eksekusi penuh di Google Colab (GPU Tesla T4). Semua angka di artikel berasal dari eksekusi ini. |
| `notebook/arsip/eksekusi_pertama.ipynb` | Eksekusi penuh pertama (Colab T4) dengan kode dan pembagian data yang sama. Angkanya sedikit berbeda karena pelatihan GPU tidak deterministik, tetapi polanya sama; artikel menyebutnya sebagai pemeriksaan ketahanan. Perbaikan `.copy()` pandas belum ada di versi ini. |
| `src/konformal.py` | Fungsi inti (pembagian per kelompok pasien, LAC, APS, RAPS, Mondrian, metrik himpunan, distribusi Beta, *n* minimum), disalin apa adanya dari notebook supaya dapat diuji tanpa GPU. |
| `tests/` | 31 uji `pytest`: jaminan cakupan pada data sintetis, Tabel 5 dan peluang teori Tabel 6, koreksi efek desain, serta kecocokan `src/`, tabel hasil, dan angka utama dengan keluaran notebook. |
| `scripts/uji_cepat.py` | Menjalankan seluruh notebook dari awal sampai akhir dalam mode uji (`QUICK_TEST=1`, data sintetis, CPU, ±3 menit). |
| `scripts/reproduksi_dari_logit.py` | Menghitung ulang **semua** tabel analisis dari logit yang tersimpan (tanpa GPU dan tanpa citra, ±3 menit) lalu mencocokkannya angka demi angka dengan `hasil/tabel`. |
| `scripts/buat_ringkasan.py` | Menulis `hasil/ringkasan_angka.md` langsung dari tabel hasil. |
| `hasil/tabel/` | Semua tabel CSV dan JSON yang dibuat notebook pada eksekusi yang dilaporkan. |
| `hasil/data/` | Logit sembilan model (validasi dan *pool* di 19 kondisi), label validasi dan *pool*, indeks kelompok pasien, serta hasil per pembagian ulang. |
| `hasil/gambar/` | Gambar yang dibuat notebook. |
| `hasil/ringkasan_angka.md` | Ringkasan angka yang dipakai di artikel. |

## Menjalankan ulang

**Google Colab (disarankan).** Klik lencana *Buka di Colab*, pilih *Runtime → Change runtime type → T4 GPU*, lalu *Runtime → Run all*. Data (±1,23 GB) diunduh otomatis tanpa login. Seluruh tabel (CSV) dan gambar (PNG 300 dpi) tersimpan di folder `hasil/` dan dikemas menjadi `hasil_pneumonia_konformal.zip`. Pada eksekusi yang dilaporkan, pelatihan 3 arsitektur × 3 benih memakan 35,2 menit.

**Uji kode tanpa GPU dan tanpa unduhan data:**

```bash
pip install -r requirements.txt
pytest -q                                # 31 uji, ±10 detik
python scripts/uji_cepat.py              # seluruh notebook dalam mode uji, ±3 menit di CPU
python scripts/reproduksi_dari_logit.py  # hitung ulang semua tabel dari logit, ±3 menit di CPU
```

Mode uji memakai data sintetis kecil dan model tanpa bobot ImageNet, jadi angkanya tidak bermakna. Tujuannya hanya memastikan setiap sel berjalan.

## Data

Kermany D, Zhang K, Goldbaum M. *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*. Mendeley Data, V2, 2018. doi:[10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2). Lisensi CC BY 4.0.

Data **tidak** disimpan di repositori ini. Server Mendeley menolak unduhan dari Colab, sehingga notebook mengambil salinan publik yang sama di Hugging Face ([`hf-vision/chest-xray-pneumonia`](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia), revisi `c1a67c18df`, CC BY 4.0). Salinan itu menyimpan byte JPEG asli beserta nama berkasnya. Notebook mencocokkan jumlah citra per kelas dengan rilis Mendeley V2 (Normal 1.583, Bakteri 2.780, Virus 1.493; total 5.856) dan mencatat revisi yang diunduh di `hasil/tabel/sumber_data.json`.

## Rancangan singkat

1. **Audit kebocoran.** Kunci pasien dari nama berkas (`personN`, `IM-xxxx`) digabung dengan duplikat persis (MD5) dan duplikat nyaris identik (korelasi Pearson thumbnail 32 × 32 ≥ 0,98) melalui *union-find*. Hasilnya 3.118 kelompok pasien. Pada pembagian bawaan, 170 kunci pasien muncul sekaligus di set latih dan set uji. Sebagai pembanding, kriteria *dHash* Hamming ≤ 2 akan menyusutkan 3.119 kunci menjadi 440 kelompok, terlalu longgar untuk rontgen dada.
2. **Pembagian per kelompok** (benih 2026): latih 60%, validasi 10%, *pool* konformal 30%.
3. **Model:** DenseNet-121, EfficientNet-B0, dan ResNet-50 (bobot ImageNet), masing-masing 3 benih, ditambah *deep ensemble*. Kalibrasi memakai *temperature scaling* pada set validasi.
4. **Prediksi konformal:** LAC, APS, RAPS, dan Mondrian pada 1.000 pembagian ulang kalibrasi–uji per kelompok pasien.
5. **Analisis tambahan:** (i) ukuran kalibrasi lokal dari distribusi Beta cakupan bersyarat-kalibrasi, (ii) enam jenis penurunan mutu citra dengan rekalibrasi lokal, dan (iii) pemilihan α menurut kapasitas rujukan.

## Hasil utama (ensembel DenseNet-121, *pool* bersih)

| α | Metode | Cakupan | Cakupan Virus | Rerata \|C\| | Diputuskan otomatis | Akurasi otomatis | Pneumonia terlewat |
|---|---|---|---|---|---|---|---|
| 0,10 | LAC | 0,901 | 0,848 | 1,19 | 80,6% | 0,883 | 2,0% |
| 0,10 | Mondrian | 0,901 | 0,898 | 1,24 | 72,6% | 0,886 | 0,8% |
| 0,05 | LAC | 0,950 | 0,931 | 1,42 | 58,8% | 0,928 | 1,0% |
| 0,05 | Mondrian | 0,950 | 0,948 | 1,47 | 53,4% | 0,918 | 0,7% |

Untuk menjaga cakupan dalam dua poin persentase dari target 90% dengan peluang 90%, kalibrasi memerlukan sedikitnya 380 pengamatan yang saling bebas. Rincian lain ada di `hasil/ringkasan_angka.md`.

## Catatan untuk pembaca

- **Determinisme.** Pelatihan di GPU tidak sepenuhnya deterministik walaupun benihnya tetap, sehingga menjalankan ulang notebook dapat memberi angka yang sedikit berbeda (kesimpulannya tetap sama). Angka di artikel berasal dari eksekusi yang keluarannya tersimpan di notebook dan di `hasil/`. Eksekusi pertama disimpan di `notebook/arsip/` sebagai pembanding: macro-F1 ketiga ensembel 0,820–0,827 (eksekusi utama 0,823–0,827), cakupan Virus LAC pada α = 0,10 sebesar 0,816 (0,848), dan Mondrian menjaga ketiga kelas sekitar 0,90 pada keduanya. Semua analisis sesudah pelatihan dapat diperiksa ulang secara persis dari logit dengan `scripts/reproduksi_dari_logit.py`.

- **Analisis 3 (kapasitas rujukan).** Kode memilih α dengan menghitung kuantil dari separuh kedua set kalibrasi (c₂) dan mengukur laju rujukan pada separuh pertama (c₁). Himpunan untuk set uji juga dibentuk dari kuantil c₂. Karena c₂ ikut menentukan α, jaminan sampel berhingga tidak berlaku persis untuk α terpilih. Secara empiris, cakupan yang terwujud tetap sedikit di atas 1 − α terpilih pada keempat kapasitas (lihat `hasil/ringkasan_angka.md`). Untuk penerapan, pilih α hanya dari c₁. Hal ini juga dinyatakan di artikel.
- **Kunci nama berkas** bukan identitas pasien yang terverifikasi. Penggabungan duplikat mengurangi kemungkinan kebocoran, tetapi tidak menghilangkannya.
- **Kompatibilitas pandas ≥ 3.** Pada `group_split`, `.to_numpy()` diikuti `.copy()` karena pandas ≥ 3 mengembalikan larik hanya-baca sehingga `rng.shuffle` gagal. Perubahan ini tidak mengubah pembagian data (Tabel 1 sama persis dengan eksekusi sebelum perbaikan).

## Lingkungan eksekusi yang dilaporkan

Google Colab, Python 3.13.18, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, GPU Tesla T4. Benih pelatihan 0, 1, dan 2; benih pembagian data 2026. Data: revisi Hugging Face `c1a67c18df`.

## Sitasi

Lihat `CITATION.cff`. Kalau memakai data, sitasi juga Kermany dkk. (2018) di atas.

## Lisensi

Kode berlisensi MIT (lihat `LICENSE`). Data tetap mengikuti lisensi CC BY 4.0 dari pemiliknya.
