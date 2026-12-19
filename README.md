# Analisis dan Peramalan Jumlah Pertanyaan Bulanan pada Stack Overflow Menggunakan SARIMA

Proyek UAS mata kuliah **Probabilitas dan Statistik** (Analisis Deret Waktu), Program Studi Sistem Informasi, Fakultas Teknik, Universitas Negeri Surabaya.

| | |
|---|---|
| **Kelas** | 2026D |
| **Dosen Pengampu** | Dr. Wiyli Yustanti, S.Si., M.Kom. |
| **Anggota** | Said Faruq Bahasuan (26051214108) |
| | Arivina Chrisdila Santoso (26051214243) |
| **Metode** | Analisis deret waktu (*time series*) dengan model SARIMA |
| **Bahasa/Tools** | Python (pandas, NumPy, SciPy, statsmodels, Matplotlib) |

---

## 1. Ringkasan Singkat

Jumlah pertanyaan baru di Stack Overflow turun sangat tajam, dari puncak **207.169 pertanyaan per bulan (Maret 2014)** menjadi hanya **836 pertanyaan (Oktober 2026)**. Di proyek ini kami:

1. menggambarkan pola tren dan musiman dari data bulanan tersebut,
2. mencari model SARIMA yang paling cocok dan memenuhi asumsi statistik,
3. mengukur seberapa akurat model itu dalam meramal, dan
4. meramalkan jumlah pertanyaan untuk 12 bulan ke depan (November 2026 sampai Oktober 2027).

**Hasil utamanya:** model **SARIMA(0,2,1)(1,0,0)₁₂** memberi galat peramalan (MAPE) **11,71%** pada data uji, lebih baik daripada ARIMA biasa (25,90%), *Exponential Smoothing* (32,36%), dan *naive drift* (139,79%). Model ini meramalkan jumlah pertanyaan akan turun ke sekitar **119 pertanyaan per bulan pada Oktober 2027** (interval prediksi 95%: 61 sampai 230).

---

## 2. Latar Belakang

Stack Overflow adalah platform tanya jawab untuk programmer. Pertanyaan dan jawaban di dalamnya menjadi basis pengetahuan terbuka yang dipakai banyak orang. Karena itu, jumlah pertanyaan baru per bulan bisa dipakai sebagai ukuran seberapa aktif komunitasnya.

Sejak akhir 2022, jumlah pertanyaan turun sangat cepat. Penelitian sebelumnya (Burtch dkk., 2024; del Rio-Chanona dkk., 2024) mengaitkan hal ini dengan munculnya *Large Language Model* (LLM) seperti ChatGPT, yang bisa menjawab masalah pemrograman secara langsung. Namun, penelitian yang ada kebanyakan membahas **dampak kausalnya**, sedangkan **pemodelan statistik untuk meramal** jumlah pertanyaan beberapa bulan ke depan belum banyak dibahas. Di situlah posisi proyek kami.

### Rumusan masalah

1. Bagaimana tren dan pola musiman jumlah pertanyaan bulanan Stack Overflow?
2. Model SARIMA apa yang paling sesuai, memenuhi asumsi residual, dan layak dibandingkan dengan model lain?
3. Seberapa akurat model terpilih saat meramal data uji dan pada validasi bergulir?
4. Berapa proyeksi jumlah pertanyaan untuk November 2026 sampai Oktober 2027?

---

## 3. Data

- **Sumber:** [DataHub, *Stack Overflow Questions per Month*](https://datahub.io/core/stack-overflow-questions) (data sekunder dari Stack Exchange API).
- **File:** `monthly-questions.csv`, berisi dua kolom: `month` (format `YYYY-MM`) dan `questions` (jumlah pertanyaan baru pada bulan itu).
- **Cakupan:** 219 observasi bulanan, Agustus 2008 sampai Oktober 2026.
- **Kualitas data:** tidak ada data kosong, tidak ada bulan duplikat, tidak ada bulan yang terlewat, dan semua nilai positif (jadi transformasi logaritma aman dipakai).
- **Catatan:** data hanya menghitung pertanyaan yang **masih tersedia** saat data diambil, sehingga pertanyaan yang sudah dihapus tidak ikut terhitung.

### Pembagian data

| Bagian | Periode | Jumlah bulan | Fungsi |
|---|---|---|---|
| Seluruh data | Agu 2008 sampai Okt 2026 | 219 | Visualisasi dan statistik deskriptif |
| Data pemodelan | Jan 2016 sampai Okt 2026 | 130 | Dasar pemodelan |
| Data latih | Jan 2016 sampai Okt 2025 | 118 | Memilih dan mengestimasi model |
| Data uji | Nov 2025 sampai Okt 2026 | 12 | Menguji akurasi (tidak dipakai saat memilih model) |

Kami memakai data sejak 2016 karena periode itu adalah fase "dewasa" platform hingga masa penurunan, dan jumlah datanya tetap memenuhi syarat minimal 100 titik waktu. Pengaruh pemilihan titik awal ini kami uji sendiri di bagian uji sensitivitas.

---

## 4. Metode yang Dipakai (Dijelaskan Singkat)

Alur analisis ada di notebook `UAS_Probstat_Stackoverflow_8.ipynb` dan berjalan berurutan:

| Langkah | Apa yang dilakukan | Kenapa perlu |
|---|---|---|
| 1. Eksplorasi data | Statistik deskriptif, grafik, dan dekomposisi (tren, musiman, sisa) | Mengenali pola data sebelum dimodelkan |
| 2. Transformasi log | Data diubah dengan logaritma natural | Nilai data berubah dari ratusan ribu menjadi ratusan, sehingga variansnya perlu distabilkan |
| 3. Uji stasioneritas | Uji ADF dan KPSS, lalu *differencing* | SARIMA mensyaratkan data stasioner (rata-rata dan variansnya tidak berubah terhadap waktu) |
| 4. Plot ACF/PACF | Melihat hubungan data dengan data bulan-bulan sebelumnya | Menentukan kisaran orde model |
| 5. Pencarian model | Mencoba banyak kombinasi orde SARIMA, lalu dibandingkan dengan ARIMA non-musiman, ETS, dan 4 metode sederhana | Memastikan model terpilih memang lebih baik dari alternatifnya |
| 6. Diagnostik residual | Uji Ljung–Box, Shapiro–Wilk, Jarque–Bera, ARCH-LM | Memastikan sisa model berupa *white noise* (tidak ada pola yang terlewat) |
| 7. Evaluasi | MAE, RMSE, MAPE, ME pada data uji, plus validasi *rolling-origin* 3 lipatan | Mengukur akurasi secara jujur, tidak hanya pada satu periode |
| 8. Uji sensitivitas | Mengulang prosedur dengan titik awal data 2014, 2016, dan 2018 | Mengecek apakah hasil bergantung pada titik awal yang kami pilih |
| 9. Peramalan | Model diestimasi ulang pada 130 data, lalu meramal 12 bulan | Menjawab rumusan masalah ke-4 |

### Istilah penting

- **Stasioner:** deret yang rata-rata dan variansnya relatif stabil sepanjang waktu. Data yang terus turun jelas belum stasioner.
- **Differencing:** mengurangkan nilai bulan sekarang dengan bulan sebelumnya untuk menghilangkan tren. Data kami perlu dilakukan dua kali (d = 2).
- **SARIMA(p,d,q)(P,D,Q)ₛ:** model ARIMA yang ditambah komponen musiman. Di sini *s* = 12 karena polanya berulang tiap 12 bulan.
- **AIC:** skor untuk membandingkan model yang sejenis. Semakin kecil semakin baik, tetapi tidak cukup dipakai sendirian.
- **White noise:** kondisi ketika sisa (residual) model sudah acak. Artinya model sudah menangkap pola yang ada.
- **MAPE:** rata-rata persentase kesalahan peramalan. Menurut kriteria Lewis (1982): di bawah 10% sangat baik, 10 sampai 20% baik, 20 sampai 50% cukup, di atas 50% tidak akurat.
- **Rolling-origin:** model diuji berulang pada beberapa periode berbeda, bukan hanya satu periode, supaya penilaian akurasinya lebih kuat.

### Aturan pemilihan model akhir

Aturan ditetapkan **sebelum** melihat data uji. Model akhir adalah model dengan MAPE validasi terendah di antara model yang: (a) konvergen, (b) lolos *white noise* (Ljung–Box lag 12 dan 24), (c) lolos normalitas residual (Shapiro–Wilk dan Jarque–Bera), dan (d) seluruh parameternya signifikan (p < 0,05).

---

## 5. Hasil Utama

### 5.1 Tren dan pola musiman

- Jumlah pertanyaan naik pesat pada 2008 sampai 2013, mencapai puncak **207.169 (Maret 2014)**, melandai pada 2016 sampai 2022, lalu **turun sangat tajam sejak akhir 2022**.
- Perubahan tahunan (YoY): −3,8% sampai −17,3% sebelum 2023, lalu **−41,0% (2023), −49,4% (2024), −72,7% (2025)**, dan **−78,5%** pada 10 bulan pertama 2026.
- Ada pola musiman tahunan yang cukup jelas: kekuatan musiman **Fₛ = 0,444** (sedang) dan uji Kruskal–Wallis **H = 56,963, p < 0,001**. Puncak musiman jatuh pada **Maret (+9,2%)** dan **Mei (+4,9%)**, titik terendah pada **Desember (−8,5%)** dan **September (−5,4%)**.

<p align="center">
  <img src="output/g1_data.png" alt="Jumlah pertanyaan bulanan Stack Overflow 2008-2026" width="85%">
</p>

### 5.2 Stasioneritas

| Transformasi | Keputusan |
|---|---|
| Level (log) | Tidak stasioner |
| Differencing 1 kali (d = 1) | Tidak stasioner |
| **Differencing 2 kali (d = 2)** | **Stasioner** (ADF p = 0,004; KPSS p = 0,100) |
| d = 1 dan musiman D = 1 | Stasioner |

Karena itu, model utama memakai **d = 2**.

### 5.3 Model terpilih

**SARIMA(0,2,1)(1,0,0)₁₂** pada skala logaritma natural:

```
(1 − 0,580 B¹²)(1 − B)² ln(Yₜ) = (1 − 0,934 B) εₜ
```

| Parameter | Koefisien | p-value |
|---|---|---|
| MA(1), θ₁ | −0,9339 | < 0,001 |
| SAR(12), Φ₁ | 0,5803 | < 0,001 |

Semua parameter signifikan. Dari enam keluarga model yang dicoba, **hanya model ini yang sekaligus lolos white noise, lolos normalitas, dan semua parameternya signifikan**, dengan jumlah parameter yang hemat (hanya dua).

### 5.4 Diagnostik residual

| Uji | p-value | Keputusan |
|---|---|---|
| Ljung–Box lag 12 | 0,628 | Tidak ada autokorelasi |
| Ljung–Box lag 24 | 0,073 | Tidak ada autokorelasi |
| Shapiro–Wilk | 0,104 | Residual normal |
| Jarque–Bera | 0,124 | Residual normal |
| ARCH-LM (12 lag) | 0,782 | Tidak ada efek ARCH |
| Rasio varians awal–akhir | 0,007 | Varians **berbeda** antarperiode |

Satu catatan jujur: uji rasio varians menolak kehomogenan varians. Artinya variasi galat tidak sepenuhnya konstan (fluktuasi persentase meningkat di masa penurunan tajam), sehingga **interval prediksi sebaiknya ditafsirkan dengan hati-hati**.

<p align="center">
  <img src="output/g4_diagnostik.png" alt="Diagnostik residual SARIMA(0,2,1)(1,0,0)12" width="85%">
</p>

### 5.5 Akurasi pada data uji (Nov 2025 sampai Okt 2026)

| Model | MAE | RMSE | MAPE (%) |
|---|---|---|---|
| **SARIMA(0,2,1)(1,0,0)₁₂ (terpilih)** | **207,2** | **255,9** | **11,71** |
| Drift lokal (12 bulan) | 294,8 | 353,0 | 20,45 |
| ARIMA(1,2,1) non-musiman | 370,9 | 445,6 | 25,90 |
| ETS(A,A,A) | 494,0 | 520,7 | 32,36 |
| SARIMA(2,1,2)(1,0,1)₁₂ + tren c (d = 1) | 1.121,9 | 1.167,4 | 69,67 |
| SARIMA(1,1,0)(1,0,1)₁₂ + tren t (d = 1) | 279,2 | 309,3 | 15,82 |
| SARIMA(2,1,2)(1,1,1)₁₂ (d = 1, D = 1) | 1.342,3 | 1.408,5 | 84,11 |
| Naive drift | 1.962,2 | 2.139,4 | 139,79 |
| Naive | 2.851,0 | 3.154,0 | 207,27 |
| Naive musiman | 9.105,8 | 10.024,3 | 401,68 |

Dengan MAPE 11,71%, model terpilih masuk kategori **"baik"** menurut kriteria Lewis (1982). Metode *baseline* klasik (naive, naive musiman, naive drift) gagal total karena data mengalami perubahan struktural yang sangat cepat.

Nilai ME model terpilih adalah −87,5, artinya model cenderung **sedikit meramal terlalu tinggi**, terutama pada Juli sampai Oktober 2026 saat penurunan aktual lebih curam dari ekstrapolasi model (galat 18,4% sampai 30,4%).

<p align="center">
  <img src="output/g5_data_uji.png" alt="Perbandingan data aktual dan ramalan pada data uji" width="85%">
</p>

### 5.6 Validasi rolling-origin (MAPE, %)

| Model | Lipatan 1 (Nov 2023–Okt 2024) | Lipatan 2 (Nov 2024–Okt 2025) | Lipatan 3 (Nov 2025–Okt 2026) | Rata-rata |
|---|---|---|---|---|
| SARIMA (d = 2, D = 0) | 8,29 | 56,13 | 11,71 | 25,38 |
| ARIMA (d = 2) | 13,09 | 57,94 | 25,90 | 32,31 |
| SARIMA (d = 1, tren t) | 7,90 | 51,44 | 15,82 | 25,06 |
| ETS | 14,99 | 58,59 | 32,36 | 35,31 |
| Drift lokal (12 bulan) | 8,38 | 53,12 | 20,45 | 27,32 |

Semua model mengalami lonjakan galat pada **Lipatan 2**, karena periode itu penurunan jauh lebih cepat (−72,7% YoY) dibandingkan tahun sebelumnya (−49,4%). Model SARIMA (d = 1, tren t) punya rata-rata MAPE sedikit lebih rendah (25,06 dibanding 25,38), tetapi **gagal uji normalitas Jarque–Bera** (p = 0,042). Sesuai aturan yang sudah ditetapkan di awal, SARIMA(0,2,1)(1,0,0)₁₂ tetap dipilih.

### 5.7 Uji sensitivitas titik awal (MAPE data uji, %)

| Model | Mulai Jan 2014 (n = 154) | Mulai Jan 2016 (n = 130) | Mulai Jan 2018 (n = 106) |
|---|---|---|---|
| SARIMA (d = 2, D = 0) | 22,68 | **11,71** | 23,11 |
| ARIMA (d = 2) | 27,58 | 25,90 | 32,91 |
| SARIMA (d = 1, tren t) | 25,16 | 15,82 | 13,53 |
| ETS | 34,80 | 32,36 | 32,71 |

Model musiman secara konsisten mengalahkan ARIMA non-musiman dan ETS. Namun, nilai MAPE **cukup sensitif terhadap pemilihan titik awal** (SARIMA d = 2 berkisar 11,71% sampai 23,11%), jadi hasil 11,71% sebaiknya dibaca sebagai hasil terbaik pada jendela 2016, bukan jaminan di semua jendela.

### 5.8 Peramalan 12 bulan ke depan

Model diestimasi ulang menggunakan seluruh 130 observasi (θ₁ = −0,932; Φ₁ = 0,563; keduanya p < 0,001).

| Bulan | Ramalan | Batas Bawah 95% | Batas Atas 95% |
|---|---|---|---|
| Nov 2026 | 777 | 677 | 891 |
| Des 2026 | 625 | 511 | 764 |
| Jan 2027 | 536 | 416 | 691 |
| Feb 2027 | 452 | 334 | 612 |
| Mar 2027 | 414 | 292 | 588 |
| Apr 2027 | 333 | 224 | 494 |
| Mei 2027 | 283 | 182 | 439 |
| Jun 2027 | 239 | 148 | 389 |
| Jul 2027 | 181 | 107 | 306 |
| Agu 2027 | 154 | 87 | 273 |
| Sep 2027 | 137 | 74 | 253 |
| Okt 2027 | 119 | 61 | 230 |

<p align="center">
  <img src="output/g6_ramalan.png" alt="Peramalan 12 bulan ke depan" width="85%">
</p>

### 5.9 Ringkasan uji hipotesis (α = 0,05)

| Pengujian | p-value | Keputusan | Artinya |
|---|---|---|---|
| Stasioneritas ADF (d = 2), H₀: ada akar unit | 0,004 | Tolak H₀ | Deret stasioner |
| Stasioneritas KPSS (d = 2), H₀: stasioner | 0,100 | Gagal tolak H₀ | Deret stasioner |
| Musiman Kruskal–Wallis, H₀: tidak ada beda antarbulan | < 0,001 | Tolak H₀ | Ada perbedaan antarbulan |
| Parameter MA(1), H₀: koefisien = 0 | < 0,001 | Tolak H₀ | Parameter signifikan |
| Parameter SAR(12), H₀: koefisien = 0 | < 0,001 | Tolak H₀ | Parameter signifikan |
| Ljung–Box lag 12, H₀: white noise | 0,769 | Gagal tolak H₀ | Tidak ada autokorelasi |
| Ljung–Box lag 24, H₀: white noise | 0,206 | Gagal tolak H₀ | Tidak ada autokorelasi |

(Catatan: nilai p KPSS dibatasi pada rentang 0,010 sampai 0,100 oleh tabel kritis pustaka statsmodels.)

---

## 6. Kesimpulan

1. Jumlah pertanyaan bulanan Stack Overflow punya **tren menurun yang makin cepat setelah 2022** dan **pola musiman tahunan** berkekuatan sedang.
2. Data menjadi stasioner setelah transformasi log dan *differencing* dua kali. Model terbaik adalah **SARIMA(0,2,1)(1,0,0)₁₂**: lolos *white noise*, lolos normalitas, semua parameter signifikan, dan hemat parameter.
3. Pada data uji, model mencapai **MAPE 11,71% (kategori baik)** dan mengungguli ARIMA, ETS, serta metode *baseline*. Rata-rata MAPE validasi *rolling-origin* tiga lipatan adalah 25,38%.
4. Jumlah pertanyaan diramalkan turun dari **836 (Okt 2026) menjadi sekitar 119 (Okt 2027)**.

### Keterbatasan

1. Data hanya mencakup pertanyaan yang masih ada saat pengambilan data, sehingga pertanyaan yang dihapus tidak terhitung.
2. Titik awal pemodelan (2016) ditentukan peneliti. Uji sensitivitas menunjukkan akurasi cukup berubah-ubah terhadap pilihan ini.
3. Varians residual tidak sepenuhnya homogen, sehingga interval prediksi perlu dibaca hati-hati.
4. Koefisien MA(1) mendekati −1, yang bisa menjadi tanda potensi *over-differencing*. Meski begitu, perbandingan dengan model d = 1 menunjukkan komponen kelengkungan tren memang dibutuhkan data.
5. Model ini **univariat** (hanya memakai data jumlah pertanyaan itu sendiri), jadi **tidak membuktikan hubungan sebab-akibat** antara rilis ChatGPT dan penurunan pertanyaan. Penurunan sudah terlihat berlangsung perlahan sejak sebelum November 2022.

### Saran pengembangan

- Menambahkan variabel eksogen (misalnya indeks adopsi LLM) lewat model **SARIMAX**.
- Memakai model yang menangani varians tidak konstan (misalnya ARCH/GARCH) atau model perubahan struktural.
- Membandingkan dengan pendekatan pembelajaran mesin seperti Prophet atau LSTM.

---

## 7. Struktur Repositori

```
.
├── README.md
├── UAS_Probstat_Stackoverflow_8.ipynb   # notebook analisis lengkap (kode + penjelasan)
├── monthly-questions.csv                # dataset mentah (DataHub)
├── UAS_DeretWaktu_Kelompok_2026D.pdf    # artikel laporan lengkap
└── output/                              # dibuat otomatis saat notebook dijalankan
    ├── g1_data.png ... g6_ramalan.png   # grafik (300 dpi)
    └── tabel*.csv                       # seluruh tabel hasil dalam format CSV
```

## 8. Cara Menjalankan

1. Pastikan Python 3 sudah terpasang, lalu pasang pustaka yang dibutuhkan:

   ```bash
   pip install pandas numpy scipy statsmodels matplotlib jupyter
   ```

2. Letakkan `monthly-questions.csv` satu folder dengan notebook.
3. Buka notebook dan jalankan seluruh sel berurutan (*Run All*):

   ```bash
   jupyter notebook UAS_Probstat_Stackoverflow_8.ipynb
   ```

4. Semua grafik dan tabel akan tersimpan di folder `output/`.

Seluruh parameter analisis (periode pemodelan, jumlah bulan uji, rentang orde, dan lainnya) dikumpulkan di satu sel pada bagian "Parameter analisis" agar mudah ditelusuri. *Random seed* diset ke **42** untuk replikasi (estimasi model sendiri bersifat deterministik).

---

## 9. Kontribusi Anggota

- **Said Faruq Bahasuan (26051214108):** pengumpulan dan pemeriksaan kualitas data, pengembangan notebook Python, pemodelan SARIMA, validasi *rolling-origin*, dan analisis diagnostik residual.
- **Arivina Chrisdila Santoso (26051214243):** kajian pustaka dan penelitian terdahulu, penyusunan landasan teori, interpretasi hasil dalam konteks sistem informasi, serta penulisan dan penyuntingan naskah akhir.

## 10. Referensi Utama

- DataHub. (2026). *Stack Overflow questions per month* [Data set]. https://datahub.io/core/stack-overflow-questions
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts.
- Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). *Time series analysis: Forecasting and control* (5th ed.). Wiley.
- Burtch, G., Lee, D., & Chen, Z. (2024). The consequences of generative AI for online knowledge communities. *Scientific Reports, 14*, 10413. https://doi.org/10.1038/s41598-024-61221-0
- del Rio-Chanona, R. M., Laurentsyeva, N., & Wachs, J. (2024). Large language models reduce public knowledge sharing on online Q&A platforms. *PNAS Nexus, 3*(9), pgae400. https://doi.org/10.1093/pnasnexus/pgae400
- Lewis, C. D. (1982). *Industrial and business forecasting methods*. Butterworth Scientific.
- Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference* (pp. 92–96).

Daftar referensi lengkap ada pada artikel `UAS_DeretWaktu_Kelompok_2026D.pdf`.
