# CalcuMeal — Rekomendasi Resep Indonesia

**Bahasa Indonesia** · [English](README.en.md)

Sistem rekomendasi resep berbasis bahan masakan. CalcuMeal mengklasifikasikan bahan dengan **TF-IDF + LinearSVC**, lalu mengurutkan resep dalam kategori prediksi berdasarkan jumlah kata bahan yang cocok.

> Nama berkas `main_recipeNB.py` dipertahankan; model yang dipakai adalah LinearSVC, bukan Naive Bayes.

## Fitur

- Membersihkan baris tanpa bahan/kategori dan duplikasi pasangan bahan–kategori.
- Membagi data latih/uji secara terstratifikasi dengan rasio 80:20.
- Menyetel 18 kombinasi parameter melalui `GridSearchCV` dengan validasi silang terstratifikasi 5 lipatan dan skor macro F1.
- Menampilkan parameter terbaik, F1 validasi silang, akurasi uji, macro F1 uji, dan laporan klasifikasi.
- Menampilkan hingga tiga judul resep secara default berdasarkan kategori prediksi dan kecocokan kata bahan.

## Mulai cepat

Prasyarat: Python 3.10+ dan `pip`. Jalankan perintah dari direktori proyek agar berkas CSV ditemukan.

```bash
git clone https://github.com/yann-gamedev/indonesian-recipe-classification.git
cd indonesian-recipe-classification
python -m venv .venv
```

Aktifkan lingkungan virtual:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Pasang dependensi dan jalankan:

```bash
python -m pip install -r requirements.txt
python main_recipeNB.py
```

Program memuat data, melatih model, mengevaluasi hasil, lalu menampilkan rekomendasi untuk contoh bahan di akhir skrip. Pelatihan dijalankan ulang setiap kali program dimulai; model belum disimpan ke disk. Pencarian parameter menjalankan 90 fit validasi silang, kemudian satu refit, dan memakai seluruh inti CPU yang tersedia (`n_jobs=-1`). Waktu proses bergantung pada perangkat.

## Mengganti bahan masukan

Ubah nilai `bahan_user` pada blok `if __name__ == "__main__":` di `main_recipeNB.py`:

```python
bahan_user = "ayam, bawang merah, bawang putih, kecap manis, jahe, cabai rawit"
calcumeal.recommend(bahan_user, top_n=3)
```

Belum ada masukan interaktif atau argumen CLI. Gunakan kata bahan berbahasa Indonesia agar selaras dengan dataset.

## Dataset

Kedua CSV berisi **14.945 baris** sebelum pembersihan saat program berjalan, dengan delapan kategori:

| Kategori | Jumlah baris |
| --- | ---: |
| ayam | 1.803 |
| ikan | 1.863 |
| kambing | 1.874 |
| sapi | 1.920 |
| tahu | 1.633 |
| telur | 1.902 |
| tempe | 1.956 |
| udang | 1.994 |

- `cleaned_indonesian_food_recipes - indonesian_food_recipes.csv`: dipakai program; kolom `Category`, `Title`, dan `Ingredients`.
- `indonesian_food_recipes.csv`: data lebih lengkap, termasuk langkah memasak, URL sumber, dan kolom hasil pembersihan; tidak dibaca oleh skrip utama.

Kolom `URL` pada dataset lengkap menunjuk ke resep Cookpad. Asal pengumpulan dan lisensi dataset belum didokumentasikan dalam repositori. Periksa izin sumber sebelum menggunakan atau mendistribusikan ulang data; lisensi kode tidak otomatis memberi hak atas konten resep pihak ketiga.

## Cara kerja dan batasan

1. Hapus baris tanpa `Ingredients`/`Category` dan duplikasi pasangan kedua kolom tersebut.
2. Bentuk fitur TF-IDF dari teks bahan dan latih LinearSVC untuk memprediksi kategori.
3. Pilih resep dari kategori prediksi.
4. Hitung irisan kata unik antara masukan dan bahan setiap resep, lalu urutkan secara menurun.

Skor kecocokan adalah **jumlah kata yang cocok**, bukan probabilitas atau kemiripan semantik. Takaran, sinonim, dan hubungan antarfrasa tidak ditangani khusus. Resep dengan skor nol masih dapat muncul. Kandidat rekomendasi berasal dari seluruh data yang sudah dibersihkan; pemisahan latih/uji hanya dipakai untuk evaluasi klasifikasi. Hasil evaluasi dicetak saat dijalankan; repositori tidak menetapkan angka akurasi tetap.

## Struktur proyek

```text
.
├── README.md
├── README.en.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── .gitattributes
├── main_recipeNB.py
├── cleaned_indonesian_food_recipes - indonesian_food_recipes.csv
└── indonesian_food_recipes.csv
```

## Lisensi

Kode proyek menggunakan [Lisensi MIT](LICENSE). Hak atas dataset dan konten resep pihak ketiga tetap mengikuti ketentuan sumber masing-masing.
