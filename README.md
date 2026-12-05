# DeliverIQ: Sistem Prediksi Risiko Keterlambatan Pengiriman

DeliverIQ adalah mesin prediksi risiko keterlambatan pengiriman berbasis *machine learning* yang dibangun pada dataset Olist Brazilian E-Commerce (`96.456` pesanan selesai). Proyek ini melanjutkan dashboard analitik deskriptif (Fase 1) menjadi layanan prediksi operasional (Fase 2) dengan batas waktu prediksi ketat pada titik persetujuan pesanan (`T0 = order_approved_at`), validasi kronologis, penjelasan lokal SHAP, dan simulasi batas kewaspadaan (*threshold tuning*).

## Tautan Demo & Repositori

| Akses                           | Tautan                                                                       |
| :------------------------------ | :--------------------------------------------------------------------------- |
| Aplikasi Web (Vercel)           | [deliveriq-risk-engine.vercel.app](https://deliveriq-risk-engine.vercel.app/) |
| Repositori Kode Sumber (GitHub) | `https://github.com/HenMahen/deliveriq-risk-engine`                        |
| Dokumentasi REST API (Lokal)    | `http://127.0.0.1:8000/docs`                                               |

## Ringkasan Arsitektur

1. **Audit Data & Pencegahan Kebocoran (`src/audit_data.py`):** Memeriksa skema seluruh tabel inti, mengukur ketimpangan kelas (`8,11%` terlambat), mendeteksi pergeseran tren bulanan, dan membuang seluruh kolom pasca T0 (`order_delivered_carrier_date`, `order_delivered_customer_date`, `order_status`, dan `order_reviews.csv`).
2. **Rekayasa Fitur & Pemisahan Waktu (`src/features.py`):** Meringkas tabel item, produk, dan pembayaran ke level pesanan unik (`1 baris = 1 order_id`), menyaring `29` koordinat GPS nyasar di luar Brazil sebelum menghitung jarak Haversine, membagi data secara kronologis (`70%` Train / `15%` Validation / `15%` Test), serta menghitung riwayat keterlambatan penjual dan rute menggunakan *expanding window* masa lalu dengan *Bayesian smoothing*.
3. **Pelatihan Model, Kalibrasi & SHAP (`src/train.py`):** Memasang seluruh langkah preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) di dalam `sklearn.pipeline.Pipeline` khusus pada data Train, membandingkan `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, dan `HistGradientBoostingClassifier`, memilih model terbaik berdasarkan PR-AUC pada Validation Set, serta mengekspor nilai SHAP global dan grafik diagnostik.
4. **Modul Inferensi & Pengujian (`src/predict.py`, `tests/`):** Menyediakan fungsi `predict_single` dan `predict_batch` terpisah dari antarmuka web, lengkap dengan validasi skema, SHAP lokal per pesanan, saran tindakan operasional berbahasa Indonesia, dan `13` pengujian otomatis (`pytest`).
5. **Aplikasi Web & REST API (`api/index.py`, `frontend/`):** Menyajikan backend FastAPI (siap jalan di Vercel Serverless maupun server lokal) beserta konsol web React, TypeScript, Tailwind CSS, dan Recharts dalam bahasa Indonesia pada tiga halaman utama: Prediksi & Alasan, Simulator Batas Risiko, serta Evaluasi & Audit Data.

## Struktur Repositori

| Jalur                                     | Fungsi                                                                                  |
| :---------------------------------------- | :-------------------------------------------------------------------------------------- |
| `src/audit_data.py`                     | Step 1 audit skema, populasi, tren bulanan, dan aturan anti kebocoran data T0           |
| `src/features.py`                       | Step 2 agregasi level pesanan, jarak Haversine, dan pemisahan waktu kronologis          |
| `src/train.py`                          | Step 3 pipeline preprocessing, perbandingan 4 model, kalibrasi, dan SHAP global         |
| `src/predict.py`                        | Step 4 modul inferensi (`predict_single`, `predict_batch`) dan SHAP lokal           |
| `api/index.py`                          | Step 5 backend REST API FastAPI (entrypoint Vercel sekaligus server lokal)              |
| `frontend/`                             | Step 5 antarmuka web React, TypeScript, Tailwind CSS, dan Recharts                      |
| `notebooks/01_eda_leakage_audit.ipynb`  | Notebook eksplorasi data dan verifikasi daftar hitam kolom                              |
| `artifacts/`                            | Model terlatih (`deliveriq_model.joblib`), metrik, tabel lookup, dan grafik           |
| `data/processed/sample_test_orders.csv` | Sampel ringan `200` pesanan dari Test Set untuk uji unggah CSV                        |
| `tests/`                                | Pengujian otomatis pipeline ML dan endpoint API (`test_pipeline.py`, `test_api.py`) |
| `vercel.json`                           | Konfigurasi build React dan fungsi serverless Python FastAPI di Vercel                  |
| `requirements.txt`                      | Dependensi runtime produksi untuk layanan API dan inferensi                             |
| `requirements-dev.txt`                  | Dependensi tambahan untuk training ulang, plotting, dan pengujian lokal                 |

## Temuan Utama Data & Pemodelan

### Kualitas Populasi & Pemisahan Waktu

* **Populasi data:** Dari `99.441` pesanan mentah, `96.456` pesanan berstatus selesai (`97,0%`) dipertahankan dengan timestamp lengkap (`2.985` atau `3,0%` dikeluarkan dan dicatat sebagai bias seleksi di `artifacts/leakage_audit.json`).
* **Ketimpangan kelas:** `7.826` terlambat (`8,11%`) berbanding `88.630` tepat waktu (`91,89%`). Karena akurasi polos sudah mencapai `91,89%`, evaluasi difokuskan pada **PR-AUC**, **ROC-AUC**, **Brier Score**, **Recall**, **Precision**, dan **F1**.
* **Pemisahan kronologis (`order_approved_at`):**
  * **Train (`70%`):** `67.519` baris | `9,02%` telat | `2016-09-15` s.d. `2018-04-16`
  * **Validation (`15%`):** `14.468` baris | `5,38%` telat | `2018-04-16` s.d. `2018-06-21` (`9,65%` penjual baru)
  * **Test (`15%`):** `14.469` baris | `6,60%` telat | `2018-06-21` s.d. `2018-08-29` (`25,14%` penjual baru)

### Hasil Perbandingan 4 Model

| Model                                                          |      Val PR-AUC      |     Val ROC-AUC     |      Val Brier      |     Test PR-AUC     |     Test ROC-AUC     |      Test Brier      |         Test F1 (Batas)         |
| :------------------------------------------------------------- | :------------------: | :------------------: | :------------------: | :------------------: | :------------------: | :------------------: | :-----------------------------: |
| `DummyClassifier (prior)`                                    |      `0.0538`      |      `0.5000`      |      `0.0522`      |      `0.0660`      |      `0.5000`      |      `0.0622`      |      `0.0000` (`0.50`)      |
| `LogisticRegression (balanced)`                              |      `0.1439`      |      `0.7393`      |      `0.3064`      |      `0.0993`      |      `0.6204`      |      `0.3915`      |      `0.1148` (`0.80`)      |
| `RandomForest (balanced)`                                    |      `0.1265`      |      `0.7158`      |      `0.1901`      |      `0.0635`      |      `0.4720`      |      `0.2163`      |      `0.0952` (`0.60`)      |
| **`HistGradientBoostingClassifier (native log-loss)`** | **`0.1977`** | **`0.7780`** | **`0.0478`** | **`0.0959`** | **`0.6044`** | **`0.0727`** | **`0.1223`** (`0.16`) |

* **Keunggulan HistGradientBoosting:** Mencapai kenaikan `3,67x` pada PR-AUC Validation dibanding Dummy (`0,1977` vs `0,0538`), menghasilkan probabilitas yang jauh lebih terkalibrasi (`Brier 0,0478` Val / `0,0727` Test) dibanding model yang memakai `class_weight="balanced"`, serta berjalan mulus di serverless Linux tanpa ketergantungan `libgomp.so.1` eksternal.
* **5 Faktor Global SHAP Teratas:** `promised_days` (`0,6587`), `approved_month` (`0,4110`), `route_hist_late_rate` (`0,3882`), `seller_hist_late_rate` (`0,2090`), dan `haversine_distance_km` (`0,1917`).
* **Analisis Pergeseran Waktu (*Temporal Drift*):** Evaluasi bulanan di Test Set menunjukkan daya pisah kuat pada `2018-06` (`ROC-AUC 0,7302`, `PR-AUC 0,0882`) dan `2018-07` (`ROC-AUC 0,6778`, `PR-AUC 0,1498`), lalu menurun pada `2018-08` (`ROC-AUC 0,5287`) ketika tingkat keterlambatan melonjak ke `10,58%`. Temuan ini menegaskan pentingnya pemantauan drift dan pelatihan ulang berkala di sistem logistik nyata.

## Panduan Menjalankan, Menggunakan & Menguji Secara Lokal

### Prasyarat

* Python 3.11 atau lebih baru
* Node.js 20 atau lebih baru beserta npm (untuk membangun tampilan `frontend/`)

### 1. Menjalankan Aplikasi Web di Laptop (1 Server)

Jalankan dari folder utama repositori (`deliveriq-risk-engine/`):

```powershell
# 1. Buat virtual environment dan pasang dependensi Python (termasuk dev & testing)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

# 2. Bangun frontend React ke folder frontend/dist
cd frontend
npm install
npm run build
cd ..

# 3. Jalankan server FastAPI (menyajikan REST API dan aplikasi web sekaligus)
.\.venv\Scripts\uvicorn.exe api.index:app --port 8000
```

Buka browser ke:

* **Aplikasi Web DeliverIQ:** `http://127.0.0.1:8000`
* **Dokumentasi Interaktif API (Swagger UI):** `http://127.0.0.1:8000/docs`

Untuk mode pengembangan frontend dengan *hot reload*, jalankan `.\.venv\Scripts\uvicorn.exe api.index:app --reload --port 8000` di terminal pertama, lalu jalankan `cd frontend; npm run dev` di terminal kedua (`http://localhost:5173`).

### 2. Cara Menggunakan 3 Halaman Utama di Web

1. **Tab `Prediksi & Alasan` (`Cek 1 Order`):** Pilih salah satu dari tiga skenario contoh atau ubah asal/tujuan provinsi, janji SLA, harga, ongkir, berat, kategori, dan bulan persetujuan, lalu klik **Hitung Risiko Keterlambatan**. Panel kanan menampilkan persentase peluang telat, tingkat risiko, saran tindakan operasional, dan grafik 5 pendorong SHAP lokal.
2. **Tab `Prediksi & Alasan` (`Cek Banyak Order (CSV)`):** Klik **Coba 200 Data Contoh** untuk langsung menilai `data/processed/sample_test_orders.csv`, atau unggah file CSV sendiri yang minimal memuat lima kolom wajib (`promised_days`, `total_price`, `total_freight_value`, `seller_state`, `customer_state`). Gunakan filter kategori lalu klik **Unduh Hasil CSV**.
3. **Tab `Simulator Batas Risiko`:** Geser pengatur **Batas Kewaspadaan** (`5%` hingga `60%`) untuk melihat perubahan jumlah paket telat tertangkap, telat lolos, alarm palsu, beban pengecekan manual tim, dan matriks keputusan pada seluruh `14.469` pesanan uji secara langsung.
4. **Tab `Evaluasi & Audit Data`:** Tinjau tabel perbandingan 4 model, kurva kalibrasi probabilitas, grafik pergeseran bulanan, 12 faktor SHAP global, dan daftar hitam kolom pasca T0.

### 3. Cara Menguji Sistem

1. **Jalankan seluruh `13` pengujian otomatis (`pytest`):**
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```
2. **Uji penolakan CSV tidak valid:** Unggah file CSV tanpa kolom wajib di tab `Cek Banyak Order (CSV)` dan pastikan sistem menampilkan pesan validasi rapi tanpa error aplikasi (`HTTP 422`).
3. **Uji ulang seluruh pipeline data dan pelatihan dari CSV mentah** *(membutuhkan file CSV Olist di `data/raw/`)*:
   ```powershell
   .\.venv\Scripts\python.exe src\audit_data.py
   .\.venv\Scripts\python.exe src\features.py
   .\.venv\Scripts\python.exe src\train.py
   ```

## Panduan Deploy ke Vercel (Gratis Tanpa Kartu Kredit)

Proyek ini sudah dilengkapi `vercel.json` dan `api/index.py` sehingga frontend React (`frontend/dist`) dan backend Python FastAPI berjalan bersama di satu domain `.vercel.app` pada paket gratis (Hobby Plan).

1. Pastikan seluruh perubahan terbaru sudah di-push ke repositori GitHub `main`.
2. Buka `https://vercel.com` lalu login menggunakan akun GitHub (tidak memerlukan kartu kredit).
3. Klik **Add New** lalu pilih **Project**, kemudian impor repositori `deliveriq-risk-engine`.
4. Biarkan pengaturan **Framework Preset** pada deteksi otomatis dan **Root Directory** tetap di folder akar (`./`), karena `vercel.json` sudah mengatur perintah build frontend dan routing `/api/*`.
5. Buka bagian **Environment Variables** sebelum deploy, lalu tambahkan variabel berikut agar paket ML Python (`scikit-learn`, `shap`, `pandas`, `scipy`) tidak terhambat batas ukuran standar fungsi serverless:
   * **Key:** `VERCEL_SUPPORT_LARGE_FUNCTIONS`
   * **Value:** `1`
6. Klik **Deploy** dan tunggu proses build frontend serta instalasi Python selesai.
7. Setelah muncul URL publik (misal `https://deliveriq-risk-engine.vercel.app`), salin URL tersebut ke bagian **Tautan Demo & Repositori** di atas lalu uji langsung ketiga tab web beserta tombol **Coba 200 Data Contoh**.

## Keterbatasan & Relevansi ke Logistik B2B Maritim

* **Cakupan Dataset:** Data Olist merekam pengiriman paket e-commerce ritel Brazil (`2016` s.d. `2018`), bukan pengapalan kontainer maritim, sehingga variabel seperti jadwal kapal, kepadatan pelabuhan, bea cukai, dan cuaca laut belum tersedia.
* **Metodologi yang Dapat Diterapkan:** Pola rekayasa sistemnya langsung relevan untuk operasional logistik B2B dan pelayaran kontainer: penentuan titik potong prediksi ketat (misalnya saat konfirmasi booking atau keberangkatan kapal), pencegahan kebocoran data masa depan, evaluasi kronologis terhadap perubahan kondisi operasional, kalibrasi probabilitas, dan penyesuaian batas risiko sesuai kapasitas tim inspeksi.
