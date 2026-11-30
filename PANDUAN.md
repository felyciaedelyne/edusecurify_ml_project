# EduSecurify — Panduan Menjalankan

Urutan kerja: **siapkan data → EDA → latih model → uji → jalankan server → deploy**.

## 0. Prasyarat
- Python 3.10+ (disarankan 3.12, sama seperti di PythonAnywhere).
- Terminal di dalam folder proyek (yang berisi `server.py`).

## 1. Latih model (di laptop, SEKALI)
```
pip install -r requirements.txt
python ambil_data.py        # gabungkan CSV di data/publik/ (+ unduh Kaggle bila kagglehub terpasang) -> data/publik/gabungan.csv
python eda_data.py          # EDA 5 tahap + 5 grafik penting -> laporan/ (tanpa model)
python latih_hibrida.py     # latih & evaluasi 3 model, simpan model_medsos.joblib (sekitar 5-15 menit)
```

### Data
- Taruh CSV hasil unduhan Kaggle di `data/publik/` (CEAS_08, Enron, Ling, Nazario, Nigerian_Fraud, Phishing_Email, SpamAssasin, dataset_sms_spam_v1, dst).
- `ambil_data.py` hanya memakai label PHISHING dari Nazario, Nigerian_Fraud, Phishing_Email. File spam biasa (CEAS, Enron, Ling, SpamAssassin, SMS Spam Collection) hanya diambil pesan normalnya.
- Teks dipotong 1500 karakter dan tiap kelas dibatasi 3000 baris per sumber.
- `data/game_items.csv` (36 pesan buatan sendiri) hanya untuk uji domain, TIDAK dipakai melatih.
- Sumber `dataset_sms_spam_v1.csv` belum terverifikasi; cantumkan sumber aslinya di laporan setelah ketemu.

### Opsi `eda_data.py`
| Opsi | Fungsi |
|---|---|
| (tanpa opsi) | 5 grafik terpenting, ditampilkan di layar dan disimpan ke `laporan/` |
| `--semua` | semua 17 grafik |
| `--tanpa-tampil` | hanya simpan PNG, tidak membuka jendela |

Keluaran: `laporan/eda_laporan.txt`, `eda_hasil.json`, `eda_statistik.csv`, dan PNG.

### Opsi `latih_hibrida.py`
| Opsi | Fungsi |
|---|---|
| (tanpa opsi) | alur lengkap: pilih konfigurasi lewat validasi, buka test sekali, latih ulang di semua data |
| `--tanpa-tampil` | tidak membuka jendela grafik (cocok di server/CI) |
| `--tanpa-grafik` | lewati pembuatan grafik |
| `--lintas` | uji lintas sumber |
| `--indonesia-saja` | latih hanya dengan SMS Indonesia |

### Pembagian data (train / validation / test)
- SMS Indonesia: 60% latih / 20% validasi / 20% uji (stratified, `random_state=42`).
- Sumber lain (email, dll): 80% latih / 20% uji.
- **Validasi** memilih konfigurasi data (`semua_data`, `semua_data_bobot_id`, `campuran_bobot_id`, `indonesia_saja`) berdasarkan F1 pada validasi Indonesia.
- **Uji** dibuka sekali untuk laporan akhir. Model akhir dilatih ulang di seluruh data.

### Keluaran pelatihan (`laporan/` dan model)
- `model_medsos.joblib`: model untuk server. `model_meta.json`: konfigurasi, metrik, versi scikit-learn.
- `evaluasi_hasil.json`: akurasi, presisi, recall, spesifisitas, F1, AUC, TN/FP/FN/TP untuk train, validasi, uji; plus CV 5-fold dan daftar pesan yang salah ditebak.
- Grafik: `split.png`, `cm_train.png`, `cm_val.png`, `cm_test.png`, `cm_ringkasan.png`, `roc_test.png`, `metrik_test.png`, `metrik_train_val_test.png`, `kemiripan.png`.
- Terminal juga mencetak "ringkasan TRAIN vs VAL vs TEST" (untuk melihat overfitting) dan "pesan yang salah ditebak" dengan tanda `[A]`/`[B]`/`[C]` = model yang salah. Jika matriks A/B/C sama persis, lihat daftar ini: sering kali pesan yang salah memang sama (sulit/ambigu atau label dataset meragukan).

### Membaca hasil dengan benar
- Angka train yang sempurna (100%) bukan bukti bagus; lihat selisih train vs uji.
- Akurasi tinggi pada SMS tidak otomatis berlaku untuk pesan media sosial. Cek recall pada `game_items.csv`.
- Dataset punya bias: pesan phishing lebih sering memuat tautan. Model bisa belajar "ada tautan = phishing".

## 2. Uji cepat di laptop
```
python uji_pesan.py                         # 4 contoh bawaan
python uji_pesan.py "teks pesan kamu"       # pesan sendiri
python server.py                            # server lokal, buka http://127.0.0.1:5000
```
Cek `http://127.0.0.1:5000/health`: harus ada `guard_pendek` dan `file_penjelas`. Jika "halo" masih tinggi, server belum direstart atau `penjelas.py` lama masih terpakai (harus satu folder dengan `server.py`).

## 3. Deploy PythonAnywhere (gratis: 100 detik CPU/hari, 512 MB, 1 web app, 1 worker, kedaluwarsa 1 bulan)
1. Upload folder ini ke `/home/USERNAME/edusecurify/` (tab Files, atau `git clone`). Pastikan `model_medsos.joblib` ikut terunggah.
2. Consoles → Bash: `mkvirtualenv ed --python=python3.12 && pip install flask joblib numpy scipy scikit-learn==<versi di model_meta.json>`
   (di server cukup paket inti; `pandas`, `matplotlib`, `kagglehub` hanya untuk latih di laptop).
3. Web → Add new web app → Manual configuration → pilih versi Python; isi Virtualenv `/home/USERNAME/.virtualenvs/ed`.
4. File WSGI:
```
import sys, os
sys.path.insert(0, '/home/USERNAME/edusecurify')
os.environ['ADMIN_TOKEN'] = 'GANTI-RAHASIA'
from server import app as application
```
5. Biarkan Flask melayani `public/` (tidak perlu static mapping). Klik Reload.
6. Klik "Run until 1 month from today" agar tidak kedaluwarsa.
7. Anak-anak buka `https://USERNAME.pythonanywhere.com`.
Setelah deploy, cek `/health` dan `/model-info`.

## 4. Hasil tersimpan sebagai JSON
- Tiap pemain: `data/pemain/<playerId>.json` (catatan + ringkasan akurasi, koin), ditulis atomik.
- Cadangan: `data/records.jsonl`.
- Unduh semua: `https://USERNAME.pythonanywhere.com/export.json?token=GANTI-RAHASIA` (tambah `&ringkas=1` untuk ringkasan). `/export` untuk versi tabel.