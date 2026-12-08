# EduSecurify

Game edukasi deteksi phishing untuk siswa (PkM), dengan model machine learning yang menilai pesan secara langsung dan menjelaskan alasannya. Proyek UAS Keamanan Data (DSF01).

## Fitur
- Game di browser HP (tanpa instal): misi, skor, koin, toko item, dan misi **"Lebih Jeli dari AI"** (menebak lebih dulu, lalu dibandingkan dengan model).
- Model **hibrida**: TF-IDF + Logistic Regression (teks) digabung 26 fitur struktural, lalu HistGradientBoosting.
- Penjelasan sinyal bahaya dan penjaga pesan pendek (mis. "halo" tidak dianggap phishing).
- Hasil tiap pemain disimpan sebagai JSON dan dapat diekspor.

## Jenis machine learning
Supervised learning, klasifikasi biner (normal vs phishing), dengan stacking:
probabilitas out-of-fold dari TF-IDF+LR menjadi fitur tambahan bagi HistGradientBoosting.

## Struktur folder
```
public/            frontend: index.html, style.css, data.js, game.js, shop.js, fx.js, ml-hook.js, img/
server.py          server Flask (/predict, /log, /export, /export.json, /health, /model-info)
ambil_data.py      menggabungkan dataset -> data/publik/gabungan.csv
eda_data.py        EDA 5 tahap + grafik -> laporan/
latih_hibrida.py   latih & evaluasi (train/val/test, confusion matrix, CV) -> model_medsos.joblib
hibrida.py         definisi model hibrida
fitur.py           fitur teks (TF-IDF)
fitur_struktur.py  26 fitur struktural
penjelas.py        penjelasan sinyal + penjaga pesan pendek
uji_pesan.py       uji satu pesan dari terminal
model_medsos.joblib / model_meta.json   model hasil latih + metadatanya
data/              publik/ (dataset), game_items.csv (36 item uji domain), pemain/ (JSON pemain), records.jsonl
laporan/           hasil EDA dan evaluasi (grafik PNG, JSON, TXT)
requirements.txt   dependensi
PANDUAN.md         langkah lengkap latih, uji, deploy
```

## Mulai cepat
```
pip install -r requirements.txt
python ambil_data.py
python eda_data.py
python latih_hibrida.py
python server.py          # buka http://127.0.0.1:5000
```
Langkah lengkap, opsi, deploy ke PythonAnywhere, dan pemecahan masalah ada di [PANDUAN.md](PANDUAN.md).

## Data
- Data phishing hanya dari dataset Kaggle (Nazario, Nigerian_Fraud, Phishing_Email); file spam biasa hanya diambil pesan normalnya.
- SMS berbahasa Indonesia: `dataset_sms_spam_v1.csv`.
- `game_items.csv` dibuat sendiri, hanya untuk uji domain, tidak dipakai melatih.

## Evaluasi (ringkas)
Split SMS Indonesia 60/20/20 (train/validasi/uji, stratified). Validasi memilih konfigurasi data, uji dibuka sekali. Metrik: akurasi, presisi, recall, spesifisitas, F1, AUC, confusion matrix, 5-fold CV. Angka akhir ada di `laporan/evaluasi_hasil.json` setelah kamu menjalankan pelatihan sendiri.

## Keterbatasan
- Dataset bias: tautan sangat berkorelasi dengan label phishing, sehingga model bisa belajar "ada tautan = phishing".
- Sumber data timpang (sebagian hanya phishing, sebagian hanya normal), jadi model bisa meniru gaya sumber.
- Model dilatih pada SMS/email, bukan pesan media sosial; recall pada item game masih terbatas.

## Catatan server gratis
PythonAnywhere gratis: 100 detik CPU/hari, 1 web app, perlu perpanjang tiap bulan. Pakai `scikit-learn` dengan versi yang sama seperti saat melatih.

---
## Authors
- | Felycia Edelyne Irwan | [@felyciaedelyne](https://github.com/felyciaedelyne) |
- Jovan William | [@creatojoe-art](https://github.com/creatojoe-art) |
- Felicia Gracia Aliwinoto | [@felicia1507](https://github.com/felicia1507) |
- Rosselle Amelia Christy | [@rossellechristy](https://github.com/rossellechristy) |
- | Valesca Syakilla | [@ValescaSyakilla](https://github.com/ValescaSyakilla) |
