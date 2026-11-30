"""Menyiapkan data latih dari dataset PUBLIK (tanpa data buatan sendiri) -> data/publik/gabungan.csv

Cara pakai (di laptop):
    pip install kagglehub        # opsional; bisa juga unduh manual dan taruh CSV di data/publik/
    python ambil_data.py

Kebijakan data (sesuai tujuan: deteksi PHISHING, bukan spam biasa):
  * Dataset "phishing-email-dataset" (naserabdullahalam) sebenarnya GABUNGAN 7 file. Hanya 3 yang berisi phishing/penipuan
    (Nazario, Nigerian_Fraud, Phishing_Email). File lain (CEAS_08, Enron, Ling, SpamAssassin) berisi SPAM biasa:
    dari file itu hanya email NORMAL (label 0) yang diambil, label spam-nya dibuang.
  * SMS Spam Collection (sms_spam_collection.tsv): hanya pesan normal (ham); "spam"-nya dibuang.
  * dataset_sms_spam_v1.csv (Yudiwbs, Indonesia): 0 = normal, 1 = penipuan, 2 = promo operator (dibuang).
  * Teks dipotong 1500 karakter pertama, dan tiap (sumber, label) dibatasi MAKS_PER_KELAS baris supaya
    file tidak raksasa dan pelatihan tidak macet.

Hasil: data/publik/gabungan.csv dengan kolom  teks,label,sumber   (1 = phishing/penipuan, 0 = normal)
"""
import csv
import glob
import os

import pandas as pd

# csv di Python punya batas ukuran 1 sel; email panjang bisa melebihinya
_m = 2**31 - 1
while True:
    try:
        csv.field_size_limit(_m)
        break
    except OverflowError:
        _m //= 10

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data", "publik")
os.makedirs(OUT, exist_ok=True)

MAKS_CHAR = int(os.environ.get("EDU_MAKS_CHAR", 1500))
MAKS_PER_KELAS = int(os.environ.get("EDU_MAKS_PER_KELAS", 3000))
# jumlah pesan normal maksimal = RASIO_NORMAL x jumlah pesan phishing (1.0 = seimbang). Sumber kecil (mis. SMS Indonesia) tidak dikurangi.
RASIO_NORMAL = float(os.environ.get("EDU_RASIO_NORMAL", 1.0))

# (slug Kaggle, kolom teks, kolom label, nilai label positif) ; None = cari otomatis
DAFTAR = [
    ("naserabdullahalam/phishing-email-dataset", None, None, None),
    ("subhajournal/phishingemails", "Email Text", "Email Type", "Phishing Email"),
]
# nama file (huruf kecil, tanpa ekstensi) yang isinya SPAM biasa -> hanya label 0 yang dipakai
SPAM_SAJA = ("ceas", "enron", "ling", "spamassas", "sms_spam_collection")

TEKS = ("teks", "text_combined", "text", "message", "email text", "body", "isi", "content", "v2", "sms", "pesan")
LABEL = ("label", "category", "type", "email type", "class", "v1", "spam", "kelas")
POSITIF_STR = {"spam", "phishing", "phishing email", "1", "true", "fraud", "penipuan"}


def _cari(cols, kandidat):
    low = {c.lower().strip(): c for c in cols}
    for k in kandidat:
        if k in low:
            return low[k]
    return None


def _baca_mentah(path, usecols=None, tsv=False):
    """Baca CSV/TSV: coba UTF-8 dulu (benar untuk teks Indonesia), baru latin-1."""
    for enc in ("utf-8", "latin-1"):
        try:
            if tsv:
                return pd.read_csv(path, sep="\t", header=None, names=["label", "teks"], encoding=enc,
                                   quoting=csv.QUOTE_NONE, on_bad_lines="skip", engine="python")
            return pd.read_csv(path, encoding=enc, usecols=usecols, on_bad_lines="skip", low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError("encoding tidak dikenali")


def baca(path, kt=None, kl=None, pos=None):
    """Kembalikan DataFrame(teks, label) berlabel 0/1 dari satu file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".tsv":
        df = _baca_mentah(path, tsv=True)
        kt, kl = "teks", "label"
    elif ext == ".csv":
        cols = list(_baca_mentah(path).head(0).columns)          # baca header saja dulu
        kl = kl or _cari(cols, LABEL)
        low = {c.lower().strip(): c for c in cols}
        if "text_combined" in low:      # phishing_email.csv (huruf kecil) = gabungan SEMUA file lain, termasuk spam berlabel 1
            raise ValueError("file gabungan semua dataset (isinya duplikat file lain + spam) -> dilewati")
        if kt is None and "subject" in low and "body" in low:    # email: gabungkan subjek + isi
            pakai = [low["subject"], low["body"]]
        else:
            kt = kt or _cari(cols, TEKS)
            pakai = [kt] if kt else []
        if not pakai or kl is None:
            raise ValueError(f"kolom teks/label tidak ketemu {cols}")
        df = _baca_mentah(path, usecols=pakai + [kl])
        if len(pakai) == 2:
            df["teks"] = df[pakai[0]].fillna("").astype(str) + " " + df[pakai[1]].fillna("").astype(str)
        else:
            df["teks"] = df[pakai[0]].astype(str)
        df["label"] = df[kl]
    else:
        raise ValueError(f"format tidak didukung: {ext}")

    df = df.dropna(subset=["teks", "label"])
    y = df["label"]
    if pos is not None:
        lab = (y.astype(str).str.strip().str.lower() == pos.lower()).astype(int)
        keep = pd.Series(True, index=df.index)
    elif pd.api.types.is_numeric_dtype(y):
        yi = pd.to_numeric(y, errors="coerce")
        keep = yi.notna() & (yi <= 1)          # skema 0/1/2: nilai >1 (promo) dibuang
        lab = (yi == 1).astype(int)
    else:
        s = y.astype(str).str.strip().str.lower()
        lab = s.isin(POSITIF_STR).astype(int)
        keep = pd.Series(True, index=df.index)
    out = pd.DataFrame({"teks": df.loc[keep, "teks"], "label": lab[keep]})
    return out


def rapikan(df, nama):
    """Potong teks, buang spam-biasa dari file campuran, batasi jumlah per kelas."""
    df = df.copy()
    df["teks"] = df["teks"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str[:MAKS_CHAR]
    df = df[df["teks"].str.len() >= 3]
    n0 = len(df)
    if any(k in nama.lower() for k in SPAM_SAJA):
        df = df[df["label"] == 0]
        print(f"      (file spam-biasa: hanya email normal dipakai, {n0 - len(df)} baris spam dibuang)")
    parts = []
    for lab, g in df.groupby("label"):
        if len(g) > MAKS_PER_KELAS:
            g = g.sample(MAKS_PER_KELAS, random_state=0)
        parts.append(g)
    df = pd.concat(parts) if parts else df
    df["sumber"] = nama
    return df


def main():
    hasil = []
    sudah = set()
    try:
        import kagglehub
    except ImportError:
        kagglehub = None
        print("kagglehub belum terpasang -> hanya file manual di data/publik/ yang dipakai.\n")

    for slug, kt, kl, pos in (DAFTAR if kagglehub else []):
        print(f"[DOWNLOAD] {slug}")
        try:
            folder = kagglehub.dataset_download(slug)
        except Exception as e:  # noqa: BLE001
            print(f"  [GAGAL] {e}")
            continue
        for root, _, files in os.walk(folder):
            for f in files:
                if f.lower().endswith((".csv", ".tsv")):
                    p = os.path.join(root, f)
                    nama = os.path.splitext(f)[0]
                    try:
                        d = rapikan(baca(p, kt, kl, pos), nama)
                        if len(d):
                            hasil.append(d); sudah.add(nama.lower())
                            print(f"  [OK] {f}: {len(d)} baris dipakai")
                    except Exception as e:  # noqa: BLE001
                        print(f"  [LEWATI] {f}: {e}")

    print("\n[MANUAL] data/publik/")
    for f in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, f)
        nama, ext = os.path.splitext(f)
        if not os.path.isfile(p) or ext.lower() not in (".csv", ".tsv") or nama.lower() == "gabungan":
            continue
        if nama.lower() in sudah:
            print(f"  [LEWATI] {f}: sudah diambil dari Kaggle")
            continue
        try:
            d = rapikan(baca(p), nama)
            if len(d):
                hasil.append(d)
                print(f"  [OK] {f}: {len(d)} baris dipakai")
        except Exception as e:  # noqa: BLE001
            print(f"  [LEWATI] {f}: {e}")

    if not hasil:
        print("\n[ERROR] Tidak ada dataset yang berhasil dibaca.")
        return
    g = pd.concat(hasil, ignore_index=True)
    g["label"] = g["label"].astype(int)
    g = g.drop_duplicates(subset=["teks"])
    # teks sama persis dengan label bertentangan -> ambigu, buang semuanya
    kontra = g.groupby("teks")["label"].nunique()
    g = g[~g["teks"].isin(kontra[kontra > 1].index)]
    # seimbangkan: kurangi pesan normal dari sumber besar secara acak (merata antar sumber)
    n_ph = int((g["label"] == 1).sum())
    maks_norm = int(n_ph * RASIO_NORMAL)
    norm = g[g["label"] == 0]
    if n_ph and len(norm) > maks_norm:
        kecil = g.groupby("sumber")["teks"].transform("count") < 1500
        tetap = norm[kecil.loc[norm.index]]
        besar = norm[~kecil.loc[norm.index]]
        n_ambil = max(maks_norm - len(tetap), 0)
        if len(besar) > n_ambil:
            besar = besar.sample(n_ambil, random_state=0)
        print(f"\n[SEIMBANG] pesan normal dikurangi {len(norm)} -> {len(tetap) + len(besar)} (rasio normal:phishing = {RASIO_NORMAL})")
        g = pd.concat([g[g["label"] == 1], tetap, besar]).sample(frac=1, random_state=0).reset_index(drop=True)
    g.to_csv(os.path.join(OUT, "gabungan.csv"), index=False, encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"[SELESAI] data/publik/gabungan.csv  ({os.path.getsize(os.path.join(OUT, 'gabungan.csv')) / 1e6:.1f} MB)")
    print(f"Total {len(g)} | phishing {(g.label == 1).sum()} | normal {(g.label == 0).sum()}")
    print(g.pivot_table(index="sumber", columns="label", values="teks", aggfunc="count", fill_value=0)
          .rename(columns={0: "normal", 1: "phishing"}))


if __name__ == "__main__":
    main()