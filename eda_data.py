"""EDA (Exploratory Data Analysis) - jalankan SETELAH ambil_data.py dan SEBELUM latih_hibrida.py. Tidak memakai model.

Lima tahap (hasil di folder laporan/; 5 grafik terpenting, atau 17 grafik dengan --semua):
  1. Pengumpulan & pemahaman struktur data : baris, kolom, tipe data, nilai unik, missing value
  2. Pembersihan data                      : duplikat, kosong, inkonsistensi format, outlier
  3. Statistik deskriptif                  : mean, median, modus, std, min, max, kuartil, skewness; frekuensi kategori
  4. Hubungan antarvariabel                : univariat (histogram, boxplot), bivariat/multivariat (korelasi, heatmap, pair plot)
  5. Interpretasi & langkah berikutnya     : insight otomatis + rekomendasi

Keluaran: eda_laporan.txt (semua teks), eda_hasil.json, eda_statistik.csv, eda_*.png

Jalankan: python eda_data.py                  (grafik muncul di layar + disimpan ke laporan/)
          python eda_data.py --tanpa-tampil   (hanya simpan, tanpa jendela)
          python eda_data.py --semua          (semua 17 grafik, bukan hanya 5 terpenting)
"""
import json
import os
import re
import sys

import matplotlib
TAMPIL = "--tanpa-tampil" not in sys.argv      # default: grafik dimunculkan di layar (dan tetap disimpan)
if not TAMPIL:
    matplotlib.use("Agg")                     # tanpa jendela (mis. di server)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fitur import URL_RE, normalisasi
from fitur_struktur import NAMA, matriks

BASE = os.path.dirname(os.path.abspath(__file__))
PUB = os.path.join(BASE, "data", "publik")
OUT = os.path.join(BASE, "laporan"); os.makedirs(OUT, exist_ok=True)
NAVY, PINK = "#1f2a6b", "#e8326f"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
H, LAP = {}, []


def say(t=""):
    print(t); LAP.append(str(t))


def judul(t):
    say("\n" + "=" * 78); say(t); say("=" * 78)


# 5 grafik terpenting (mewakili tahap EDA); grafik lain hanya dibuat bila dijalankan dengan --semua
GRAFIK = {"eda_kelas.png",            # kategorikal : proporsi kelas dan sumber
           "eda_panjang.png",          # univariat   : sebaran panjang pesan per kelas
           "eda_ciri.png",             # bivariat    : tautan / angka / uang per kelas (temuan utama)
           "eda_korelasi_label.png",   # korelasi    : fitur paling berhubungan dengan label
           "eda_heatmap.png"}          # multivariat : korelasi antarfitur
SEMUA = "--semua" in sys.argv


def simpan(fig, nama):
    if nama not in GRAFIK and not SEMUA:
        plt.close(fig); return
    fig.tight_layout(); fig.savefig(os.path.join(OUT, nama), dpi=150)
    if not TAMPIL: plt.close(fig)


# =====================================================================================================
# 1. PENGUMPULAN & PEMAHAMAN STRUKTUR DATA
# =====================================================================================================
judul("1. PENGUMPULAN DAN PEMAHAMAN STRUKTUR DATA")
path = os.path.join(PUB, "gabungan.csv")
if not os.path.exists(path):
    sys.exit("data/publik/gabungan.csv belum ada. Jalankan dulu: python ambil_data.py")

say("1a. Berkas sumber mentah di data/publik/ (sebelum digabung)")
H["mentah"] = {}
for f in sorted(os.listdir(PUB)):
    if f.lower().endswith((".csv", ".tsv")) and f.lower() != "gabungan.csv":
        try:
            d = pd.read_csv(os.path.join(PUB, f), sep="\t" if f.lower().endswith(".tsv") else ",", header=None if f.lower().endswith(".tsv") else "infer",
                            on_bad_lines="skip", low_memory=False, engine="python" if f.lower().endswith(".tsv") else None,
                            quoting=3 if f.lower().endswith(".tsv") else 0)
            H["mentah"][f] = dict(baris=int(len(d)), kolom=[str(c) for c in d.columns], tipe={str(c): str(t) for c, t in d.dtypes.items()},
                                  missing={str(c): int(v) for c, v in d.isna().sum().items()},
                                  unik={str(c): int(d[c].nunique()) for c in d.columns})
            say(f"  - {f}: {len(d)} baris x {d.shape[1]} kolom | kolom: {list(d.columns)} | missing: {int(d.isna().sum().sum())}")
        except Exception as e:      # noqa: BLE001
            say(f"  - {f}: gagal dibaca ({e})")

raw = pd.read_csv(path, low_memory=False)
say("\n1b. Dataset gabungan (gabungan.csv) = masukan resmi pelatihan")
say(f"  Jumlah baris x kolom : {raw.shape[0]} x {raw.shape[1]}")
say("  Nama variabel dan tipe data:")
info = pd.DataFrame({"tipe": raw.dtypes.astype(str), "terisi": raw.notna().sum(), "kosong": raw.isna().sum(), "nilai_unik": raw.nunique()})
for k, r in info.iterrows():
    say(f"    {k:8s} tipe={r.tipe:8s} terisi={r.terisi:7d} kosong={r.kosong:5d} unik={r.nilai_unik:7d}")
say("  Nilai unik kolom label : " + str(sorted(raw["label"].dropna().unique().tolist())) + "  (1 = phishing/penipuan, 0 = normal)")
say("  Nilai unik kolom sumber: " + str(sorted(raw["sumber"].dropna().astype(str).unique().tolist())))
H["gabungan_struktur"] = dict(baris=int(raw.shape[0]), kolom=int(raw.shape[1]), tipe=info["tipe"].to_dict(),
                              kosong=info["kosong"].astype(int).to_dict(), unik=info["nilai_unik"].astype(int).to_dict())

# =====================================================================================================
# 2. PEMBERSIHAN DATA
# =====================================================================================================
judul("2. PEMBERSIHAN DATA (DATA CLEANING)")
n0 = len(raw)
n_kosong = int(raw[["teks", "label"]].isna().any(axis=1).sum())
df = raw.dropna(subset=["teks", "label"]).copy()
df["teks"] = df["teks"].astype(str)
n_dup = int(df.duplicated("teks").sum())
n_kontra = int((df.groupby("teks")["label"].nunique() > 1).sum())
say(f"2a. Nilai kosong (teks/label)           : {n_kosong} baris -> dihapus")
say(f"    Duplikat teks persis                : {n_dup} baris -> dihapus (disisakan satu)")
say(f"    Teks sama tetapi label bertentangan : {n_kontra} -> (sudah dibuang di ambil_data.py bila ada)")
df = df.drop_duplicates("teks").reset_index(drop=True)

say("\n2b. Inkonsistensi format penulisan")
sp_ujung = int((df.teks != df.teks.str.strip()).sum())
sp_ganda = int(df.teks.str.contains(r"\s{2,}").sum())
nonascii = int(df.teks.map(lambda t: any(ord(c) > 127 for c in t)).sum())
huruf_besar = int((df.teks == df.teks.str.upper()).sum())
terlalu_pendek = int((df.teks.str.len() < 3).sum())
say(f"    Spasi di awal/akhir              : {sp_ujung} pesan")
say(f"    Spasi ganda di tengah            : {sp_ganda} pesan")
say(f"    Mengandung karakter non-ASCII    : {nonascii} pesan (emoji/aksen; normalisasi membuang emoji)")
say(f"    Seluruhnya HURUF BESAR           : {huruf_besar} pesan (dinormalkan: huruf kecil)")
say(f"    Terlalu pendek (< 3 karakter)    : {terlalu_pendek} pesan")
say("    Penanganan: ambil_data.py sudah merapikan spasi, memotong 1500 karakter, membuang teks < 3 karakter;")
say("    fitur.py menormalkan huruf kecil, huruf berulang, URL, nomor, dan nominal. Tipe label = int (0/1). Tidak ada kolom tanggal.")
df["teks"] = df["teks"].str[:1500]
df["sumber"] = df["sumber"].astype(str).str.replace(r"\.(csv|tsv)$", "", regex=True)
df["label"] = df["label"].astype(int)
df["kelas"] = df["label"].map({0: "Normal", 1: "Phishing"})
H["cleaning"] = dict(baris_awal=n0, kosong=n_kosong, duplikat=n_dup, kontradiksi=n_kontra, spasi_ujung=sp_ujung, spasi_ganda=sp_ganda,
                     non_ascii=nonascii, huruf_besar_semua=huruf_besar, terlalu_pendek=terlalu_pendek, baris_akhir=int(len(df)))

fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
tahap = ["Baris awal", "- kosong", "- duplikat", "Baris bersih"]; nilai = [n0, n0 - n_kosong, n0 - n_kosong - n_dup, len(df)]
ax[0].bar(tahap, nilai, color=[NAVY, "#5a64a8", "#5a64a8", PINK]); ax[0].set_title("Jumlah baris tiap tahap pembersihan")
for i, v in enumerate(nilai): ax[0].text(i, v, str(v), ha="center", va="bottom", fontsize=8)
ax[0].set_ylim(0, max(nilai) * 1.12)
isu = {"Spasi di ujung": sp_ujung, "Spasi ganda": sp_ganda, "Non-ASCII/emoji": nonascii, "HURUF BESAR semua": huruf_besar, "Terlalu pendek": terlalu_pendek}
ax[1].barh(list(isu), list(isu.values()), color=NAVY); ax[1].invert_yaxis(); ax[1].set_title("Inkonsistensi format (jumlah pesan)")
for i, v in enumerate(isu.values()): ax[1].text(v, i, f" {v}", va="center", fontsize=8)
simpan(fig, "eda_cleaning.png")

# fitur numerik (dihitung sekali dan dipakai tahap 3-4)
M = matriks(df["teks"])
F = pd.DataFrame(M, columns=NAMA)
F.insert(0, "n_kata_teks", df.teks.str.split().str.len().values)
y = df["label"].values

say("\n2c. Deteksi outlier (aturan IQR: di luar Q1 - 1,5 x IQR atau Q3 + 1,5 x IQR), per kelas")
out_info = {}
for var in ("n_char", "n_kata_teks", "maks_panjang_angka"):
    for k in (0, 1):
        v = F.loc[y == k, var]; q1, q3 = v.quantile(.25), v.quantile(.75); iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr; n_out = int(((v < lo) | (v > hi)).sum())
        out_info[f"{var}|{'phishing' if k else 'normal'}"] = dict(batas_bawah=round(float(lo), 1), batas_atas=round(float(hi), 1), n_outlier=n_out,
                                                              persen=round(100 * n_out / max(len(v), 1), 1), maks=float(v.max()))
        say(f"    {var:20s} {'phishing' if k else 'normal  '} : batas [{lo:7.1f}, {hi:7.1f}]  outlier {n_out:4d} ({100 * n_out / max(len(v), 1):4.1f}%)  maks {v.max():.0f}")
H["outlier"] = out_info

fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
rng0 = np.random.default_rng(1)
for a_, var, jud in zip(ax, ("n_char", "n_kata_teks"), ("Panjang pesan (karakter)", "Jumlah kata")):
    for k, w, nm in ((0, NAVY, "Normal"), (1, PINK, "Phishing")):
        v = F.loc[y == k, var].values; q1, q3 = np.percentile(v, [25, 75]); hi = q3 + 1.5 * (q3 - q1); lo = q1 - 1.5 * (q3 - q1)
        xs = k + rng0.normal(0, .07, len(v)); dalam = (v >= lo) & (v <= hi)
        a_.scatter(xs[dalam], v[dalam], s=6, alpha=.35, color=w); a_.scatter(xs[~dalam], v[~dalam], s=14, color="#f59e0b", edgecolor="k", lw=.3, label="outlier" if k == 0 else None)
        a_.hlines(hi, k - .3, k + .3, colors="#f59e0b", linestyles="--", lw=1)
    a_.set_xticks([0, 1]); a_.set_xticklabels(["Normal", "Phishing"]); a_.set_title(jud + " (oranye = di luar batas IQR)", fontsize=8)
ax[0].legend(fontsize=7); simpan(fig, "eda_outlier.png")
say("    Keputusan: outlier TIDAK dihapus. Pesan panjang umumnya penipuan nyata (bukan kesalahan data); pengaruhnya sudah diredam oleh")
say("    pemotongan 1500 karakter, TF-IDF sublinear (1 + ln tf), normalisasi L2, dan model berbasis pohon yang tahan outlier.")

# =====================================================================================================
# 3. STATISTIK DESKRIPTIF
# =====================================================================================================
judul("3. ANALISIS STATISTIK DESKRIPTIF")
say("3a. Variabel numerik (26 fitur struktur + jumlah kata), seluruh data")
rows = []
for c in F.columns:
    v = F[c]; mo = v.mode()
    rows.append(dict(variabel=c, mean=v.mean(), median=v.median(), modus=float(mo.iloc[0]) if len(mo) else np.nan, std=v.std(), min=v.min(),
                     q1=v.quantile(.25), q3=v.quantile(.75), maks=v.max(), skewness=v.skew()))
ST = pd.DataFrame(rows).round(3); ST.to_csv(os.path.join(OUT, "eda_statistik.csv"), index=False)
tampil = ["n_char", "n_kata_teks", "n_digit", "maks_panjang_angka", "n_url", "n_seru"]
say("    " + "variabel".ljust(20) + "".join(h.rjust(9) for h in ("mean", "median", "modus", "std", "min", "Q1", "Q3", "maks", "skew")))
for r in ST[ST.variabel.isin(tampil)].itertuples():
    say("    " + r.variabel.ljust(20) + "".join(f"{x:9.2f}" for x in (r.mean, r.median, r.modus, r.std, r.min, r.q1, r.q3, r.maks, r.skewness)))
say("    (statistik 27 variabel lengkap: laporan/eda_statistik.csv)")
miring = ST[ST.skewness.abs() > 1].sort_values("skewness", key=abs, ascending=False)
say(f"    Variabel miring tajam (|skewness| > 1): {len(miring)} dari {len(ST)}; contoh: {', '.join(miring.variabel.head(5))}")
say("    Banyak fitur berupa hitungan dengan modus 0 (kebanyakan pesan tidak punya tautan/angka panjang) -> distribusi miring kanan.")
H["statistik_miring"] = miring.variabel.tolist()

sk = ST.dropna(subset=["skewness"]).sort_values("skewness")
fig, ax = plt.subplots(figsize=(6.4, 5.2)); ax.barh(sk.variabel, sk.skewness, color=[PINK if abs(v) > 1 else NAVY for v in sk.skewness])
ax.axvline(1, color="#888", ls="--", lw=.8); ax.axvline(-1, color="#888", ls="--", lw=.8); ax.tick_params(axis="y", labelsize=7)
ax.set_title("Skewness tiap variabel (merah = |skewness| > 1, miring tajam)", fontsize=9); simpan(fig, "eda_skewness.png")

say("\n3b. Statistik per kelas (rata-rata dan median)")
pk = F.groupby(y)[["n_char", "n_kata_teks", "n_digit", "maks_panjang_angka", "n_url"]].agg(["mean", "median"]).round(2)
H["statistik_per_kelas"] = {str(k): {f"{a}_{b}": float(v) for (a, b), v in r.items()} for k, r in pk.iterrows()}
for k, nama in ((0, "Normal"), (1, "Phishing")):
    r = pk.loc[k]; say(f"    {nama:9s} char {r[('n_char','mean')]:.1f}/{r[('n_char','median')]:.0f} | kata {r[('n_kata_teks','mean')]:.1f}/{r[('n_kata_teks','median')]:.0f} | "
                       f"digit {r[('n_digit','mean')]:.1f} | angka terpanjang {r[('maks_panjang_angka','mean')]:.1f} | tautan {r[('n_url','mean')]:.2f}   (rata-rata/median)")

say("\n3c. Variabel kategorikal: frekuensi dan proporsi")
fk = df.kelas.value_counts().reindex(["Normal", "Phishing"]).fillna(0).astype(int)
for k, v in fk.items(): say(f"    kelas {k:9s}: {v:7d}  ({100 * v / len(df):.1f}%)")
say(f"    Rasio normal : phishing = {fk['Normal'] / max(fk['Phishing'], 1):.2f} : 1")
ts = df.pivot_table(index="sumber", columns="kelas", values="teks", aggfunc="count", fill_value=0).reindex(columns=["Normal", "Phishing"], fill_value=0)
ts["total"] = ts.sum(axis=1); ts["% phishing"] = (100 * ts["Phishing"] / ts["total"]).round(1)
for s_, r in ts.iterrows(): say(f"    sumber {s_:28s} normal {int(r.Normal):6d} | phishing {int(r.Phishing):6d} | % phishing {r['% phishing']}")
H["kelas"] = {k: int(v) for k, v in fk.items()}; H["tabel_sumber"] = {s_: {"normal": int(r.Normal), "phishing": int(r.Phishing)} for s_, r in ts.iterrows()}
H["n_total"] = int(len(df)); H["n_phishing"] = int(fk["Phishing"]); H["n_normal"] = int(fk["Normal"])

fig, ax = plt.subplots(figsize=(3.6, 3.4)); ax.pie(fk.values, labels=fk.index, colors=[NAVY, PINK], autopct="%1.1f%%", startangle=90, pctdistance=.79, wedgeprops=dict(width=.42, edgecolor="white"),
                                                   textprops=dict(fontsize=8))
for t_ in ax.texts[2:]: t_.set_color("white"); t_.set_fontweight("bold"); ax.set_title(f"Proporsi kelas (n = {len(df)})", fontsize=9); simpan(fig, "eda_donut.png")

fig, ax = plt.subplots(1, 2, figsize=(8, 3))
ax[0].bar(fk.index, fk.values, color=[NAVY, PINK]); ax[0].set_title("Frekuensi kelas", pad=18); ax[0].set_ylim(0, fk.max() * 1.18)
for i, v in enumerate(fk.values): ax[0].text(i, v, f"{v}\n({100 * v / len(df):.0f}%)", ha="center", va="bottom", fontsize=8)
ts[["Normal", "Phishing"]].plot.barh(ax=ax[1], color=[NAVY, PINK]); ax[1].set_title("Per sumber"); ax[1].set_ylabel("")
simpan(fig, "eda_kelas.png")

# =====================================================================================================
# 4. HUBUNGAN ANTARVARIABEL
# =====================================================================================================
judul("4. ANALISIS HUBUNGAN ANTARVARIABEL")
say("4a. Univariat: histogram dan boxplot (eda_panjang.png, eda_boxplot.png)")
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
batas_char = int(df.teks.str.len().max()); batas_kata = int(np.percentile(F["n_kata_teks"], 99))
for k, w in (("Normal", NAVY), ("Phishing", PINK)):
    ax[0].hist(df.loc[df.kelas == k, "teks"].str.len(), bins=40, range=(0, batas_char), alpha=.6, color=w, label=k, density=True)
    ax[1].hist(F.loc[(df.kelas == k).values, "n_kata_teks"].clip(upper=batas_kata), bins=40, range=(0, batas_kata), alpha=.6, color=w, label=k, density=True)
ax[0].set_title(f"Panjang pesan (karakter, 0-{batas_char})", fontsize=9); ax[1].set_title(f"Jumlah kata (dipotong di {batas_kata}, persentil 99)", fontsize=9)
ax[0].set_ylabel("kerapatan"); ax[0].legend()
simpan(fig, "eda_panjang.png")
bx = ["n_char", "n_kata_teks", "n_digit", "maks_panjang_angka"]
fig, ax = plt.subplots(1, 4, figsize=(9, 3))
for a_, v in zip(ax, bx):
    a_.boxplot([F.loc[y == 0, v].clip(upper=F[v].quantile(.99)), F.loc[y == 1, v].clip(upper=F[v].quantile(.99))], tick_labels=["Normal", "Phishing"],
               patch_artist=True, boxprops=dict(facecolor="#dfe3f7"), medianprops=dict(color=PINK, lw=2))
    a_.set_title(v, fontsize=9)
simpan(fig, "eda_boxplot.png")

fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
for a_, v, jud in zip(ax, ("n_char", "n_digit", "n_kata_teks"), ("Panjang (karakter)", "Jumlah digit", "Jumlah kata")):
    dat = [F.loc[y == 0, v].clip(upper=F[v].quantile(.99)).values, F.loc[y == 1, v].clip(upper=F[v].quantile(.99)).values]
    vp = a_.violinplot(dat, showmedians=True, showextrema=False)
    for body, w in zip(vp["bodies"], (NAVY, PINK)): body.set_facecolor(w); body.set_alpha(.6)
    vp["cmedians"].set_color("#222"); a_.set_xticks([1, 2]); a_.set_xticklabels(["Normal", "Phishing"]); a_.set_title(jud, fontsize=9)
simpan(fig, "eda_violin.png")

say("\n4b. Bivariat: ciri tautan/angka terhadap kelas (eda_ciri.png)")
ciri = {"Ada tautan": df.teks.str.contains(URL_RE).values, "Ada deret angka >= 6 digit": F["maks_panjang_angka"].values >= 6,
        "Ada nominal uang (Rp)": F["ada_rupiah_uang"].values > 0, "Ada kata mendesak": F["kata_urgen"].values > 0, "Ada tanda seru": F["n_seru"].values > 0}
pc = {k: [round(float(v[y == c].mean()) * 100, 1) for c in (0, 1)] for k, v in ciri.items()}
H["ciri_persen"] = {k: dict(normal=v[0], phishing=v[1]) for k, v in pc.items()}
for k, v in pc.items(): say(f"    {k:28s} normal {v[0]:5.1f}%   phishing {v[1]:5.1f}%   selisih {v[1] - v[0]:+5.1f} poin")


def dua_bar(ax, nama, a, b, xl):
    yy = np.arange(len(nama)); h = .38
    ax.barh(yy + h / 2, a, h, color=NAVY, label="Normal"); ax.barh(yy - h / 2, b, h, color=PINK, label="Phishing")
    ax.set_yticks(yy); ax.set_yticklabels(nama); ax.invert_yaxis(); ax.set_xlabel(xl); ax.legend()
    for i, (p, q) in enumerate(zip(a, b)):
        ax.text(p, i + h / 2, f" {p}%", va="center", fontsize=7); ax.text(q, i - h / 2, f" {q}%", va="center", fontsize=7)


fig, ax = plt.subplots(figsize=(8, 3.1)); dua_bar(ax, list(pc), [v[0] for v in pc.values()], [v[1] for v in pc.values()], "% pesan di kelas tsb")
simpan(fig, "eda_ciri.png")

say("\n4c. Korelasi fitur dengan label (Spearman; label biner 0/1)")
konstan = [c for c in F.columns if F[c].nunique() <= 1]
H["fitur_konstan"] = konstan
if konstan:
    say("    Fitur konstan (nilai sama di seluruh data, tidak informatif, dikeluarkan dari korelasi): " + ", ".join(konstan))
Fv = F.drop(columns=konstan)
sp = Fv.apply(lambda c: c.corr(pd.Series(y), method="spearman")).drop("n_kata_teks").sort_values(key=abs, ascending=False)
pe = Fv.apply(lambda c: c.corr(pd.Series(y), method="pearson")).drop("n_kata_teks").reindex(sp.index)
for k in sp.index[:8]: say(f"    {k:22s} Spearman {sp[k]:+.3f}   Pearson {pe[k]:+.3f}")
H["korelasi_label"] = {k: dict(spearman=round(float(sp[k]), 3), pearson=round(float(pe[k]), 3)) for k in sp.index}
top = sp.index[:12]
fig, ax = plt.subplots(figsize=(6.2, 3.8)); ax.barh(top[::-1], sp[top][::-1].values, color=[PINK if v > 0 else NAVY for v in sp[top][::-1].values])
ax.axvline(0, color="#888", lw=.8); ax.set_title("12 fitur paling berkorelasi dengan label (Spearman)"); simpan(fig, "eda_korelasi_label.png")

say("\n4d. Multivariat: heatmap korelasi antarfitur (eda_heatmap.png) dan pair plot (eda_pairplot.png)")
pilih = list(top[:10])
C = Fv[pilih].corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.4, 5.2)); im = ax.imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(pilih))); ax.set_xticklabels(pilih, rotation=60, ha="right", fontsize=7); ax.set_yticks(range(len(pilih))); ax.set_yticklabels(pilih, fontsize=7)
for i in range(len(pilih)):
    for j in range(len(pilih)): ax.text(j, i, f"{C.values[i, j]:.1f}", ha="center", va="center", fontsize=6, color="white" if abs(C.values[i, j]) > .6 else "#222")
fig.colorbar(im, fraction=.046); ax.set_title("Korelasi Spearman antarfitur"); simpan(fig, "eda_heatmap.png")

Cf = Fv.drop(columns=["n_kata_teks"]).corr(method="spearman"); namaf = list(Cf.columns)
fig, ax = plt.subplots(figsize=(9.2, 7.8)); im = ax.imshow(Cf.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(namaf))); ax.set_xticklabels(namaf, rotation=75, ha="right", fontsize=6.5); ax.set_yticks(range(len(namaf))); ax.set_yticklabels(namaf, fontsize=6.5)
fig.colorbar(im, fraction=.04); ax.set_title(f"Heatmap korelasi Spearman seluruh fitur ({len(namaf)} fitur tidak konstan)", fontsize=10); simpan(fig, "eda_heatmap_penuh.png")
kembar = [(a, b, round(float(C.loc[a, b]), 2)) for i, a in enumerate(pilih) for b in pilih[i + 1:] if abs(C.loc[a, b]) >= .8]
H["fitur_berkorelasi_tinggi"] = kembar
say("    Pasangan fitur berkorelasi tinggi (|rho| >= 0,8): " + (", ".join(f"{a}~{b} ({r})" for a, b, r in kembar) if kembar else "tidak ada"))
pp = [c for c in ("n_char", "n_digit", "maks_panjang_angka", "n_url") if c in F.columns]
fig, axs = plt.subplots(len(pp), len(pp), figsize=(7.2, 7.2))
rng = np.random.default_rng(0)
for i, a in enumerate(pp):
    for j, b in enumerate(pp):
        ax = axs[i, j]
        if i == j:
            for k, w in ((0, NAVY), (1, PINK)): ax.hist(F.loc[y == k, a].clip(upper=F[a].quantile(.99)), bins=20, alpha=.6, color=w)
        else:
            for k, w in ((0, NAVY), (1, PINK)):
                m_ = y == k; ax.scatter(F.loc[m_, b].clip(upper=F[b].quantile(.99)) + rng.normal(0, .15, m_.sum()),
                                        F.loc[m_, a].clip(upper=F[a].quantile(.99)) + rng.normal(0, .15, m_.sum()), s=4, alpha=.4, color=w)
        if i == len(pp) - 1: ax.set_xlabel(b, fontsize=7)
        if j == 0: ax.set_ylabel(a, fontsize=7)
        ax.tick_params(labelsize=6)
simpan(fig, "eda_pairplot.png")

say("\n4e. Kata teratas per kelas dan token ciri paling membedakan (eda_kata.png, eda_token.png)")
from collections import Counter     # noqa: E402
STOP = set("yang dan di ke dari untuk dengan ini itu anda kamu saya aku ada akan atau pada juga dalam tidak sudah sdh yg dg utk tp ya ga nya adalah the and to of you for is".split())
tk = {k: Counter(w for t_ in df[df.kelas == k].teks for w in re.findall(r"[a-z]{3,}", t_.lower()) if w not in STOP).most_common(12) for k in ("Normal", "Phishing")}
H["kata_teratas"] = tk
for k in tk: say(f"    {k:9s}: " + ", ".join(f"{w}({c})" for w, c in tk[k][:8]))
fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
for a_, (k, w) in zip(ax, (("Normal", NAVY), ("Phishing", PINK))):
    ws, cs = zip(*tk[k][::-1]); a_.barh(ws, cs, color=w); a_.set_title("Kata teratas: " + k)
simpan(fig, "eda_kata.png")
tok = df.teks.map(lambda x: set(w for w in normalisasi(x).split() if w.startswith("z")))
rows_ = []
for z in sorted(set().union(*tok)):
    m_ = tok.map(lambda s_: z in s_).values
    rows_.append((z, round(float(m_[y == 0].mean()) * 100, 1), round(float(m_[y == 1].mean()) * 100, 1)))
rows_ = sorted(rows_, key=lambda r: -abs(r[2] - r[1]))[:10]; H["token_ciri"] = rows_
fig, ax = plt.subplots(figsize=(8, 3.2)); dua_bar(ax, [r[0] for r in rows_], [r[1] for r in rows_], [r[2] for r in rows_], "% pesan yang memuat token")
simpan(fig, "eda_token.png")

# bigram teratas per kelas
def top_bigram(sub, n=10):
    c = Counter()
    for t_ in sub:
        w_ = [w for w in re.findall(r"[a-z]{3,}", t_.lower())]
        c.update(" ".join(p) for p in zip(w_, w_[1:]) if not (p[0] in STOP and p[1] in STOP))
    return c.most_common(n)
bg = {k: top_bigram(df[df.kelas == k].teks) for k in ("Normal", "Phishing")}; H["bigram_teratas"] = bg
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4))
for a_, (k, w) in zip(ax, (("Normal", NAVY), ("Phishing", PINK))):
    ws, cs = zip(*bg[k][::-1]); a_.barh(ws, cs, color=w); a_.set_title("Pasangan kata teratas: " + k, fontsize=9); a_.tick_params(axis="y", labelsize=7)
simpan(fig, "eda_bigram.png")
# sebaran tingkat risiko isi pesan (zrisiko0-4 hasil normalisasi)
def tingkat(s_):
    for z in s_:
        if z.startswith("zrisiko"): return int(z[-1])
    return 0
rk = tok.map(tingkat)
tab = pd.crosstab(rk, df.kelas).reindex(columns=["Normal", "Phishing"], fill_value=0); H["tingkat_risiko"] = {str(i): r.to_dict() for i, r in tab.iterrows()}
persen = (tab / tab.sum() * 100)
fig, ax = plt.subplots(figsize=(6.4, 3.2)); xx = np.arange(len(persen)); w = .38
ax.bar(xx - w / 2, persen["Normal"], w, color=NAVY, label="Normal"); ax.bar(xx + w / 2, persen["Phishing"], w, color=PINK, label="Phishing")
ax.set_xticks(xx); ax.set_xticklabels([f"Risiko {i}" for i in persen.index]); ax.set_ylabel("% pesan di kelas tsb"); ax.legend()
ax.set_title("Sebaran tingkat risiko isi pesan (0 = aman ... 4 = sangat berisiko)", fontsize=9); simpan(fig, "eda_risiko.png")

# =====================================================================================================
# 5. INTERPRETASI DAN LANGKAH BERIKUTNYA
# =====================================================================================================
judul("5. INTERPRETASI DAN PENYIAPAN LANGKAH BERIKUTNYA")
ins = []
rasio = fk["Normal"] / max(fk["Phishing"], 1)
ket = "seimbang" if .67 <= rasio <= 1.5 else ("agak tidak seimbang (ringan)" if .33 <= rasio <= 3 else "TIDAK seimbang")
ins.append(f"Kelas {ket} (normal:phishing = {rasio:.2f}:1). " +
           ("Akurasi dan F1 sama-sama layak dilaporkan." if ket == "seimbang" else "Gunakan class_weight=balanced dan laporkan presisi, recall, F1, bukan akurasi saja."))
mp = F.loc[y == 1, "n_char"].median(); mn = F.loc[y == 0, "n_char"].median()
ins.append(f"Panjang pesan berbeda (median phishing {mp:.0f} vs normal {mn:.0f} karakter). Panjang termasuk fitur, tetapi berpotensi jadi 'jalan pintas' bila "
           "data normal dan phishing berasal dari gaya/sumber berbeda.")
gap = pc["Ada tautan"][1] - pc["Ada tautan"][0]
if gap >= 30:
    ins.append(f"PERINGATAN jalan pintas: tautan muncul di {pc['Ada tautan'][1]}% pesan phishing tetapi hanya {pc['Ada tautan'][0]}% pesan normal. Model bisa "
               "mempelajari 'ada tautan = phishing' lalu menuduh tautan resmi (kampus, jadwal, seminar). Perlu data normal yang memuat tautan resmi.")
ins.append("Nominal uang, deret angka panjang, dan tautan pendek adalah pembeda terkuat (lihat korelasi); ini mendukung keputusan menambah fitur struktur "
           "karena TF-IDF tidak memahami angka dan bentuk tautan.")
if miring.shape[0]:
    ins.append(f"{len(miring)} dari {len(ST)} variabel miring kanan (banyak nilai 0, sedikit nilai sangat besar). Model berbasis pohon tidak terpengaruh oleh skala/miring, "
               "sehingga transformasi log tidak wajib; TF-IDF sudah memakai sublinear tf.")
if kembar:
    ins.append("Ada fitur yang sangat berkorelasi (" + ", ".join(f"{a}~{b}" for a, b, _ in kembar[:3]) + "): redundan tetapi tidak merusak model pohon/regularisasi LR.")
if len(ts) == 1:
    ins.append("Hanya ada SATU sumber data: hasil evaluasi mencerminkan domain sumber itu saja (mis. SMS), belum tentu pesan media sosial.")
H["insight"] = ins
say("5a. Insight utama, pola, dan anomali")
for i, t in enumerate(ins, 1): say(f"   {i}. {t}")
lanjut = ["Feature engineering: pertahankan 26 fitur struktur + token ciri tautan/isi (sudah ada di fitur.py dan fitur_struktur.py).",
          "Transformasi teks: normalisasi (huruf kecil, URL -> zurl, nomor -> znomor, nominal -> zrupiah) lalu TF-IDF 1-2 gram, sublinear tf, L2.",
          "Pemilihan algoritma: Logistic Regression (basis kata, mudah dijelaskan) + Histogram Gradient Boosting (angka, tautan, interaksi) lewat stacking.",
          "Penanganan data: class_weight=balanced; pembagian stratified 60/20/20 (Indonesia) agar proporsi kelas terjaga; tidak ada kebocoran (TF-IDF dilatih hanya pada data latih).",
          "Evaluasi: laporkan presisi, recall, F1, AUC, dan confusion matrix; cek domain pada soal game; waspadai jalan pintas tautan dan tambah data bergaya media sosial."]
H["langkah_lanjut"] = lanjut
say("\n5b. Langkah berikutnya")
for i, t in enumerate(lanjut, 1): say(f"   {i}. {t}")

with open(os.path.join(OUT, "eda_hasil.json"), "w", encoding="utf-8") as f:
    json.dump(H, f, ensure_ascii=False, indent=1, default=str)
with open(os.path.join(OUT, "eda_laporan.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LAP))
say(f"\nEDA selesai. Grafik dan laporan ada di: {OUT}")
if TAMPIL:
    say("Menampilkan grafik... (tutup semua jendela grafik untuk mengakhiri program)")
    plt.show()