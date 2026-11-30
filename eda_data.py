"""EDA sederhana - jalankan SETELAH ambil_data.py, SEBELUM latih_hibrida.py.
Lima tahap: 1 struktur | 2 pembersihan | 3 statistik | 4 hubungan variabel | 5 kesimpulan.
Hasil di laporan/: eda_laporan.txt + 5 grafik. Opsi: --tanpa-tampil (grafik hanya disimpan)."""
import os
import sys

import matplotlib
TAMPIL = "--tanpa-tampil" not in sys.argv
if not TAMPIL:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fitur import URL_RE
from fitur_struktur import NAMA, matriks

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "laporan"); os.makedirs(OUT, exist_ok=True)
NAVY, PINK = "#1f2a6b", "#e8326f"
LAP = []


def say(t=""):
    print(t); LAP.append(str(t))


def simpan(fig, nama):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, nama), dpi=150)


# 1. STRUKTUR DATA
say("== 1. STRUKTUR DATA")
path = os.path.join(BASE, "data", "publik", "gabungan.csv")
if not os.path.exists(path):
    sys.exit("gabungan.csv belum ada. Jalankan dulu: python ambil_data.py")
raw = pd.read_csv(path, low_memory=False)
say(f"Baris x kolom: {raw.shape[0]} x {raw.shape[1]}")
say(raw.dtypes.to_frame("tipe").assign(kosong=raw.isna().sum(), unik=raw.nunique()).to_string())

# 2. PEMBERSIHAN
say("\n== 2. PEMBERSIHAN")
df = raw.dropna(subset=["teks", "label"]).copy()
df["teks"] = df["teks"].astype(str)
n_dup = int(df.duplicated("teks").sum())
df = df.drop_duplicates("teks").reset_index(drop=True)
df["kelas"] = df["label"].astype(int).map({0: "Normal", 1: "Phishing"})
y = df["label"].astype(int).values
say(f"Kosong dihapus: {len(raw) - len(df) - n_dup} | duplikat dihapus: {n_dup} | baris bersih: {len(df)}")
F = pd.DataFrame(matriks(df["teks"]), columns=NAMA)
F.insert(0, "n_kata_teks", df.teks.str.split().str.len().values)
q1, q3 = F["n_char"].quantile(.25), F["n_char"].quantile(.75)
n_out = int((F["n_char"] > q3 + 1.5 * (q3 - q1)).sum())
say(f"Outlier panjang pesan (aturan IQR): {n_out} pesan. Tidak dihapus karena umumnya penipuan nyata.")

# 3. STATISTIK DESKRIPTIF
say("\n== 3. STATISTIK DESKRIPTIF")
st = pd.DataFrame({"mean": F.mean(), "median": F.median(), "std": F.std(), "min": F.min(), "maks": F.max(), "skewness": F.skew()}).round(2)
st.to_csv(os.path.join(OUT, "eda_statistik.csv"))
say(st.loc[["n_char", "n_kata_teks", "n_digit", "n_url"]].to_string())
fk = df.kelas.value_counts().reindex(["Normal", "Phishing"])
for k, v in fk.items():
    say(f"Kelas {k}: {v} ({100 * v / len(df):.1f}%)")

# 4. HUBUNGAN ANTARVARIABEL (5 grafik)
say("\n== 4. HUBUNGAN ANTARVARIABEL")
ts = df.pivot_table(index="sumber", columns="kelas", values="teks", aggfunc="count", fill_value=0)
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
ax[0].bar(fk.index, fk.values, color=[NAVY, PINK]); ax[0].set_title("Frekuensi kelas"); ax[0].set_ylim(0, fk.max() * 1.15)
for i, v in enumerate(fk.values): ax[0].text(i, v, f"{v}", ha="center", va="bottom")
ts.plot.barh(ax=ax[1], color=[NAVY, PINK]); ax[1].set_title("Per sumber"); ax[1].set_ylabel("")
simpan(fig, "eda_kelas.png")

fig, ax = plt.subplots(figsize=(5, 3))
for k, w in (("Normal", NAVY), ("Phishing", PINK)):
    ax.hist(df.loc[df.kelas == k, "teks"].str.len(), bins=40, alpha=.6, color=w, label=k, density=True)
ax.set_title("Panjang pesan (karakter)"); ax.legend(); simpan(fig, "eda_panjang.png")

ciri = {"Ada tautan": df.teks.str.contains(URL_RE).values, "Angka >= 6 digit": F["maks_panjang_angka"].values >= 6,
        "Nominal uang": F["ada_rupiah_uang"].values > 0, "Tanda seru": F["n_seru"].values > 0}
pc = {k: [round(float(v[y == c].mean()) * 100, 1) for c in (0, 1)] for k, v in ciri.items()}
for k, v in pc.items():
    say(f"  {k:18s} normal {v[0]:5.1f}% | phishing {v[1]:5.1f}%")
fig, ax = plt.subplots(figsize=(6, 3)); pos = np.arange(len(pc))
ax.barh(pos + .2, [v[0] for v in pc.values()], .38, color=NAVY, label="Normal")
ax.barh(pos - .2, [v[1] for v in pc.values()], .38, color=PINK, label="Phishing")
ax.set_yticks(pos); ax.set_yticklabels(list(pc)); ax.invert_yaxis(); ax.set_xlabel("% pesan"); ax.legend()
simpan(fig, "eda_ciri.png")

Fv = F.loc[:, F.nunique() > 1]
sp = Fv.apply(lambda c: c.corr(pd.Series(y), method="spearman")).drop("n_kata_teks").sort_values(key=abs, ascending=False)
top = sp.index[:10]
for k in top[:5]:
    say(f"  korelasi dengan label: {k:20s} {sp[k]:+.2f}")
fig, ax = plt.subplots(figsize=(5.5, 3.5))
ax.barh(top[::-1], sp[top][::-1].values, color=[PINK if v > 0 else NAVY for v in sp[top][::-1].values])
ax.set_title("10 fitur paling berkorelasi dengan label"); simpan(fig, "eda_korelasi_label.png")

C = Fv[list(top)].corr(method="spearman")
fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(10)); ax.set_xticklabels(top, rotation=60, ha="right", fontsize=7)
ax.set_yticks(range(10)); ax.set_yticklabels(top, fontsize=7)
fig.colorbar(im, fraction=.046); ax.set_title("Korelasi antarfitur"); simpan(fig, "eda_heatmap.png")

# 5. KESIMPULAN
say("\n== 5. KESIMPULAN")
rasio = fk["Normal"] / fk["Phishing"]
say(f"1. Kelas {'seimbang' if .67 <= rasio <= 1.5 else 'tidak seimbang'} (normal:phishing = {rasio:.2f}:1).")
say(f"2. Tautan ada di {pc['Ada tautan'][1]}% phishing vs {pc['Ada tautan'][0]}% normal -> risiko model belajar 'ada tautan = phishing'.")
say("3. Angka, nominal uang, dan tautan adalah pembeda terkuat -> alasan menambah fitur struktur di samping TF-IDF.")
if len(ts) == 1:
    say("4. Hanya satu sumber data: hasil belum tentu berlaku untuk pesan media sosial.")
say("Langkah berikutnya: latih_hibrida.py (TF-IDF + LR + HistGradientBoosting, split train/val/test).")

with open(os.path.join(OUT, "eda_laporan.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LAP))
if TAMPIL:
    plt.show()