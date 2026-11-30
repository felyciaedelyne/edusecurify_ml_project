"""Latih & bandingkan model pada data PUBLIK (data/publik/gabungan.csv), lalu simpan model_medsos.joblib.

Masalah yang ditangani: dataset email Kaggle berbahasa Inggris dan panjang, sedangkan game memakai pesan pendek
BAHASA INDONESIA. Bila email membanjiri data, model bisa salah menilai pesan Indonesia. Karena itu skrip ini
MEMILIH konfigurasi berdasarkan bukti di pesan Indonesia (data validasi), bukan menebak:
    1. semua_data           : semua sumber, bobot sama
    2. semua_data_bobot_id  : semua sumber, contoh Indonesia diberi bobot besar (total bobot setara sumber lain)
    3. campuran_bobot_id    : hanya sumber yang punya KEDUA kelas (hindari model menebak dari gaya/asal sumber), Indonesia berbobot
    4. indonesia_saja       : hanya sumber Indonesia
Konfigurasi dengan F1 terbaik pada validasi Indonesia dipakai. Data uji Indonesia dibuka sekali di akhir.

Pembagian data (Indonesia): 60% LATIH / 20% VALIDASI / 20% UJI, stratifikasi, random_state tetap; sumber lain 80% latih / 20% uji.
  LATIH = melatih model (TF-IDF, LR, GB); VALIDASI = memilih konfigurasi; UJI = dibuka sekali untuk laporan akhir.
Laporan memuat akurasi, presisi, recall, spesifisitas, F1, AUC, dan confusion matrix (TN FP FN TP) tiap model
pada data TRAINING, VALIDASI, dan UJI, plus ringkasan selisih train-test (deteksi overfitting).
EDA ada di eda_data.py (jalankan sebelum ini). Grafik evaluasi (confusion matrix, ROC, dll.) otomatis dibuat ke laporan/ (lewati: --tanpa-grafik)

Aturan evaluasi: data uji tidak dipakai memilih apa pun; data/game_items.csv (soal game, ditulis manual)
hanya cek domain, BUKAN data latih.

Jalankan: python latih_hibrida.py            (pilih konfigurasi + laporan)
          python latih_hibrida.py --tanpa-tampil   (grafik hanya disimpan, tidak muncul di layar)
          python latih_hibrida.py --tanpa-grafik   (lewati pembuatan grafik laporan/)
          python latih_hibrida.py --lintas   (tambah uji lintas-sumber, lebih lama)
          python latih_hibrida.py --indonesia-saja   (paksa hanya data Indonesia; tanpa pemilihan otomatis)
"""
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from fitur_struktur import matriks
from hibrida import Hibrida, buat_lr

BASE = os.path.dirname(os.path.abspath(__file__))
MAKS_TOTAL = int(os.environ.get("EDU_MAKS_TOTAL", 30000))     # batas jumlah pesan untuk latih+uji
# nama sumber (= nama file CSV tanpa ekstensi) yang berbahasa Indonesia; tambahkan bila punya data Indonesia lain
SUMBER_INDONESIA = ("dataset_sms_spam_v1",)
TAMPIL = "--tanpa-tampil" not in sys.argv and "--tanpa-grafik" not in sys.argv   # grafik evaluasi dimunculkan di akhir
CAMPURAN = []      # sumber yang punya phishing DAN normal (diisi di main)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def skor(y, p):
    y = np.asarray(y)
    pred = (np.asarray(p) >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()      # confusion matrix: baris = sebenarnya, kolom = prediksi
    return dict(n=int(len(y)), akurasi=round(accuracy_score(y, pred), 4),
                presisi=round(precision_score(y, pred, zero_division=0), 4),
                recall=round(recall_score(y, pred, zero_division=0), 4),
                spesifisitas=round(float(tn / (tn + fp)) if tn + fp else 0.0, 4),
                f1=round(f1_score(y, pred, zero_division=0), 4),
                auc=round(roc_auc_score(y, p), 4) if len(set(y)) > 1 else None,
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def bobot_untuk(tr, mode):
    """Bobot per baris sesuai konfigurasi."""
    w = np.ones(len(tr))
    if mode.endswith("bobot_id"):
        idn = tr["indo"].values
        if idn.sum() and (~idn).sum():
            w[idn] = min((~idn).sum() / idn.sum(), 30.0)      # total bobot Indonesia ~ setara sumber lain
    return w


def data_latih(tr, mode):
    if mode == "indonesia_saja":
        return tr[tr["indo"]]
    if mode == "campuran_bobot_id":
        return tr[tr["sumber"].isin(CAMPURAN)]
    return tr


def latih_tiga(tr, w):
    """A = TF-IDF+LR (baseline), B = fitur struktur saja, C = hibrida."""
    A = buat_lr().fit(tr["teks"], tr["label"], clf__sample_weight=w)
    B = HistGradientBoostingClassifier(max_depth=4, max_iter=250, learning_rate=0.08, class_weight="balanced",
                                       random_state=0).fit(matriks(tr["teks"]), tr["label"], sample_weight=w)
    C = Hibrida().fit(tr["teks"], tr["label"], w)
    return A, B, C


def prediksi(m3, teks):
    A, B, C = m3
    return {"A_tfidf_lr": A.predict_proba(teks)[:, 1],
            "B_struktur_gb": B.predict_proba(matriks(teks))[:, 1],
            "C_hibrida": C.predict_proba(teks)[:, 1]}


def cetak(bagian, isi):
    print(f"\n== {bagian}")
    for k, v in isi.items():
        print("  ", k.ljust(15), v)


def laporan_grafik(df, tr, va, uji, t, mode, m3, uji_lain=None):
    """Grafik EVALUASI (split, confusion matrix, ROC, metrik, CV, kesalahan) -> folder laporan/ (png + evaluasi_hasil.json).
    (EDA ada di eda_data.py.)
    df = seluruh data bersih; tr/va/uji = bagian latih/validasi/uji (pembagian SAMA dengan di atas);
    t = data latih efektif untuk konfigurasi terpilih; m3 = (A, B, C) hasil latih_tiga."""
    import matplotlib
    if not TAMPIL:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import roc_curve
    from sklearn.model_selection import StratifiedKFold

    OUT = os.path.join(BASE, "laporan"); os.makedirs(OUT, exist_ok=True)
    NAVY, PINK, GREY, HIJAU = "#1f2a6b", "#e8326f", "#9aa0c0", "#2a8f5a"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    H = {}
    NM = {"A_tfidf_lr": "A. TF-IDF + LR", "B_struktur_gb": "B. Struktur + GB", "C_hibrida": "C. Hibrida"}
    WARNA = {"A_tfidf_lr": GREY, "B_struktur_gb": HIJAU, "C_hibrida": PINK}

    def simpan(fig, nama):
        fig.tight_layout(); fig.savefig(os.path.join(OUT, nama), dpi=150)
        if not TAMPIL: plt.close(fig)

    # ======== B. pembagian data ========
    bagian = {"Latih (train)": tr}
    if va is not None: bagian["Validasi (val)"] = va
    bagian["Uji (test) Indonesia" if uji_lain is not None else "Uji (test)"] = uji
    if uji_lain is not None and len(uji_lain): bagian["Uji (test) sumber lain"] = uji_lain
    H["split"] = {k: dict(n=int(len(v)), normal=int((v.label == 0).sum()), phishing=int(v.label.sum())) for k, v in bagian.items()}
    fig, ax = plt.subplots(figsize=(8, 2.6)); bot = np.zeros(len(bagian)); nm = list(bagian)
    for lab, w in ((0, NAVY), (1, PINK)):
        v = np.array([(b.label == lab).sum() for b in bagian.values()]); ax.barh(nm, v, left=bot, color=w, label=("Normal", "Phishing")[lab]); bot += v
    for i, b in enumerate(bagian.values()): ax.text(bot[i], i, f"  n={len(b)}", va="center", fontsize=8)
    ax.invert_yaxis(); ax.legend(loc="lower right"); ax.set_xlabel("Jumlah pesan"); simpan(fig, "split.png")
    H["konfigurasi"] = mode; H["n_latih_efektif"] = int(len(t))

    # ======== C. metrik + confusion matrix ========
    def evaluasi(b):
        ps = prediksi(m3, b["teks"]); return {k: skor(b["label"], p) for k, p in ps.items()}, ps
    ev_te, ps_te = evaluasi(uji); H["test"] = ev_te
    ev_va = None
    if va is not None: ev_va, _ = evaluasi(va); H["val"] = ev_va
    gp = os.path.join(BASE, "data", "game_items.csv"); g = None
    if os.path.exists(gp):
        g = pd.read_csv(gp); H["game"], ps_g = evaluasi(g)

    def gambar_cm(ev, judul, nama):
        fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.9))
        for a_, k in zip(ax, NM):
            e = ev[k]; cm = np.array([[e["TN"], e["FP"]], [e["FN"], e["TP"]]])
            a_.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
            for i in range(2):
                for j in range(2): a_.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "#1b1f33")
            a_.set_xticks([0, 1]); a_.set_xticklabels(["Normal", "Phishing"]); a_.set_yticks([0, 1]); a_.set_yticklabels(["Normal", "Phishing"])
            a_.set_xlabel("Prediksi"); a_.set_ylabel("Sebenarnya"); a_.set_title(NM[k], fontsize=9); a_.spines[:].set_visible(False)
        fig.suptitle(judul, fontsize=10); simpan(fig, nama)
    gambar_cm(ev_te, "Confusion matrix - data UJI (threshold 0.5)", "cm_test.png")
    if ev_va: gambar_cm(ev_va, "Confusion matrix - data VALIDASI (threshold 0.5)", "cm_val.png")
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for k in NM:
        f_, t_, _ = roc_curve(uji["label"], ps_te[k]); ax.plot(f_, t_, color=WARNA[k], lw=2, label=f"{NM[k]} (AUC {ev_te[k]['auc']})")
    ax.plot([0, 1], [0, 1], "--", color="#bbb"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(fontsize=7, loc="lower right"); ax.set_title("Kurva ROC - data uji", fontsize=9); simpan(fig, "roc_test.png")
    fig, ax = plt.subplots(figsize=(8, 2.9)); met = ["akurasi", "presisi", "recall", "f1"]; x = np.arange(4); w = .26
    for i, k in enumerate(NM):
        v = [ev_te[k][m_] for m_ in met]; ax.bar(x + (i - 1) * w, v, w, color=WARNA[k], label=NM[k])
        for xi, vi in zip(x + (i - 1) * w, v): ax.text(xi, vi, f"{vi:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(["Akurasi", "Presisi", "Recall", "F1"]); ax.set_ylim(.8, 1.08)
    ax.legend(ncol=3, fontsize=7, loc="upper center", frameon=False); ax.set_title("Metrik pada data uji", fontsize=9); simpan(fig, "metrik_test.png")

    # grafik TRAIN vs VAL vs TEST
    ev_tr, _ = evaluasi(t); H["train"] = ev_tr
    gambar_cm(ev_tr, "Confusion matrix - data TRAINING (threshold 0.5)", "cm_train.png")
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    for a_, met_, jd in zip(ax, ("f1", "akurasi"), ("F1", "Akurasi")):
        xx = np.arange(3); w = .26; paket = [("Train", ev_tr)] + ([("Validasi", ev_va)] if ev_va else []) + [("Uji", ev_te)]
        for i, (nm_, ev_) in enumerate(paket):
            v = [ev_[k][met_] for k in NM]; a_.bar(xx + (i - (len(paket) - 1) / 2) * w, v, w, label=nm_, color=[NAVY, "#5a64a8", PINK][i])
            for xi, vi in zip(xx + (i - (len(paket) - 1) / 2) * w, v): a_.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=6.5)
        a_.set_xticks(xx); a_.set_xticklabels([NM[k].replace(". ", ".\n").replace(" + ", "\n+ ") for k in NM], fontsize=7); a_.set_title(jd + ": train vs validasi vs uji", fontsize=9)
        a_.set_ylim(.5, 1.08)
    ax[0].legend(fontsize=7, ncol=3, loc="upper center", frameon=False); simpan(fig, "metrik_train_val_test.png")

    # ======== D. kestabilan (validasi silang pada data latih; uji tidak disentuh) ========
    cv = {k: [] for k in NM}
    for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=0).split(t["teks"], t["label"]):
        A_ = t.iloc[a_]; B_ = t.iloc[b_]; pp = prediksi(latih_tiga(A_, bobot_untuk(A_, mode)), B_["teks"])
        for k in cv: cv[k].append(skor(B_["label"], pp[k])["f1"])
    H["cv_f1"] = {k: dict(rata=round(float(np.mean(v)), 4), std=round(float(np.std(v)), 4), lipatan=[round(x_, 3) for x_ in v]) for k, v in cv.items()}

    # ======== E. analisis kesalahan model C + indikator kebocoran templat ========
    p = ps_te["C_hibrida"]; sl = uji.assign(p=p, pred=(p >= .5).astype(int)); sl = sl[sl.pred != sl.label]
    H["salah_uji"] = [dict(teks=r.teks[:160], label=int(r.label), p=round(float(r.p), 3)) for r in sl.itertuples()]
    if g is not None:
        gs = g.assign(p=ps_g["C_hibrida"]); gs = gs[(gs.p >= .5).astype(int) != gs.label]
        H["salah_game"] = [dict(teks=r.teks[:130], label=int(r.label), p=round(float(r.p), 3)) for r in gs.itertuples()]
    vz = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(tr["teks"])
    sim = (vz.transform(uji["teks"]) @ vz.transform(tr["teks"]).T).max(axis=1).toarray().ravel()
    H["kemiripan_uji_latih"] = dict(median=round(float(np.median(sim)), 3), persen_ge_080=round(float((sim >= .8).mean() * 100), 1))
    fig, ax = plt.subplots(figsize=(5.2, 2.8)); ax.hist(sim, bins=25, color=NAVY); ax.axvline(.8, color=PINK, ls="--")
    ax.set_xlabel("Kemiripan tertinggi pesan uji dengan pesan latih (cosine, char n-gram)", fontsize=7); ax.set_ylabel("Jumlah pesan uji")
    simpan(fig, "kemiripan.png")
    with open(os.path.join(OUT, "evaluasi_hasil.json"), "w", encoding="utf-8") as f:
        json.dump(H, f, ensure_ascii=False, indent=1, default=str)
    log(f"Laporan grafik tersimpan di {OUT}")


if __name__ == "__main__":
    lintas = "--lintas" in sys.argv
    paksa_indo = "--indonesia-saja" in sys.argv
    path = os.path.join(BASE, "data", "publik", "gabungan.csv")
    if not os.path.exists(path):
        sys.exit("data/publik/gabungan.csv belum ada. Jalankan dulu: python ambil_data.py")
    df = pd.read_csv(path).dropna().drop_duplicates("teks").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str[:1500]
    df["sumber"] = df["sumber"].astype(str).str.replace(r"\.(csv|tsv)$", "", regex=True)   # "x.csv" -> "x"
    df["indo"] = df["sumber"].isin(SUMBER_INDONESIA)
    cnt = df.groupby(["sumber", "label"]).size().unstack(fill_value=0)
    CAMPURAN[:] = [k for k in cnt.index if cnt.loc[k].min() >= 100]   # punya kedua kelas (>=100 contoh tiap kelas)
    print("sumber dengan kedua kelas:", CAMPURAN)
    if len(df) > MAKS_TOTAL:       # jaga waktu latih tetap wajar; sumber kecil (mis. Indonesia) tetap utuh
        kecil = df[df.groupby("sumber")["teks"].transform("count") < 1500]
        besar = df.drop(kecil.index)
        besar, _ = train_test_split(besar, train_size=max(MAKS_TOTAL - len(kecil), 1000), stratify=besar["label"], random_state=0)
        df = pd.concat([kecil, besar]).reset_index(drop=True)
    log(f"scikit-learn {sklearn.__version__} | {len(df)} pesan, {int(df.label.sum())} phishing, {int(df.indo.sum())} pesan Indonesia")
    print(df.pivot_table(index="sumber", columns="label", values="teks", aggfunc="count", fill_value=0)
          .rename(columns={0: "normal", 1: "phishing"}))

    ada_indo = df["indo"].sum() >= 100 and df[df.indo]["label"].nunique() == 2
    if ada_indo:       # Indonesia: 60% latih / 20% validasi / 20% uji ; sumber lain: 80% latih / 20% uji
        indo = df[df.indo]
        i_tv, i_te = train_test_split(indo, test_size=0.2, stratify=indo["label"], random_state=42)
        i_tr, i_va = train_test_split(i_tv, test_size=0.25, stratify=i_tv["label"], random_state=42)
        lain = df[~df.indo]
        if len(lain):
            l_tr, l_te = train_test_split(lain, test_size=0.2, stratify=lain["label"], random_state=42)
        else:
            l_tr, l_te = lain, lain
        tr = pd.concat([l_tr, i_tr]); te_lain, te_indo, va_indo = l_te, i_te, i_va
    else:
        log("PERINGATAN: data Indonesia tidak ada/terlalu sedikit; model tidak bisa dicek untuk pesan Indonesia.")
        tr, te_lain = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
        te_indo = va_indo = None

    # ---- 1) pilih konfigurasi berdasarkan validasi Indonesia ----
    mode = "semua_data"
    pilih = {}
    if paksa_indo and ada_indo:
        mode = "indonesia_saja"
        log("konfigurasi dipaksa: indonesia_saja")
    elif ada_indo and len(l_tr):
        daftar_konf = ["semua_data", "semua_data_bobot_id"]
        if any(k not in SUMBER_INDONESIA for k in CAMPURAN):      # ada sumber campuran selain Indonesia
            daftar_konf.append("campuran_bobot_id")
        daftar_konf.append("indonesia_saja")
        for m in daftar_konf:
            t = data_latih(tr, m)
            log(f"konfigurasi '{m}': melatih pada {len(t)} pesan...")
            h = Hibrida().fit(t["teks"], t["label"], bobot_untuk(t, m))
            pilih[m] = skor(va_indo["label"], h.predict_proba(va_indo["teks"])[:, 1])
        cetak("pemilihan konfigurasi (validasi pesan Indonesia)", pilih)
        mode = max(pilih, key=lambda m: (pilih[m]["f1"], pilih[m]["akurasi"]))
        log(f"-> konfigurasi dipilih: {mode}")
    elif ada_indo:
        mode = "indonesia_saja"

    # ---- 2) laporan 3 model pada konfigurasi terpilih ----
    t = data_latih(tr, mode)
    w = bobot_untuk(t, mode)
    log(f"melatih 3 model (konfigurasi '{mode}') pada {len(t)} pesan...")
    m3 = latih_tiga(t, w)
    lap = {"konfigurasi_dipilih": mode, "pemilihan_validasi_indonesia": pilih}
    # metrik TRAINING = ukuran seberapa baik model menghafal data latih; bandingkan dengan validasi/uji untuk mendeteksi overfitting
    lap["latih_TRAINING"] = {k: skor(t["label"], v) for k, v in prediksi(m3, t["teks"]).items()}
    if va_indo is not None:
        lap["validasi_INDONESIA"] = {k: skor(va_indo["label"], v) for k, v in prediksi(m3, va_indo["teks"]).items()}
    if te_indo is not None:
        lap["uji_INDONESIA"] = {k: skor(te_indo["label"], v) for k, v in prediksi(m3, te_indo["teks"]).items()}
    if len(te_lain):
        ps = prediksi(m3, te_lain["teks"])
        lap["uji_sumber_lain"] = {k: skor(te_lain["label"], v) for k, v in ps.items()}
        M = matriks(te_lain["teks"])      # subset angka panjang / tautan (titik lemah TF-IDF)
        for nama, mask in {"ada_tautan": M[:, 11] > 0, "angka_panjang": M[:, 7] > 0}.items():
            yy = te_lain["label"].values[mask]
            if mask.sum() >= 20 and len(set(yy)) > 1:
                lap["subset_" + nama] = {k: skor(yy, v[mask]) for k, v in ps.items()}
    gp = os.path.join(BASE, "data", "game_items.csv")
    if os.path.exists(gp):
        g = pd.read_csv(gp)
        lap["soal_game_cek_domain"] = {k: skor(g["label"], v) for k, v in prediksi(m3, g["teks"]).items()}

    if lintas:
        lap["lintas_sumber"] = {}
        for s, b in df.groupby("sumber"):
            a = df[df.sumber != s]
            if len(b) >= 200 and b["label"].nunique() == 2 and a["label"].nunique() == 2:
                log(f"lintas-sumber: latih tanpa '{s}', uji di '{s}' ({len(b)} pesan)")
                a = a.sample(min(len(a), 15000), random_state=0)
                lap["lintas_sumber"][s] = {k: skor(b["label"], v) for k, v in
                                           prediksi(latih_tiga(a, np.ones(len(a))), b["teks"]).items()}
    # ringkasan overfitting: selisih F1 training vs validasi/uji
    print("\n== ringkasan TRAIN vs VAL vs TEST (F1, akurasi) dan selisihnya")
    for k in lap["latih_TRAINING"]:
        tr_f, tr_a = lap["latih_TRAINING"][k]["f1"], lap["latih_TRAINING"][k]["akurasi"]
        va_f = lap.get("validasi_INDONESIA", {}).get(k, {}).get("f1"); te_f = lap.get("uji_INDONESIA", {}).get(k, {}).get("f1")
        gap = (tr_f - te_f) if te_f is not None else None
        print(f"   {k:15s} F1 train {tr_f:.4f} | val {va_f if va_f is not None else '-'} | test {te_f if te_f is not None else '-'}"
              + (f" | selisih train-test {gap:+.4f}" + ("  <- indikasi overfitting" if gap > 0.05 else "") if gap is not None else "")
              + f" | akurasi train {tr_a:.4f}")
    lap["ringkasan_overfitting"] = {k: dict(f1_train=lap["latih_TRAINING"][k]["f1"], f1_val=lap.get("validasi_INDONESIA", {}).get(k, {}).get("f1"),
                                            f1_test=lap.get("uji_INDONESIA", {}).get(k, {}).get("f1")) for k in lap["latih_TRAINING"]}
    for bagian, isi in lap.items():
        if bagian == "ringkasan_overfitting":
            continue
        if bagian in ("konfigurasi_dipilih", "pemilihan_validasi_indonesia"):
            continue
        if bagian == "lintas_sumber":
            for s, d in isi.items():
                cetak(f"lintas-sumber: uji di {s}", d)
        else:
            cetak(bagian, isi)

    # ---- 2b) grafik evaluasi (confusion matrix, ROC, dll.) -> laporan/ ----
    if "--tanpa-grafik" not in sys.argv:
        try:
            if te_indo is not None:
                laporan_grafik(df, tr, va_indo, te_indo, t, mode, m3, te_lain if len(te_lain) else None)
            else:
                laporan_grafik(df, tr, None, te_lain, t, mode, m3)
        except ImportError as e:
            print(f"[LEWATI] grafik: {e}. Pasang dengan: pip install matplotlib (atau jalankan dengan --tanpa-grafik)")

    # ---- 3) model akhir: SEMUA data (latih+validasi+uji) dengan konfigurasi terpilih ----
    log("melatih model akhir pada SEMUA data...")
    semua = data_latih(df, mode)
    final = Hibrida().fit(semua["teks"], semua["label"], bobot_untuk(semua, mode))
    joblib.dump(final, os.path.join(BASE, "model_medsos.joblib"), compress=3)
    meta = dict(sklearn=sklearn.__version__, jenis="hibrida: TF-IDF+LR (kata) + fitur struktur + HistGradientBoosting",
                konfigurasi=mode, n_latih=int(len(semua)), sumber={k: int(v) for k, v in semua.sumber.value_counts().items()},
                evaluasi=lap)
    with open(os.path.join(BASE, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, default=str)
    log("Tersimpan model_medsos.joblib + model_meta.json")
    if TAMPIL and "--tanpa-grafik" not in sys.argv:
        try:
            import matplotlib.pyplot as plt
            if plt.get_fignums():
                log("Menampilkan grafik evaluasi... (tutup semua jendela grafik untuk mengakhiri program)")
                plt.show()
        except ImportError:
            pass
