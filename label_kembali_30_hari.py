#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LABEL "PASIEN KEMBALI DALAM N HARI" (default N = 30) - dari data bersih akupuntur
================================================================================
Satuan analisis : 1 baris = 1 HARI KUNJUNGAN seorang pasien (nomor_rm + tanggal).
Label           : kembali_30h = 1 jika pasien yang sama datang lagi 1..30 hari setelah
                  kunjungan itu; 0 jika tidak; KOSONG (NA) jika kunjungan terjadi < 30 hari
                  sebelum tanggal data terakhir (belum cukup waktu untuk diamati / censored).

Input  : data_bersih_akupuntur.xlsx  (sheet transaksi_bersih + rekam_medis_bersih)
Output : <out>/dataset_kembali_30h.csv   tabel fitur + label (siap untuk modeling)
         <out>/ringkasan_label_30h.csv   ringkasan distribusi label
         (opsional) baseline model logistic regression jika scikit-learn terpasang

Pakai  :
    pip install pandas numpy openpyxl scikit-learn
    python label_kembali_30_hari.py --input data_bersih_akupuntur.xlsx --out output_label
    python label_kembali_30_hari.py --input data_bersih_akupuntur.xlsx --horizon 20
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

# Fitur statis pasien dari rekam medis yang AMAN dipakai (diketahui saat/ sebelum kunjungan).
# Sengaja TIDAK dipakai: perubahan_keluhan, respons_pasien_setelah_terapi, rencana_terapi_berikutnya,
# efek_samping_reaksi, edukasi_pasien -> dicatat sesudah terapi (berpotensi membocorkan label).
RM_FEATURES = ["umur", "jenis_kelamin", "alamat", "pekerjaan", "keluhan_utama", "jenis_terapi",
               "sejak_kapan_keluhan_dirasakan", "riwayat_terapi_sebelumnya", "tingkat_nyeri"]


# %% ============================ 1. LOAD ============================
def load(path):
    t = pd.read_excel(path, sheet_name="transaksi_bersih")
    r = pd.read_excel(path, sheet_name="rekam_medis_bersih", dtype={"no_hp": str})
    print(f"Transaksi: {t.shape}, Rekam medis: {r.shape}")
    return t, r


# %% ============================ 2. TABEL KUNJUNGAN ============================
def build_visits(t, use_fallback_date=True):
    """Transaksi -> 1 baris per (nomor_rm, hari kunjungan), dengan penyaringan data tidak andal."""
    n0 = len(t)
    t = t[t["nomor_rm"].notna() & ~t["flag_rm_tidak_ditemukan"].fillna(False).astype(bool)].copy()
    n_rm = n0 - len(t)

    tgl = t["tanggal_kunjungan"]
    if use_fallback_date:  # cadangan: tanggal transaksi, tapi hanya yang BUKAN hasil imputasi
        asli = t["tanggal_transaksi"].where(~t["flag_tgl_transaksi_diimputasi"].fillna(False).astype(bool))
        tgl = tgl.fillna(asli)
    t["tgl"] = pd.to_datetime(tgl).dt.normalize()
    n_tgl = int(t["tgl"].isna().sum())
    t = t.dropna(subset=["tgl"])
    print(f"Dibuang: {n_rm} transaksi (RM tidak dikenal), {n_tgl} transaksi (tanggal kosong). Sisa {len(t)}.")

    v = (t.groupby(["nomor_rm", "tgl"], as_index=False)
          .agg(n_transaksi=("id_transaksi", "count"),
               jumlah_layanan=("jumlah_layanan", "sum"),
               total_tagihan=("total_pembayaran", lambda s: s.sum(min_count=1)),
               pakai_home_service=("biaya_home_service", lambda s: bool((s.fillna(0) > 0).any())),
               nama_layanan=("nama_layanan", "first"),
               nama_terapis=("nama_terapis", "first"),
               metode_pembayaran=("metode_pembayaran", "first"),
               status_pembayaran=("status_pembayaran", "first"))
          .sort_values(["nomor_rm", "tgl"]).reset_index(drop=True))
    print(f"Hari kunjungan unik: {len(v)} dari {v['nomor_rm'].nunique()} pasien.")
    return v


# %% ============================ 3. FITUR RIWAYAT + LABEL ============================
def add_history_and_label(v, horizon):
    g = v.groupby("nomor_rm")
    # --- fitur riwayat: HANYA memakai informasi sampai hari kunjungan itu (tanpa kebocoran)
    v["kunjungan_ke"] = g.cumcount() + 1
    v["hari_sejak_kunjungan_sebelumnya"] = g["tgl"].diff().dt.days
    v["hari_sejak_kunjungan_pertama"] = (v["tgl"] - g["tgl"].transform("min")).dt.days
    v["rata2_selang_hari_sebelumnya"] = g["hari_sejak_kunjungan_sebelumnya"].transform(lambda s: s.expanding().mean())
    tagihan = v["total_tagihan"].fillna(0)
    v["total_tagihan_kumulatif_sebelumnya"] = tagihan.groupby(v["nomor_rm"]).cumsum() - tagihan
    v["bulan_kunjungan"] = v["tgl"].dt.month
    v["hari_dalam_minggu"] = v["tgl"].dt.dayofweek  # 0 = Senin

    # --- label
    v["tgl_kunjungan_berikutnya"] = g["tgl"].shift(-1)
    v["selisih_hari_ke_berikutnya"] = (v["tgl_kunjungan_berikutnya"] - v["tgl"]).dt.days
    tgl_akhir = v["tgl"].max()
    batas = tgl_akhir - pd.Timedelta(days=horizon)
    v["bisa_diamati"] = v["tgl"] <= batas          # window label penuh berada di dalam data
    col = f"kembali_{horizon}h"
    v[col] = (v["selisih_hari_ke_berikutnya"] <= horizon).astype("Int64")   # tanpa kunjungan lanjutan -> 0
    v.loc[~v["bisa_diamati"], col] = pd.NA                                  # censored -> kosong
    print(f"Tanggal data terakhir: {tgl_akhir.date()} | kunjungan setelah {batas.date()} "
          f"tidak dilabeli (belum cukup {horizon} hari): {int((~v['bisa_diamati']).sum())} baris")
    return v, col


def add_patient_features(v, r):
    r = r.drop_duplicates("nomor_rm")[["nomor_rm"] + RM_FEATURES]
    out = v.merge(r, on="nomor_rm", how="left")
    out["ada_di_rekam_medis"] = out["umur"].notna() | out["keluhan_utama"].notna()
    return out


# %% ============================ 4. RINGKASAN ============================
def summarize(df, col, horizon, outdir):
    d = df[df[col].notna()].copy()
    d[col] = d[col].astype(int)
    print("\n" + "=" * 20 + f" RINGKASAN LABEL {col} " + "=" * 20)
    rows = [
        ("total_hari_kunjungan", len(df)),
        ("dilabeli (bisa diamati)", len(d)),
        ("tidak dilabeli (censored)", int(df[col].isna().sum())),
        (f"kembali dalam {horizon} hari (1)", int(d[col].sum())),
        (f"tidak kembali (0)", int((d[col] == 0).sum())),
        ("persen kembali", round(d[col].mean() * 100, 1)),
        ("median selisih ke kunjungan berikutnya (hari)", df["selisih_hari_ke_berikutnya"].median()),
        ("pasien unik dilabeli", d["nomor_rm"].nunique()),
    ]
    summ = pd.DataFrame(rows, columns=["metrik", "nilai"])
    print(summ.to_string(index=False))

    print("\nPersen kembali per urutan kunjungan:")
    by_k = d.groupby(d["kunjungan_ke"].clip(upper=5))[col].agg(["count", "mean"]).round(3)
    by_k.index = [f"{i}{'+' if i == 5 else ''}" for i in by_k.index]
    print(by_k.to_string())
    print("\nPersen kembali per bulan kunjungan:")
    print(d.groupby(d["tgl"].dt.to_period("M"))[col].agg(["count", "mean"]).round(3).to_string())
    print("\nPersen kembali per layanan (>= 15 kunjungan):")
    by_l = d.groupby("nama_layanan")[col].agg(["count", "mean"]).round(3)
    print(by_l[by_l["count"] >= 15].sort_values("mean", ascending=False).to_string())

    summ.to_csv(outdir / f"ringkasan_label_{horizon}h.csv", index=False)
    return d


# %% ============================ 5. BASELINE MODEL (opsional) ============================
def baseline_model(d, col, horizon):
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, roc_auc_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError:
        print("\n(scikit-learn tidak terpasang -> baseline model dilewati)")
        return

    num = ["kunjungan_ke", "hari_sejak_kunjungan_sebelumnya", "hari_sejak_kunjungan_pertama",
           "rata2_selang_hari_sebelumnya", "total_tagihan_kumulatif_sebelumnya", "n_transaksi",
           "jumlah_layanan", "total_tagihan", "umur", "tingkat_nyeri", "bulan_kunjungan", "hari_dalam_minggu"]
    cat = ["pakai_home_service", "nama_layanan", "nama_terapis", "metode_pembayaran", "jenis_kelamin",
           "keluhan_utama", "jenis_terapi", "sejak_kapan_keluhan_dirasakan", "riwayat_terapi_sebelumnya"]
    X = d[num + cat].copy()
    X["pakai_home_service"] = X["pakai_home_service"].astype(str)
    for c in cat:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    y = d[col].astype(int)

    # Split BERDASAR WAKTU + purge: baris latih yang window labelnya menyentuh periode uji dibuang
    cut = d["tgl"].quantile(0.75)
    train = d["tgl"] <= cut - pd.Timedelta(days=horizon)
    test = d["tgl"] > cut
    print(f"\n{'=' * 20} BASELINE MODEL (logistic regression) {'=' * 20}")
    print(f"Latih: {int(train.sum())} baris (<= {(cut - pd.Timedelta(days=horizon)).date()}) | "
          f"Uji: {int(test.sum())} baris (> {cut.date()}) | purge {horizon} hari di antaranya")
    if y[train].nunique() < 2 or y[test].nunique() < 2 or test.sum() < 20:
        print("Data uji/latih terlalu kecil atau satu kelas -> model dilewati.")
        return

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="(kosong)")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=5))]), cat)])
    model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    model.fit(X[train], y[train])
    p = model.predict_proba(X[test])[:, 1]
    print(f"Base rate uji      : {y[test].mean():.3f}")
    print(f"ROC AUC            : {roc_auc_score(y[test], p):.3f}")
    print(f"PR AUC (AP)        : {average_precision_score(y[test], p):.3f}  (bandingkan dengan base rate)")
    print("Catatan: data kecil -> hasil ini hanya patokan awal, bukan model final.")


# %% ============================ 6. MAIN ============================
def main():
    ap = argparse.ArgumentParser(description="Label pasien kembali dalam N hari")
    ap.add_argument("--input", default="data_bersih_akupuntur.xlsx")
    ap.add_argument("--out", default="output_label")
    ap.add_argument("--horizon", type=int, default=30, help="jendela hari (default 30)")
    ap.add_argument("--no-model", action="store_true", help="lewati baseline model")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t, r = load(a.input)
    v = build_visits(t)
    v, col = add_history_and_label(v, a.horizon)
    df = add_patient_features(v, r)
    df.to_csv(out / f"dataset_kembali_{a.horizon}h.csv", index=False, encoding="utf-8-sig")
    d = summarize(df, col, a.horizon, out)
    if not a.no_model:
        baseline_model(d, col, a.horizon)
    print(f"\nTersimpan di: {out}/dataset_kembali_{a.horizon}h.csv  (kolom label: {col})")


if __name__ == "__main__":
    main()