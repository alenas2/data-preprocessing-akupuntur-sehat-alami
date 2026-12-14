#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DATA WRANGLING - Dataset Sintetis Akupuntur "Sehat Alami" (versi kotor)
=======================================================================
Alur:
  1. GATHERING  : baca 3 sheet (rekam medis, transaksi, booking pelanggan)
  2. ASSESSING  : profil kualitas data MENTAH (missing, duplikat, tipe campuran,
                  spasi/kapitalisasi, placeholder, nilai tidak valid, integritas antar tabel)
  3. CLEANING   : standardisasi nama kolom, teks, tanggal, jam, nomor HP, rupiah,
                  boolean, kategori, validasi rentang, deduplikasi, fitur turunan
  4. VALIDASI   : cek ulang kualitas data setelah dibersihkan (before vs after)
  5. EDA        : statistik deskriptif + grafik
  6. EXPORT     : xlsx/csv bersih, log pembersihan, laporan, grafik

Catatan membaca ulang hasil: nomor telepon bertipe teks, jadi gunakan
    pd.read_excel(f, dtype={"no_hp": str, "kontak": str})   # atau pd.read_csv(..., dtype=str)

Cara pakai:
    pip install pandas numpy matplotlib openpyxl
    python data_wrangling_akupunktur.py --input data.xlsx --out output

Tips: file ini memakai penanda `# %%` sehingga bisa dijalankan per-sel di
VS Code / Spyder / Jupyter (jupytext).
"""

# %% ============================ 0. IMPORT & KONFIGURASI ============================
import argparse
import difflib
import re
import warnings
from datetime import datetime, time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # aman dijalankan tanpa layar; hapus baris ini jika ingin plt.show()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)

DEFAULT_INPUT = "data_sintetis_akupuntur_sehat_alami_kotor.xlsx"
SHEETS = {
    "rm": "data_rekam_medis",
    "trx": "data_transaksi",
    "bk": "data_pelanggan",  # sebenarnya berisi data booking
}
TODAY = pd.Timestamp.today().normalize()
MIN_DATE = pd.Timestamp("2025-01-01")  # tanggal operasional paling awal yang masuk akal

# token yang sebenarnya = "data kosong"
MISSING_TOKENS = {"", "-", "--", "?", "nan", "none", "null", "n/a", "na",
                  "tidak diketahui", "tidak diukur", "belum diketahui"}

# Biaya home service yang sah: 0 (tidak ada home service) atau Rp10.000 - Rp25.000
HS_MIN, HS_MAX = 10_000, 25_000

OUT_DIR = None  # diisi di main()
CLEAN_LOG = []  # (tabel, kolom, jumlah_sel_berubah, keterangan)


# %% ============================ 1. FUNGSI BANTU ============================
def log(table, col, n, note):
    CLEAN_LOG.append({"tabel": table, "kolom": col, "sel_berubah": int(n), "aksi": note})


def clean_str(x):
    """Trim, rapikan spasi ganda, ubah placeholder ('-', '?', ...) menjadi NaN.
    Nilai non-string dibiarkan."""
    if not isinstance(x, str):
        return x
    s = re.sub(r"\s+", " ", x).strip()
    return np.nan if s.lower() in MISSING_TOKENS else s


def changed_count(before, after):
    b, a = before.astype(object), after.astype(object)
    same = (b == a) | (b.isna() & a.isna())
    return int((~same).sum())


def apply_col(df, table, col, func, note, new_col=None):
    """Terapkan func ke kolom, catat jumlah sel yang berubah ke log."""
    before = df[col]
    after = before.map(func)
    log(table, new_col or col, changed_count(before, after), note)
    df[new_col or col] = after
    return df


def to_snake(c):
    c = re.sub(r"\(.*?\)", "", c)             # buang satuan dalam kurung
    c = re.sub(r"[^0-9a-zA-Z]+", "_", c).strip("_")
    return c.lower()


def canonicalize(s):
    """Samakan varian kapitalisasi/spasi: ambil bentuk paling sering sebagai baku."""
    s = s.map(clean_str)
    key = s.map(lambda v: re.sub(r"\s*/\s*", "/", v).lower() if isinstance(v, str) else v)
    tmp = pd.DataFrame({"key": key, "val": s}).dropna()
    if tmp.empty:
        return s

    def best(x):
        vc = x.value_counts()
        return sorted(vc.index, key=lambda v: (-vc[v], v.isupper(), v))[0]

    return key.map(tmp.groupby("key")["val"].agg(best))


def fuzzy_snap(s, min_major=4, cutoff=0.85):
    """Koreksi typo: nilai langka diarahkan ke nilai umum yang sangat mirip."""
    vc = s.value_counts()
    major = vc[vc >= min_major].index.tolist()
    mapping = {}
    for v in vc[vc < min_major].index:
        m = difflib.get_close_matches(v, major, n=1, cutoff=cutoff)
        if m:
            mapping[v] = m[0]
    return s.map(lambda v: mapping.get(v, v)), mapping


def clean_category(df, table, col, note="standardisasi kategori (trim, kapitalisasi, spasi)"):
    before = df[col]
    after = canonicalize(before)
    log(table, col, changed_count(before, after), note)
    df[col] = after
    return df


def set_col(df, table, col, after, note):
    """Ganti isi kolom dengan hasil `after` dan catat jumlah sel yang berubah ke CLEAN_LOG."""
    log(table, col, changed_count(df[col], after), note)
    df[col] = after
    return df


def clean_cat_fuzzy(df, table, col, min_major=4, cutoff=0.85):
    """canonicalize + koreksi typo, dengan pencatatan log."""
    after = canonicalize(df[col])
    snapped, _ = fuzzy_snap(after.dropna(), min_major=min_major, cutoff=cutoff)
    after = snapped.reindex(df.index)
    return set_col(df, table, col, after, "standardisasi kategori + koreksi typo")


def clean_home_service(df, table):
    """Home service sah = 0 atau HS_MIN..HS_MAX; selain itu (negatif, 2.500, 500.000, ...) -> NaN."""
    v = df["biaya_home_service"]
    bad = v.notna() & (v != 0) & ~v.between(HS_MIN, HS_MAX)
    log(table, "biaya_home_service", bad.sum(),
        f"di luar 0 / Rp{HS_MIN:,}-Rp{HS_MAX:,} -> NaN".replace(",", "."))
    df.loc[bad, "biaya_home_service"] = np.nan
    return df


def std_ttd(v):
    return "Simulasi / tidak berlaku" if isinstance(v, str) and ("simulasi" in v.lower() or "berlaku" in v.lower()) else np.nan


# ---- tanggal & jam
ID_MONTHS = {"januari": "Jan", "februari": "Feb", "maret": "Mar", "april": "Apr", "mei": "May",
             "juni": "Jun", "juli": "Jul", "agustus": "Aug", "agu": "Aug", "september": "Sep",
             "oktober": "Oct", "okt": "Oct", "november": "Nov", "nopember": "Nov",
             "desember": "Dec", "des": "Dec"}
DATE_FORMATS = ["%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y",
                "%d.%m.%Y", "%d.%m.%y", "%d-%m-%y", "%d/%m/%y", "%d-%b-%Y", "%d %b %Y",
                "%d %b %y", "%d-%b-%y"]


def parse_date(x):
    """Aneka format (datetime Excel, '6 Januari 2026', '12-Jul-1963', '27.12.79', ...) -> Timestamp."""
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return pd.NaT
    if isinstance(x, (datetime, pd.Timestamp)):
        return pd.Timestamp(x).normalize()
    if isinstance(x, (int, float, np.number)):  # serial date Excel
        return (pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(x))).normalize() \
            if 20000 < float(x) < 60000 else pd.NaT
    s = clean_str(x)
    if not isinstance(s, str):
        return pd.NaT
    s = re.sub(r"[A-Za-z]+", lambda m: ID_MONTHS.get(m.group().lower(), m.group()), s)
    for fmt in DATE_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(s, fmt))
        except ValueError:
            continue
    return pd.NaT


def parse_time(x):
    """'1130', '16:30 WIB', '12:00 PM', '14.00', '13 siang', time(...) -> 'HH:MM'."""
    s = ""
    if isinstance(x, (time, datetime, pd.Timestamp)):
        h, mi = x.hour, x.minute          # nilai berformat jam dari Excel: tetap divalidasi di bawah
    else:
        s = clean_str(x)
        if not isinstance(s, str):
            return np.nan
        s = s.lower()
        m = re.search(r"(\d{1,2})(?:[:.]?(\d{2}))?", s)
        if not m:
            return np.nan
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if ("pm" in s or "siang" in s or "sore" in s or "malam" in s) and h < 12:
            h += 12
        if ("am" in s or "pagi" in s) and h == 12:
            h = 0
    if not (0 <= h <= 23 and 0 <= mi <= 59) or not (7 <= h <= 21):  # jam operasional wajar
        return np.nan
    return f"{h:02d}:{mi:02d}"


# ---- angka
def parse_number(x):
    """Ambil angka pertama dari teks: '38thn' -> 38, '40 menit' -> 40, '36,8' -> 36.8."""
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(x))
    return float(m.group().replace(",", ".")) if m else np.nan


def parse_rupiah(x):
    """'Rp 150.000', '150rb', '250,000', 95000 -> float."""
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = str(x).lower().strip()
    if s in MISSING_TOKENS:
        return np.nan
    s = s.replace("rp", "").replace(" ", "")
    mult = 1
    m = re.fullmatch(r"(-?[\d.,]+)(rb|ribu|k)", s)
    if m:
        s, mult = m.group(1), 1_000
    m = re.fullmatch(r"(-?[\d.,]+)(jt|juta)", s)
    if m:
        s, mult = m.group(1), 1_000_000
    neg = s.startswith("-")
    s = s.lstrip("-")
    s = re.sub(r"[.,]", "", s) if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", s) else s.replace(",", ".")
    try:
        v = float(s) * mult
    except ValueError:
        return np.nan
    return -v if neg else v


def in_range(lo, hi):
    return lambda v: v if (pd.notna(v) and lo <= v <= hi) else np.nan


def parse_phone(x):
    """Normalisasi ke format 62xxxxxxxxxx; nomor palsu/terpotong -> NaN."""
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return np.nan
    digits = re.sub(r"\D", "", str(int(x)) if isinstance(x, (int, float, np.number)) else str(x))
    if digits.startswith("62"):
        digits = digits[2:]
    elif digits.startswith("0"):
        digits = digits[1:]
    if not digits.startswith("8") or not (9 <= len(digits) <= 12) or len(set(digits)) <= 2:
        return np.nan
    return "62" + digits


# ---- nama, id, boolean
TITLE_RE = re.compile(r"^(sdr|sdri|bpk|bapak|ibu|tn|ny|nn|an)\.?\s+", re.I)


def std_name(x):
    s = clean_str(x)
    if not isinstance(s, str):
        return np.nan
    s = TITLE_RE.sub("", s).strip()
    return s.title() if s else np.nan


def std_rm(x):
    s = clean_str(x)
    if not isinstance(s, str):
        return np.nan
    m = re.search(r"(\d+)", s)
    return f"SA-{int(m.group(1)):04d}" if m else np.nan


def std_trx(x):
    s = clean_str(x)
    if not isinstance(s, str):
        return np.nan
    m = re.search(r"(\d+)", s)
    return f"TRX-{int(m.group(1)):04d}" if m else np.nan


YES = {"ya", "y", "iya", "true", "1", "yes", "ada"}
NO = {"tidak", "tdk", "t", "false", "0", "no", "n", "tak"}


def std_bool(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, float, np.number)) and not pd.isna(x):
        return bool(x) if x in (0, 1) else pd.NA
    s = clean_str(x)
    if not isinstance(s, str):
        return pd.NA
    s = s.lower()
    return True if s in YES else False if s in NO else pd.NA


def std_gender(x):
    s = clean_str(x)
    if not isinstance(s, str):
        return np.nan
    s = re.sub(r"[-\s]+", "", s.lower())
    if s in {"perempuan", "p", "wanita", "female", "f", "cewek"}:
        return "Perempuan"
    if s in {"lakilaki", "l", "pria", "male", "m", "laki", "cowok"}:
        return "Laki-laki"
    return np.nan


def std_therapist(x):
    s = clean_str(x)
    if not isinstance(s, str):
        return np.nan
    m = re.search(r"\b([abc])\b", s.lower())
    return f"Terapis {m.group(1).upper()}" if m else np.nan


def parse_bp(x):
    """'112/81 mmHg', '99\\71' -> (sistol, diastol); tidak valid -> (NaN, NaN)."""
    s = clean_str(x)
    if not isinstance(s, str):
        return (np.nan, np.nan)
    m = re.search(r"(\d{2,3})\s*[/\\]\s*(\d{2,3})", s)
    if not m:
        return (np.nan, np.nan)
    sis, dia = int(m.group(1)), int(m.group(2))
    return (sis, dia) if (70 <= sis <= 250 and 40 <= dia <= 150 and sis > dia) else (np.nan, np.nan)


def clean_temp(x):
    v = parse_number(x)
    if pd.isna(v):
        return np.nan
    if 300 <= v <= 420:        # 366 -> 36.6 (titik desimal hilang)
        v /= 10
    elif 3.0 <= v <= 4.2:      # 3.65 -> 36.5 (titik desimal salah tempat)
        v *= 10
    return v if 35 <= v <= 40.5 else np.nan


def age_at(dob, ref):
    if pd.isna(dob) or pd.isna(ref):
        return np.nan
    return ref.year - dob.year - ((ref.month, ref.day) < (dob.month, dob.day))


# %% ============================ 2. GATHERING ============================
def gather(path):
    xl = pd.ExcelFile(path)
    print("Sheet ditemukan:", xl.sheet_names)
    data = {k: xl.parse(v) for k, v in SHEETS.items()}
    for k, d in data.items():
        print(f"  - {SHEETS[k]:<20} {d.shape[0]:>4} baris x {d.shape[1]:>2} kolom")
    return data


# %% ============================ 3. ASSESSING (data mentah) ============================
def profile(df, name):
    """Profil per-kolom: missing, tipe campuran, spasi, kapitalisasi, placeholder."""
    rows = []
    for c in df.columns:
        nn = df[c].dropna()
        types = nn.map(lambda v: type(v).__name__).value_counts().to_dict()
        strs = nn[nn.map(lambda v: isinstance(v, str))].astype(str)
        ws =int((strs != strs.str.strip()).sum() + strs.str.contains(r"\s{2,}", regex=True).sum()) \
            if len(strs) else 0
        norm = strs.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        rows.append({
            "tabel": name, "kolom": c,
            "n_missing": int(df[c].isna().sum()),
            "pct_missing": round(df[c].isna().mean() * 100, 1),
            "n_unik": int(nn.astype(str).nunique()),
            "tipe_data": ", ".join(f"{k}:{v}" for k, v in types.items()),
            "tipe_campuran": len(types) > 1,
            "spasi_berlebih": ws,
            "varian_kapitalisasi/spasi": int(strs.nunique() - norm.nunique()) if len(strs) else 0,
            "placeholder(-,?,dll)": int(norm.isin(MISSING_TOKENS).sum()),
        })
    return pd.DataFrame(rows)


def assess_raw(data):
    print("\n" + "=" * 20 + " ASSESSING DATA MENTAH " + "=" * 20)
    prof = pd.concat([profile(d, SHEETS[k]) for k, d in data.items()], ignore_index=True)
    issues = []  # (tabel, jenis_masalah, jumlah, detail)

    for k, d in data.items():
        t = SHEETS[k]
        dup_full = int(d.duplicated().sum())
        issues.append((t, "Baris duplikat penuh", dup_full, ""))
        for c in prof[(prof.tabel == t) & prof.tipe_campuran]["kolom"]:
            issues.append((t, "Tipe data campuran", 1, c))
        for _, r in prof[(prof.tabel == t) & (prof.pct_missing >= 5)].iterrows():
            issues.append((t, "Missing >= 5%", r.n_missing, f"{r.kolom} ({r.pct_missing}%)"))

    rm, trx, bk = data["rm"], data["trx"], data["bk"]
    key_rm = rm["Nomor RM"].map(std_rm)
    issues.append((SHEETS["rm"], "Nomor RM duplikat (setelah standardisasi)", int(key_rm.duplicated().sum()), ""))
    issues.append((SHEETS["rm"], "Nomor RM format tidak baku", int((rm["Nomor RM"] != key_rm).sum()), ""))
    id_trx = trx["ID Transaksi"].map(std_trx)
    issues.append((SHEETS["trx"], "ID Transaksi duplikat", int(id_trx.duplicated().sum()), ""))
    issues.append((SHEETS["trx"], "Nomor RM tidak ada di rekam medis",
                   int((~trx["Nomor RM"].map(std_rm).isin(key_rm)).sum()), ""))
    issues.append((SHEETS["trx"], "Jumlah layanan <= 0 atau > 12",
                   int(((trx["Jumlah Layanan"] <= 0) | (trx["Jumlah Layanan"] > 12)).sum()), ""))
    for col in ["Tarif Layanan (Rp)", "Total Pembayaran (Rp)", "Jumlah Dibayar (Rp)", "Sisa Pembayaran (Rp)"]:
        v = trx[col].map(parse_rupiah)
        issues.append((SHEETS["trx"], f"{col}: negatif", int((v < 0).sum()), ""))
    for col in ["Tingkat nyeri (0–10)", "Umur (tahun)", "Jumlah jarum", "Durasi terapi (menit)",
                "Nadi (x/menit)"]:
        v = rm[col].map(parse_number)
        lim = {"Tingkat nyeri (0–10)": (0, 10), "Umur (tahun)": (0, 100), "Jumlah jarum": (0, 120),
               "Durasi terapi (menit)": (10, 180), "Nadi (x/menit)": (40, 200)}[col]
        issues.append((SHEETS["rm"], f"{col}: di luar rentang {lim}",
                       int(((v < lim[0]) | (v > lim[1])).sum()), ""))
    dob = rm["Tanggal lahir"].map(parse_date)
    issues.append((SHEETS["rm"], "Tanggal lahir di masa depan / tidak masuk akal",
                   int(((dob > TODAY) | (dob < "1900-01-01")).sum()), ""))
    for c in ["Tanggal kunjungan pertama", "Tanggal validasi"]:
        d_ = rm[c].map(parse_date)
        issues.append((SHEETS["rm"], f"{c}: di luar {MIN_DATE.date()}..hari ini",
                       int(((d_ > TODAY) | (d_ < MIN_DATE)).sum()), ""))
    iss = pd.DataFrame(issues, columns=["tabel", "jenis_masalah", "jumlah", "detail"])
    iss = iss[iss.jumlah > 0].reset_index(drop=True)

    for k, d in data.items():
        print(f"\n--- {SHEETS[k]}: {d.shape} ---")
        print(d.dtypes.value_counts().to_string())
    print("\nRingkasan temuan masalah kualitas data:")
    print(iss.to_string(index=False))
    return prof, iss


# %% ============================ 4. CLEANING ============================
def clean_rm(rm_raw, dedup_rm=True):
    t = "rekam_medis"
    df = rm_raw.copy()
    df.columns = [to_snake(c) for c in df.columns]
    n0 = len(df)

    # teks umum: trim + placeholder -> NaN (kolom bertipe teks)
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, str)).any():
            df[c] = df[c].map(clean_str)

    apply_col(df, t, "nomor_rm", std_rm, "format baku SA-0000")
    apply_col(df, t, "nama_lengkap", std_name, "trim, hapus gelar (Sdr./Ibu), Title Case")
    apply_col(df, t, "jenis_kelamin", std_gender, "P/L/Wanita/Pria/... -> Perempuan/Laki-laki")
    apply_col(df, t, "no_hp", parse_phone, "format 62xxxxxxxxxx; nomor palsu/terpotong -> NaN")

    # tanggal
    for c in ["tanggal_lahir", "tanggal_kunjungan_pertama", "tanggal_validasi"]:
        apply_col(df, t, c, parse_date, "parse aneka format tanggal")
    df["tanggal_lahir"] = df["tanggal_lahir"].where(
        (df["tanggal_lahir"] <= TODAY) & (df["tanggal_lahir"] >= "1900-01-01"))
    for c in ["tanggal_kunjungan_pertama", "tanggal_validasi"]:
        bad = (df[c] > TODAY) | (df[c] < MIN_DATE)
        log(t, c, bad.sum(), "tanggal di luar rentang operasional -> NaT")
        df.loc[bad, c] = pd.NaT

    # numerik
    apply_col(df, t, "umur", lambda v: in_range(0, 100)(parse_number(v)), "ekstrak angka ('38thn'), rentang 0-100")
    apply_col(df, t, "tingkat_nyeri", lambda v: in_range(0, 10)(parse_number(v)), "ekstrak angka, rentang 0-10")
    apply_col(df, t, "nadi", lambda v: in_range(40, 200)(parse_number(v)), "rentang 40-200 x/menit")
    apply_col(df, t, "suhu", clean_temp, "koma->titik, perbaiki 366/3.65, rentang 35-40.5")
    apply_col(df, t, "jumlah_jarum", lambda v: in_range(0, 120)(parse_number(v)), "rentang 0-120")
    apply_col(df, t, "durasi_terapi", lambda v: in_range(10, 180)(parse_number(v)), "ekstrak angka, rentang 10-180")
    bp = df["tekanan_darah"].map(parse_bp)
    df["sistol"], df["diastol"] = bp.map(lambda x: x[0]), bp.map(lambda x: x[1])
    log(t, "tekanan_darah->sistol,diastol", df["tekanan_darah"].notna().sum(), "pecah menjadi 2 kolom, validasi rentang")
    df = df.drop(columns="tekanan_darah")

    # boolean
    for c in ["electroacupuncture", "moxibustion", "persetujuan_tindakan"]:
        apply_col(df, t, c, std_bool, "Ya/Tdk/TRUE/1/0 -> boolean")
        df[c] = df[c].astype("boolean")

    # kategori
    apply_col(df, t, "nama_terapis", std_therapist, "A/B/C/Ters. B -> Terapis A/B/C")
    for c in ["pekerjaan", "keluhan_utama", "sejak_kapan_keluhan_dirasakan", "lokasi_keluhan",
              "keluhan_penyerta", "riwayat_penyakit_dahulu", "riwayat_alergi", "obat_yang_sedang_dikonsumsi",
              "riwayat_terapi_sebelumnya", "pemeriksaan_fisik", "pemeriksaan_lidah_nadi",
              "diagnosis_kerja_diagnosis_tcm", "jenis_terapi", "nama_layanan",
              "titik_akupunktur_area_tindakan", "tindakan_tambahan", "respons_pasien_setelah_terapi",
              "perubahan_keluhan", "efek_samping_reaksi", "rencana_terapi_berikutnya", "edukasi_pasien"]:
        clean_category(df, t, c)
    clean_cat_fuzzy(df, t, "alamat")
    for c in ["tanda_tangan_pasien", "tanda_tangan_terapis"]:
        apply_col(df, t, c, std_ttd, "varian 'simulasi/tidak berlaku' -> satu nilai baku")
    apply_col(df, t, "nama_pasien_untuk_validasi", std_name, "trim, Title Case, hapus gelar")

    # uang
    apply_col(df, t, "tarif_layanan", parse_rupiah, "Rp/rb/titik/koma -> angka")
    apply_col(df, t, "biaya_home_service", parse_rupiah, "Rp/rb/titik/koma -> angka")
    clean_home_service(df, t)

    # tarif outlier (salah ketik nol) & imputasi dari modus tarif per layanan
    modus = df.groupby("nama_layanan")["tarif_layanan"].agg(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
    ref = df["nama_layanan"].map(modus)
    out = df["tarif_layanan"].notna() & ref.notna() & ((df["tarif_layanan"] / ref >= 5) | (df["tarif_layanan"] / ref <= 0.2))
    df["flag_tarif_dikoreksi"] = out
    df.loc[out, "tarif_layanan"] = ref[out]
    miss = df["tarif_layanan"].isna() & ref.notna()
    df["flag_tarif_diimputasi"] = miss
    df.loc[miss, "tarif_layanan"] = ref[miss]
    log(t, "tarif_layanan", out.sum(), "outlier (x5 / <=1/5 modus layanan) diganti modus tarif layanan")
    log(t, "tarif_layanan", miss.sum(), "missing diisi modus tarif per nama_layanan")

    # umur vs tanggal lahir
    df["umur_dari_tgl_lahir"] = [age_at(d, v if pd.notna(v) else TODAY)
                                 for d, v in zip(df["tanggal_lahir"], df["tanggal_kunjungan_pertama"])]
    fill = df["umur"].isna() & df["umur_dari_tgl_lahir"].between(0, 100)
    df.loc[fill, "umur"] = df.loc[fill, "umur_dari_tgl_lahir"]
    log(t, "umur", fill.sum(), "missing diisi dari tanggal lahir")
    df["flag_umur_tidak_konsisten"] = (df["umur"] - df["umur_dari_tgl_lahir"]).abs() > 2
    df["kelompok_umur"] = pd.cut(df["umur"], [-1, 12, 17, 35, 55, 100],
                                 labels=["Anak (0-12)", "Remaja (13-17)", "Dewasa muda (18-35)",
                                         "Dewasa (36-55)", "Lansia (56+)"])

    # konsistensi
    sama = (df["nama_pasien_untuk_validasi"].fillna("").str.lower() == df["nama_lengkap"].fillna("").str.lower())
    df["flag_nama_validasi_beda"] = df["nama_pasien_untuk_validasi"].notna() & ~sama
    df["flag_validasi_sebelum_kunjungan"] = df["tanggal_validasi"] < df["tanggal_kunjungan_pertama"]

    # Nomor RM boleh muncul berulang karena satu pasien dapat memiliki beberapa kunjungan.
    # Hapus hanya baris yang seluruh nilainya identik; jangan menghapus berdasarkan nomor_rm.
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log(t, "(baris)", before_dedup - len(df), "baris duplikat penuh dihapus; kunjungan dengan nomor_rm sama dipertahankan")
    if dedup_rm:  # default: 1 Nomor RM = 1 pasien -> simpan baris paling lengkap (matikan dengan --keep-rm-duplicates)
        ranked = df.assign(_n=df.notna().sum(axis=1)).sort_values("_n", ascending=False, kind="stable")
        drop_idx = ranked.index[ranked["nomor_rm"].notna() & ranked.duplicated("nomor_rm", keep="first")]
        df = df.drop(index=drop_idx).reset_index(drop=True)
        log(t, "(baris)", len(drop_idx), "nomor_rm kembar dihapus (simpan baris yang paling lengkap)")
    df["flag_nomor_rm_kosong"] = df["nomor_rm"].isna()
    # nomor_rm kembar yang lolos dedup penuh (beda tipis di 1-2 kolom) -> tinjau manual
    df["flag_rm_duplikat"] = df["nomor_rm"].notna() & df["nomor_rm"].duplicated(keep=False)
    df["no_hp"] = df["no_hp"].astype("string")  # nomor telepon = teks, bukan angka
    for c in ["umur", "tingkat_nyeri", "nadi", "jumlah_jarum", "durasi_terapi", "sistol", "diastol"]:
        df[c] = df[c].round().astype("Int64")
    return df


SERVICE_STATUS = {"lunas": "Lunas", "paid": "Lunas", "sudah bayar": "Lunas",
                  "pembayaran sebagian": "Sebagian", "sebagian": "Sebagian", "dp": "Sebagian",
                  "belum dibayar": "Belum dibayar", "pending": "Belum dibayar"}
PAY_METHOD = {"qris": "QRIS", "qr": "QRIS", "qr code": "QRIS", "tunai": "Tunai", "cash": "Tunai",
              "debit": "Debit", "kartu debit": "Debit", "edc": "Debit", "transfer": "Transfer",
              "transfer bank": "Transfer", "trf": "Transfer", "tf": "Transfer",
              "belum ditentukan": "Belum ditentukan"}


def clean_trx(trx_raw, rm):
    t = "transaksi"
    df = trx_raw.copy()
    df.columns = [to_snake(c) for c in df.columns]
    n0 = len(df)
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, str)).any():
            df[c] = df[c].map(clean_str)

    apply_col(df, t, "id_transaksi", std_trx, "format baku TRX-0000")
    apply_col(df, t, "nomor_rm", std_rm, "format baku SA-0000")
    apply_col(df, t, "nama_customer", std_name, "trim, Title Case, hapus gelar")
    # nama customer kosong/singkat -> ambil dari rekam medis
    nama_rm = rm.drop_duplicates(subset=["nomor_rm"], keep="first").set_index("nomor_rm")["nama_lengkap"]
    ref = df["nomor_rm"].map(nama_rm)
    fill = ref.notna() & (df["nama_customer"].isna() | (df["nama_customer"].str.split().str.len() < ref.str.split().str.len()))
    log(t, "nama_customer", fill.sum(), "kosong/tidak lengkap -> diisi dari rekam medis via nomor_rm")
    df.loc[fill, "nama_customer"] = ref[fill]

    for c in ["tanggal_transaksi", "tanggal_kunjungan"]:
        apply_col(df, t, c, parse_date, "parse aneka format tanggal")
        bad = (df[c] > TODAY) | (df[c] < MIN_DATE)
        df.loc[bad, c] = pd.NaT
    fill = df["tanggal_transaksi"].isna() & df["tanggal_kunjungan"].notna()
    df["flag_tgl_transaksi_diimputasi"] = fill
    df.loc[fill, "tanggal_transaksi"] = df.loc[fill, "tanggal_kunjungan"]
    log(t, "tanggal_transaksi", fill.sum(), "kosong -> diasumsikan sama dengan tanggal_kunjungan (di-flag)")

    clean_cat_fuzzy(df, t, "nama_layanan", min_major=5, cutoff=0.9)
    set_col(df, t, "metode_pembayaran", canonicalize(df["metode_pembayaran"]).map(
        lambda v: PAY_METHOD.get(v.lower(), np.nan) if isinstance(v, str) else np.nan),
        "varian (qr/cash/trf/edc, ...) -> QRIS/Tunai/Debit/Transfer")
    set_col(df, t, "status_pembayaran", canonicalize(df["status_pembayaran"]).map(
        lambda v: SERVICE_STATUS.get(v.lower(), np.nan) if isinstance(v, str) else np.nan),
        "varian (paid/sudah bayar/dp, ...) -> Lunas/Sebagian/Belum dibayar")
    apply_col(df, t, "nama_terapis", std_therapist, "A/B/C/Ters. B -> Terapis A/B/C")
    set_col(df, t, "keterangan", canonicalize(df["keterangan"]), "standardisasi teks keterangan")

    for c in ["tarif_layanan", "biaya_home_service", "total_pembayaran", "jumlah_dibayar", "sisa_pembayaran"]:
        apply_col(df, t, c, parse_rupiah, "Rp/rb/titik/koma -> angka")
    df["sisa_asli"] = df["sisa_pembayaran"]  # nilai sisa apa adanya dari sumber (sudah jadi angka)
    for c in ["tarif_layanan", "total_pembayaran", "jumlah_dibayar", "sisa_pembayaran"]:
        neg = df[c] < 0
        log(t, c, neg.sum(), "nilai negatif -> NaN")
        df.loc[neg, c] = np.nan
    zero = df["tarif_layanan"] == 0
    df.loc[zero, "tarif_layanan"] = np.nan
    bad = (df["jumlah_layanan"] <= 0) | (df["jumlah_layanan"] > 12)
    log(t, "jumlah_layanan", bad.sum(), "<=0 atau >12 -> NaN")
    df.loc[bad, "jumlah_layanan"] = np.nan
    clean_home_service(df, t)

    # tarif: koreksi outlier (salah ketik nol) & imputasi dari modus per layanan
    modus = df.groupby("nama_layanan")["tarif_layanan"].agg(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
    ref = df["nama_layanan"].map(modus)
    out = df["tarif_layanan"].notna() & ref.notna() & ((df["tarif_layanan"] / ref >= 5) | (df["tarif_layanan"] / ref <= 0.2))
    df["flag_tarif_dikoreksi"] = out
    df.loc[out, "tarif_layanan"] = ref[out]
    log(t, "tarif_layanan", out.sum(), "outlier (x5 / <=1/5 modus layanan) diganti modus tarif layanan")
    miss = df["tarif_layanan"].isna() & ref.notna()
    df.loc[miss, "tarif_layanan"] = ref[miss]
    log(t, "tarif_layanan", miss.sum(), "missing diisi modus tarif per nama_layanan")

    # total_pembayaran = 0 padahal tarif > 0 -> tidak valid (kecuali keterangan menyebut gratis/promo)
    promo = df["keterangan"].fillna("").str.contains(r"gratis|free|promo|diskon 100|komplimen", case=False, regex=True)
    nol = (df["total_pembayaran"] == 0) & (df["tarif_layanan"] > 0) & ~promo
    df["flag_total_nol_diganti"] = nol
    df.loc[nol, "total_pembayaran"] = np.nan
    log(t, "total_pembayaran", nol.sum(), "total = 0 padahal tarif > 0 -> NaN, lalu diisi dari tarif x jumlah + home service")

    # nilai turunan & rekonsiliasi pembayaran
    # TIDAK ada pengisian asumsi: home service / jumlah layanan kosong tetap NaN
    df["total_seharusnya"] = df["tarif_layanan"] * df["jumlah_layanan"] + df["biaya_home_service"]
    fill = df["total_pembayaran"].isna() & df["total_seharusnya"].notna()
    df.loc[fill, "total_pembayaran"] = df.loc[fill, "total_seharusnya"]
    log(t, "total_pembayaran", fill.sum(), "missing diisi tarif x jumlah + home service (hanya jika semua komponen diketahui)")
    df["flag_total_beda_hitungan"] = (df["total_pembayaran"] - df["total_seharusnya"]).abs() > 1

    # rekonsiliasi pembayaran: nilai asli dipertahankan, hitungan disimpan terpisah sebagai pembanding
    df["sisa_hitung"] = df["total_pembayaran"] - df["jumlah_dibayar"]      # negatif = kelebihan bayar
    df["flag_kelebihan_bayar"] = df["sisa_hitung"] < 0
    ok_asli = df["sisa_asli"].notna() & (df["sisa_asli"] >= 0)
    df["sisa_pembayaran"] = df["sisa_asli"].where(ok_asli)
    fill = df["sisa_pembayaran"].isna() & df["sisa_hitung"].notna()
    df.loc[fill, "sisa_pembayaran"] = df.loc[fill, "sisa_hitung"].clip(lower=0)
    log(t, "sisa_pembayaran", fill.sum(), "kosong/negatif -> diisi total - dibayar (min 0); nilai sah dipertahankan")
    df["flag_sisa_beda_hitungan"] = ok_asli & df["sisa_hitung"].notna() & ((df["sisa_asli"] - df["sisa_hitung"]).abs() > 1)

    turun = pd.Series(np.where(df["jumlah_dibayar"].isna() | df["total_pembayaran"].isna(), None,
                               np.where(df["jumlah_dibayar"] >= df["total_pembayaran"], "Lunas",
                                        np.where(df["jumlah_dibayar"] == 0, "Belum dibayar", "Sebagian"))),
                      index=df.index)
    df["flag_status_tidak_konsisten"] = df["status_pembayaran"].notna() & turun.notna() & (df["status_pembayaran"] != turun)
    isi = df["status_pembayaran"].isna() & turun.notna()
    df.loc[isi, "status_pembayaran"] = turun[isi]
    log(t, "status_pembayaran", isi.sum(), "missing diisi dari jumlah_dibayar vs total")

    df["flag_rm_tidak_ditemukan"] = ~df["nomor_rm"].isin(rm["nomor_rm"])
    # urutan kronologis: transaksi sebelum kunjungan (bisa wajar: DP/pembayaran di muka)
    df["flag_tgl_transaksi_sebelum_kunjungan"] = df["tanggal_transaksi"] < df["tanggal_kunjungan"]
    df["bulan"] = df["tanggal_transaksi"].dt.to_period("M").astype(str).replace("NaT", np.nan)

    # ID transaksi semestinya unik, tetapi ID yang sama tidak otomatis berarti
    # barisnya duplikat. Tandai konflik untuk ditinjau dan hapus hanya baris identik.
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    # flag dihitung SETELAH dedup penuh, supaya hanya ID kembar dengan isi berbeda yang tertandai
    df["flag_id_transaksi_duplikat"] = df["id_transaksi"].notna() & df["id_transaksi"].duplicated(keep=False)
    log(t, "(baris)", before_dedup - len(df), "baris duplikat penuh dihapus; ID transaksi berulang ditandai untuk review")
    df["jumlah_layanan"] = df["jumlah_layanan"].astype("Int64")
    return df


def clean_bk(bk_raw, rm):
    t = "booking"
    df = bk_raw.copy()
    df.columns = [to_snake(c) for c in df.columns]
    # kolom 'no' = nomor urut baris di file sumber; diberi nama jelas dan dipertahankan untuk penelusuran
    df = df.rename(columns={"no": "no_sumber"})
    log(t, "no_sumber", len(df), "kolom 'no' diganti nama 'no_sumber' (nomor urut file mentah, untuk telusur)")
    n0 = len(df)
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, str)).any():
            df[c] = df[c].map(clean_str)
    apply_col(df, t, "nama", std_name, "trim, hapus gelar, Title Case")
    clean_cat_fuzzy(df, t, "alamat")
    apply_col(df, t, "kontak", parse_phone, "format 62xxxxxxxxxx; terpotong -> NaN")
    apply_col(df, t, "usia", lambda v: in_range(0, 100)(parse_number(v)), "ekstrak angka, rentang 0-100")
    clean_cat_fuzzy(df, t, "jenis_layanan", min_major=5, cutoff=0.9)
    apply_col(df, t, "tanggal_booking", parse_date, "parse aneka format tanggal")
    bad = (df["tanggal_booking"] > TODAY + pd.Timedelta(days=365)) | (df["tanggal_booking"] < MIN_DATE)
    df.loc[bad, "tanggal_booking"] = pd.NaT
    apply_col(df, t, "jam_booking", parse_time, "aneka format jam -> HH:MM, jam operasional 07-21")
    df["usia"] = df["usia"].round().astype("Int64")

    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log(t, "(baris)", before_dedup - len(df), "baris duplikat penuh dihapus; booking dengan atribut sama dipertahankan untuk review")
    df["kontak"] = df["kontak"].astype("string")  # nomor telepon = teks, bukan angka
    if not df["no_sumber"].is_unique:
        print("PERINGATAN: no_sumber tidak unik setelah dedup -> cek baris booking kembar")
    df["pasien_ada_di_rm"] = df["nama"].str.lower().isin(rm["nama_lengkap"].str.lower()) | \
        df["kontak"].isin(rm["no_hp"].dropna())
    df["bulan"] = df["tanggal_booking"].dt.to_period("M").astype(str).replace("NaT", np.nan)
    return df


# %% ============================ 5. VALIDASI SETELAH CLEANING ============================
def validate(raw, clean):
    print("\n" + "=" * 20 + " VALIDASI SESUDAH CLEANING " + "=" * 20)
    rows = []
    for k, c in clean.items():
        r = raw[k]
        rows.append({"tabel": SHEETS[k], "baris_sebelum": len(r), "baris_sesudah": len(c),
                     "missing_sebelum": int(r.isna().sum().sum()), "missing_sesudah": int(c.isna().sum().sum()),
                     "duplikat_sesudah": int(c.duplicated().sum())})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))

    # penjelasan kenaikan/penurunan missing per kolom (nama kolom mentah di-snake_case)
    rows = []
    for k, c in clean.items():
        r = raw[k].copy()
        r.columns = [to_snake(x) for x in r.columns]
        if "tekanan_darah" in r.columns:
            r["sistol"] = r["tekanan_darah"].map(lambda v: clean_str(v))
            r["diastol"] = r["sistol"]
        for col in c.columns:
            sebelum = int(r[col].map(clean_str).isna().sum()) if col in r.columns else np.nan
            rows.append({"tabel": SHEETS[k], "kolom": col, "kolom_baru": col not in r.columns,
                         "missing_sebelum(placeholder dihitung)": sebelum,
                         "missing_sesudah": int(c[col].isna().sum())})
    mis = pd.DataFrame(rows)
    mis["selisih"] = mis["missing_sesudah"] - mis["missing_sebelum(placeholder dihitung)"]
    mis = mis.sort_values("selisih", ascending=False)
    print("\nPenyebab perubahan missing (nilai tidak valid -> NaN, kolom turunan baru, baris duplikat dibuang):")
    print(mis.head(12).to_string(index=False))
    print("  Catatan: 'missing_sebelum' sudah menghitung placeholder ('-', '?') sebagai kosong; "
          "selisih positif = nilai tidak valid yang dijadikan NaN.")
    mis.to_csv(OUT_DIR / "assessment_missing_per_kolom.csv", index=False) if OUT_DIR else None

    flags = []
    for k, c in clean.items():
        for f in [x for x in c.columns if x.startswith("flag_")]:
            flags.append({"tabel": SHEETS[k], "flag": f, "jumlah_baris": int(c[f].fillna(False).sum())})
    flags = pd.DataFrame(flags)
    print("\nBaris yang ditandai (flag) untuk ditinjau manual:")
    print(flags.to_string(index=False))
    return res, flags


# %% ============================ 6. EDA ============================
def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def bar(series, title, path, horizontal=True, top=12, xlabel=""):
    s = series.sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    (ax.barh(s.index[::-1].astype(str), s.values[::-1]) if horizontal
     else ax.bar(s.index.astype(str), s.values))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    if not horizontal:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    savefig(fig, path)


def hist(s, title, path, bins=20):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(s.dropna().astype(float), bins=bins)
    ax.set_title(title)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    savefig(fig, path)


def eda(rm, trx, bk, out):
    print("\n" + "=" * 20 + " EDA " + "=" * 20)
    fd = out / "eda"
    fd.mkdir(parents=True, exist_ok=True)

    # --- statistik deskriptif
    num_rm = ["umur", "tingkat_nyeri", "nadi", "suhu", "sistol", "diastol", "jumlah_jarum", "durasi_terapi",
              "tarif_layanan", "biaya_home_service"]
    desc_num = rm[num_rm].astype(float).describe().T
    desc_num["skew"] = rm[num_rm].astype(float).skew()
    desc_num["outlier_iqr"] = [int(((x < x.quantile(.25) - 1.5 * (x.quantile(.75) - x.quantile(.25))) |
                                    (x > x.quantile(.75) + 1.5 * (x.quantile(.75) - x.quantile(.25)))).sum())
                               for x in (rm[c].astype(float).dropna() for c in num_rm)]
    print("\nStatistik numerik rekam medis:\n", desc_num.round(2).to_string())
    desc_num.round(2).to_csv(fd / "statistik_numerik_rm.csv")
    desc_trx = trx[["jumlah_layanan", "tarif_layanan", "biaya_home_service", "total_pembayaran",
                    "jumlah_dibayar", "sisa_pembayaran"]].astype(float).describe().T.round(2)
    print("\nStatistik numerik transaksi:\n", desc_trx.to_string())
    desc_trx.to_csv(fd / "statistik_numerik_transaksi.csv")

    cat_cols = ["jenis_kelamin", "pekerjaan", "keluhan_utama", "jenis_terapi", "nama_layanan", "nama_terapis"]
    cats = pd.concat({c: rm[c].value_counts(dropna=False).head(15) for c in cat_cols}, names=["kolom", "nilai"])
    cats.to_csv(fd / "frekuensi_kategori_rm.csv", header=["jumlah"])

    # --- rekam medis
    hist(rm["umur"], "Distribusi umur pasien", fd / "rm_umur.png")
    hist(rm["tingkat_nyeri"], "Distribusi tingkat nyeri (0-10)", fd / "rm_nyeri.png", bins=11)
    bar(rm["jenis_kelamin"].value_counts(), "Jenis kelamin pasien", fd / "rm_gender.png")
    bar(rm["keluhan_utama"].value_counts(), "10 keluhan utama terbanyak", fd / "rm_keluhan.png", top=10)
    bar(rm["jenis_terapi"].value_counts(), "Jenis terapi", fd / "rm_jenis_terapi.png")
    bar(rm["pekerjaan"].value_counts(), "Pekerjaan pasien", fd / "rm_pekerjaan.png", top=10)
    bar(rm["alamat"].value_counts(), "Asal wilayah pasien (top 10)", fd / "rm_alamat.png", top=10)
    bar(rm["kelompok_umur"].value_counts(), "Kelompok umur", fd / "rm_kelompok_umur.png")

    top_k = rm["keluhan_utama"].value_counts().head(8).index
    fig, ax = plt.subplots(figsize=(9, 5))
    data = [rm.loc[rm.keluhan_utama == k, "tingkat_nyeri"].dropna().astype(float) for k in top_k]
    ax.boxplot(data, vert=False)
    ax.set_yticklabels([str(k)[:30] for k in top_k])
    ax.set_title("Tingkat nyeri per keluhan utama (8 terbanyak)")
    savefig(fig, fd / "rm_nyeri_per_keluhan.png")

    kunj = rm.groupby(rm["tanggal_kunjungan_pertama"].dt.to_period("M")).size()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(kunj.index.astype(str), kunj.values, marker="o")
    ax.set_title("Pasien baru per bulan (kunjungan pertama)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    savefig(fig, fd / "rm_kunjungan_per_bulan.png")

    corr = rm[num_rm].astype(float).corr()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    ax.set_title("Korelasi variabel numerik rekam medis")
    savefig(fig, fd / "rm_korelasi.png")
    corr.round(2).to_csv(fd / "korelasi_rm.csv")

    # --- transaksi
    rev_bulan = trx.groupby("bulan")["total_pembayaran"].sum().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(rev_bulan.index.astype(str), rev_bulan.values / 1e6)
    ax.set_title("Total tagihan per bulan (juta Rp)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    savefig(fig, fd / "trx_pendapatan_bulanan.png")
    bar(trx.groupby("nama_layanan")["total_pembayaran"].sum() / 1e6, "Tagihan per layanan (juta Rp, top 10)",
        fd / "trx_per_layanan.png", top=10)
    bar(trx["metode_pembayaran"].value_counts(), "Metode pembayaran", fd / "trx_metode.png")
    bar(trx["status_pembayaran"].value_counts(), "Status pembayaran", fd / "trx_status.png")
    bar(trx.groupby("nama_terapis")["total_pembayaran"].sum() / 1e6, "Tagihan per terapis (juta Rp)",
        fd / "trx_per_terapis.png")

    ringkas = {
        "total_tagihan": trx["total_pembayaran"].sum(),
        "total_dibayar": trx["jumlah_dibayar"].sum(),
        "total_piutang(sisa)": trx["sisa_pembayaran"].sum(),
        "rata2_tagihan_per_transaksi": trx["total_pembayaran"].mean(),
        "jumlah_transaksi": len(trx),
        "jumlah_pasien_unik": trx["nomor_rm"].nunique(),
    }
    ringkas = pd.Series(ringkas).round(0)
    print("\nRingkasan keuangan:\n", ringkas.to_string())
    ringkas.to_csv(fd / "ringkasan_keuangan.csv", header=["nilai"])

    visit = trx.groupby("nomor_rm").size()
    hist(visit, "Jumlah transaksi per pasien (repeat visit)", fd / "trx_repeat_visit.png", bins=15)
    print(f"\nPasien repeat (>1 transaksi): {(visit > 1).mean():.1%}; rata-rata {visit.mean():.2f} transaksi/pasien")

    m = trx.merge(rm[["nomor_rm", "jenis_kelamin", "kelompok_umur"]], on="nomor_rm", how="left")
    pivot = m.pivot_table(index="kelompok_umur", columns="jenis_kelamin", values="total_pembayaran",
                          aggfunc="sum", observed=False)
    pivot.to_csv(fd / "tagihan_umur_gender.csv")
    pay = pd.crosstab(trx["nama_layanan"], trx["status_pembayaran"])
    pay.to_csv(fd / "layanan_x_status_bayar.csv")

    # --- booking
    bar(bk["jenis_layanan"].value_counts(), "Layanan paling banyak dibooking", fd / "bk_layanan.png", top=10)
    jam = bk["jam_booking"].dropna().str[:2].astype(int).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(jam.index.astype(str), jam.values)
    ax.set_title("Booking per jam")
    ax.set_xlabel("jam")
    savefig(fig, fd / "bk_jam.png")
    hari = bk["tanggal_booking"].dt.day_name().value_counts()
    bar(hari, "Booking per hari", fd / "bk_hari.png", horizontal=False)
    bk_bulan = bk.groupby("bulan").size().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(bk_bulan.index.astype(str), bk_bulan.values, marker="o")
    ax.set_title("Booking per bulan")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    savefig(fig, fd / "bk_per_bulan.png")

    # --- insight cepat
    print("\nInsight singkat:")
    print("  - Keluhan utama terbanyak :", rm["keluhan_utama"].mode().iloc[0])
    print("  - Layanan dengan tagihan tertinggi:", trx.groupby("nama_layanan")["total_pembayaran"].sum().idxmax())
    print("  - Rata-rata nyeri:", round(rm["tingkat_nyeri"].astype(float).mean(), 2))
    print(f"  - Grafik & tabel EDA tersimpan di: {fd}")


# %% ============================ 7. EXPORT ============================
def export(out, raw_prof, raw_issues, clean, log_df, val, flags):
    cdir = out / "clean"
    cdir.mkdir(parents=True, exist_ok=True)
    names = {"rm": "rekam_medis_bersih", "trx": "transaksi_bersih", "bk": "booking_bersih"}
    for k, df in clean.items():
        df.to_csv(cdir / f"{names[k]}.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out / "data_bersih_akupuntur.xlsx", engine="openpyxl") as xw:
        for k, df in clean.items():
            df.to_excel(xw, sheet_name=names[k][:31], index=False)
        log_df.to_excel(xw, sheet_name="log_cleaning", index=False)
        # kolom nomor telepon: paksa format Text agar Excel tidak mengubahnya jadi angka/scientific
        for k, col in [("rm", "no_hp"), ("bk", "kontak")]:
            ws = xw.sheets[names[k][:31]]
            idx = list(clean[k].columns).index(col) + 1
            for row in ws.iter_rows(min_row=2, min_col=idx, max_col=idx):
                row[0].number_format = "@"
    adir = out / "assessment"
    adir.mkdir(parents=True, exist_ok=True)
    raw_prof.to_csv(adir / "profil_kolom_mentah.csv", index=False)
    raw_issues.to_csv(adir / "temuan_masalah_mentah.csv", index=False)
    val.to_csv(adir / "validasi_sebelum_sesudah.csv", index=False)
    flags.to_csv(adir / "flag_untuk_review.csv", index=False)
    log_df.to_csv(adir / "log_cleaning.csv", index=False)
    print(f"\nHasil bersih tersimpan di: {cdir} dan {out / 'data_bersih_akupuntur.xlsx'}")


# %% ============================ 8. MAIN ============================
def main():
    ap = argparse.ArgumentParser(description="Data wrangling dataset akupuntur")
    ap.add_argument("--input", default=DEFAULT_INPUT, help="path file .xlsx")
    ap.add_argument("--out", default="output", help="folder output")
    ap.add_argument("--keep-rm-duplicates", action="store_true",
                    help="JANGAN hapus nomor_rm kembar di rekam medis (default: dihapus, simpan baris paling lengkap)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    global OUT_DIR
    OUT_DIR = out / "assessment"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = gather(a.input)                                  # 1. gathering
    raw_prof, raw_issues = assess_raw(raw)                 # 2. assessing

    rm = clean_rm(raw["rm"], dedup_rm=not a.keep_rm_duplicates)                               # 3. cleaning
    trx = clean_trx(raw["trx"], rm)
    bk = clean_bk(raw["bk"], rm)
    clean = {"rm": rm, "trx": trx, "bk": bk}

    log_df = pd.DataFrame(CLEAN_LOG)
    log_df = log_df[log_df.sel_berubah > 0].reset_index(drop=True)
    print("\nLog cleaning (hanya yang mengubah data):")
    print(log_df.to_string(index=False))

    val, flags = validate(raw, clean)                      # 4. validasi
    eda(rm, trx, bk, out)                                  # 5. EDA
    export(out, raw_prof, raw_issues, clean, log_df, val, flags)  # 6. export


if __name__ == "__main__":
    main()