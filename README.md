# Sistem Penentuan Kinerja Karyawan Berbasis Logika Fuzzy

Proyek Modul 3 Praktikum 11–16, menggunakan metode Mamdani.

## Menjalankan
1. Python 3.9+
2. `python -m venv .venv`
3. Windows: `.venv\Scripts\activate`; Linux/macOS: `source .venv/bin/activate`
4. `pip install -r requirements.txt`
5. `python -m streamlit run app/streamlit_app.py`
6. `pytest tests -q`

## Model
Produktivitas dan kedisiplinan masing-masing 0–100, set fuzzy rendah/sedang/tinggi. Output 0–100, Kurang/Cukup/Baik/Sangat Baik. Sembilan aturan, MIN, MAX, centroid diskret.

## Dataset
10 karyawan dengan nama, divisi, produktivitas, kedisiplinan, dan tanggal. Data aplikasi dimuat dari `data/dataset_karyawan.csv`; `nilai_referensi_simulasi` adalah benchmark buatan, bukan data kinerja nyata.

## Riwayat Penilaian
Setiap penilaian pada aplikasi disimpan secara lokal di `outputs/riwayat_penilaian.sqlite3`. Penilaian ulang untuk karyawan dan bulan yang sama tetap disimpan sebagai catatan terpisah. Database ini tidak masuk ke Git.

## Catatan
Parameter/rule asumsi akademik; gunakan KPI yang disetujui, data yang sah, dan review manusia untuk konteks nyata. File Modul 3 praktikum tidak berhasil diakses langsung; dokumentasi mengikuti topik yang tercantum pada README repositori.
