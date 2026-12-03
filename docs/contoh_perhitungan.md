# Contoh perhitungan manual
Input: Produktivitas 60, Kedisiplinan 75.

Produktivitas 60: μSedang=(70−60)/(70−50)=0.50; μTinggi=(60−50)/(70−50)=0.50; μRendah=0.
Kedisiplinan 75: μTinggi=1 dan label lainnya 0.

Aturan aktif: Sedang AND Tinggi → Baik, α=min(0.50,1)=0.50. Tinggi AND Tinggi → Sangat Baik, α=min(0.50,1)=0.50. Kurva output dipotong pada α, agregasi MAX, centroid diskret.

Nilai akhir engine = 82.06 (Sangat Baik).
