import numpy as np

# ==========================================================
# 1. FUNGSI KEANGGOTAAN
# ==========================================================
def trapesium(x, a, b, c, d):
    """Fungsi keanggotaan trapesium [a, b, c, d]"""
    x_in = np.asarray(x, dtype=float)
    x_arr = np.atleast_1d(x_in)
    y = np.zeros_like(x_arr)
    if b > a:
        m = (x_arr > a) & (x_arr < b)
        y[m] = (x_arr[m] - a) / (b - a)
    y[(x_arr >= b) & (x_arr <= c)] = 1.0
    if d > c:
        m = (x_arr > c) & (x_arr < d)
        y[m] = (d - x_arr[m]) / (d - c)
    return float(y[0]) if x_in.ndim == 0 else y

def segitiga(x, a, b, c):
    """Fungsi keanggotaan segitiga [a, b, c]"""
    x_in = np.asarray(x, dtype=float)
    x_arr = np.atleast_1d(x_in)
    y = np.zeros_like(x_arr)
    m1 = (x_arr > a) & (x_arr <= b)
    if b > a:
        y[m1] = (x_arr[m1] - a) / (b - a)
    m2 = (x_arr > b) & (x_arr < c)
    if c > b:
        y[m2] = (c - x_arr[m2]) / (c - b)
    return float(y[0]) if x_in.ndim == 0 else y

# Alias untuk backward compatibility
trapmf = lambda x, abcd: trapesium(x, abcd[0], abcd[1], abcd[2], abcd[3])
trimf  = lambda x, abc: segitiga(x, abc[0], abc[1], abc[2])

# ==========================================================
# 2. MODEL VARIABEL FUZZY (Sesuai Laporan Modul 2)
# ==========================================================
MF_INPUT = {
    "Rendah": lambda x: trapesium(x, 0, 0, 30, 50),
    "Sedang": lambda x: segitiga(x, 30, 50, 70),
    "Tinggi": lambda x: trapesium(x, 50, 70, 100, 100),
}

MF_OUTPUT = {
    "Buruk": lambda x: trapesium(x, 0, 0, 20, 40),
    "Cukup": lambda x: segitiga(x, 20, 40, 60),
    "Baik": lambda x: segitiga(x, 40, 60, 80),
    "Sangat Baik": lambda x: trapesium(x, 60, 80, 100, 100),
}

OUT_X = np.linspace(0, 100, 1001)
SEMESTA_OUT = OUT_X
OUT_MF = {lbl: f(OUT_X) for lbl, f in MF_OUTPUT.items()}

# 9 Aturan Lengkap (Matriks 3 x 3)
RULES = [
    ("Rendah", "Rendah", "Buruk"),
    ("Rendah", "Sedang", "Cukup"),
    ("Rendah", "Tinggi", "Cukup"),
    ("Sedang", "Rendah", "Cukup"),
    ("Sedang", "Sedang", "Baik"),
    ("Sedang", "Tinggi", "Baik"),
    ("Tinggi", "Rendah", "Cukup"),
    ("Tinggi", "Sedang", "Baik"),
    ("Tinggi", "Tinggi", "Sangat Baik"),
]

RULE_BASE = [(f"R{i+1}", p, d, k) for i, (p, d, k) in enumerate(RULES)]

# ==========================================================
# 3. FUZZIFIKASI & EVALUASI MAMDANI
# ==========================================================
def fuzzify(v):
    val = float(v)
    return {lbl: float(f(val)) for lbl, f in MF_INPUT.items()}

def kategori(score):
    if score < 40:
        return "Buruk"
    if score < 60:
        return "Cukup"
    if score < 80:
        return "Baik"
    return "Sangat Baik"

def evaluate(productivity, discipline):
    p = float(productivity)
    d = float(discipline)
    if not (0 <= p <= 100 and 0 <= d <= 100):
        raise ValueError("Input harus berada pada rentang 0–100.")
    
    mp = fuzzify(p)
    md = fuzzify(d)
    agg = np.zeros_like(OUT_X)
    active = []
    
    for rid, lp, ld, out in RULE_BASE:
        alpha = min(mp[lp], md[ld])
        if alpha > 0:
            agg = np.fmax(agg, np.fmin(alpha, OUT_MF[out]))
            active.append({
                "Rule": rid,
                "Produktivitas": lp,
                "Kedisiplinan": ld,
                "Output": out,
                "Alpha": round(alpha, 4)
            })
            
    total_area = float(np.sum(agg))
    if total_area > 0:
        score = float(np.sum(OUT_X * agg) / total_area)
    else:
        score = 0.0
        
    lbl = kategori(score)
    return {
        "score": round(score, 2),
        "label": lbl,
        "membership_productivity": mp,
        "membership_discipline": md,
        "active_rules": active,
        "output_x": OUT_X,
        "aggregated": agg,
    }

# ==========================================================
# 4. METODE DEFUZZIFIKASI (Praktikum 8)
# ==========================================================
def defuzz_5_methods(agg):
    total = np.sum(agg)
    if total == 0:
        return {m: 0.0 for m in ["centroid", "bisector", "mom", "som", "lom"]}
    
    # 1. Centroid
    c = float(np.sum(OUT_X * agg) / total)
    
    # 2. Bisector
    cum = np.cumsum(agg)
    b = float(OUT_X[np.searchsorted(cum, cum[-1] / 2.0)])
    
    # 3. MOM, SOM, LOM
    mu_max = np.max(agg)
    peak = OUT_X[np.isclose(agg, mu_max)]
    mom = float(np.mean(peak))
    som = float(np.min(peak))
    lom = float(np.max(peak))
    
    return {"centroid": c, "bisector": b, "mom": mom, "som": som, "lom": lom}

# ==========================================================
# 5. METODE SUGENO & TSUKAMOTO (Praktikum 9)
# ==========================================================
KONSTANTA_SUGENO0 = {"Buruk": 10.0, "Cukup": 40.0, "Baik": 60.0, "Sangat Baik": 90.0}
KOEF_SUGENO1 = {
    "Buruk": (0.4, 0.4, -5.0),
    "Cukup": (0.4, 0.4, 5.0),
    "Baik": (0.4, 0.4, 15.0),
    "Sangat Baik": (0.4, 0.4, 25.0)
}
FUNGSI_TSUKAMOTO = {
    "Buruk": lambda al: 40.0 - al * 20.0,
    "Cukup": lambda al: 20.0 + al * 20.0,
    "Baik": lambda al: 40.0 + al * 20.0,
    "Sangat Baik": lambda al: 60.0 + al * 20.0,
}

def compare_all_methods(p, d):
    mp = fuzzify(p)
    md = fuzzify(d)
    alphas = [min(mp[lp], md[ld]) for _, lp, ld, _ in RULE_BASE]
    
    # Mamdani
    mamdani_res = evaluate(p, d)
    m_score = mamdani_res["score"]
    
    # Sugeno Orde 0
    total_a = sum(alphas)
    if total_a > 0:
        s0_vals = [KONSTANTA_SUGENO0[k] for _, _, _, k in RULE_BASE]
        s0 = sum(a * z for a, z in zip(alphas, s0_vals)) / total_a
        
        s1_vals = [min(100.0, max(0.0, KOEF_SUGENO1[k][0]*p + KOEF_SUGENO1[k][1]*d + KOEF_SUGENO1[k][2])) for _, _, _, k in RULE_BASE]
        s1 = sum(a * z for a, z in zip(alphas, s1_vals)) / total_a
        
        ts_vals = [FUNGSI_TSUKAMOTO[k](a) for a, (_, _, _, k) in zip(alphas, RULE_BASE)]
        ts = sum(a * z for a, z in zip(alphas, ts_vals)) / total_a
    else:
        s0, s1, ts = 0.0, 0.0, 0.0
        
    return {
        "Mamdani": round(m_score, 2),
        "Sugeno0": round(s0, 2),
        "Sugeno1": round(s1, 2),
        "Tsukamoto": round(ts, 2),
    }
