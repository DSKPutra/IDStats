"""Generator soal cerita acak (Bahasa Indonesia) per varian metode.

Setiap templat menghasilkan soal yang *layak* (feasible, seimbang, angka bulat yang wajar) dan ditulis dengan pola
yang dikenali penerjemah ``story_rules`` — tes memastikan soal → terjemahan → solver selalu berhasil.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from app.core.errors import SolverError

Gen = Callable[[random.Random], str]


def rp(v: float) -> str:
    return "Rp" + f"{int(round(v)):,}".replace(",", ".")


def num(v: float) -> str:
    """Angka format Indonesia: ribuan bertitik, desimal berkoma."""
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v)):,}".replace(",", ".")
    return f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def listing(items: list[str]) -> str:
    return (
        items[0] if len(items) == 1 else ", ".join(items[:-1]) + (", dan " if len(items) > 2 else " dan ") + items[-1]
    )


WORD = {2: "dua", 3: "tiga", 4: "empat", 5: "lima"}

# ---------------------------------------------------------------- program linear

LP_THEMES = [
    (
        "Sebuah perusahaan mebel",
        ["meja", "kursi", "lemari"],
        [("perakitan", "jam"), ("pengecatan", "jam"), ("kayu", "m")],
    ),
    ("Sebuah konveksi", ["kemeja", "celana", "jaket"], [("kain", "m"), ("jahit", "jam"), ("obras", "jam")]),
    ("Sebuah toko roti", ["bolu", "donat", "brownies"], [("tepung", "kg"), ("gula", "kg"), ("oven", "jam")]),
    (
        "Sebuah pabrik sepatu",
        ["sepatu", "sandal", "sepatu boot"],
        [("kulit", "m"), ("pemotongan", "jam"), ("penjahitan", "jam")],
    ),
    (
        "Sebuah industri kerajinan",
        ["vas", "piring", "mangkuk"],
        [("tanah liat", "kg"), ("pembakaran", "jam"), ("pewarnaan", "jam")],
    ),
]
DIET_NUTRIENTS = ["protein", "kalsium", "zat besi", "vitamin", "serat"]


def _product_mix(
    r: random.Random, n_prod: int, n_res: int, integer: bool = False, extra: str = "", bound: bool = False
) -> str:
    who, prods, res = r.choice(LP_THEMES)
    prods = prods[:n_prod]
    res = r.sample(res, n_res)
    coef = [[r.randint(1, 6) for _ in res] for _ in prods]
    # kapasitas cukup besar agar setiap produk bisa dibuat beberapa unit
    caps = [r.randint(6, 14) * max(coef[p][j] for p in range(n_prod)) * n_prod for j in range(n_res)]
    profit = [r.randint(2, 12) * 5000 for _ in prods]
    parts = [f"{who} memproduksi {WORD[n_prod]} jenis produk, yaitu {listing(prods)}."]
    for p, name in enumerate(prods):
        uses = [f"{coef[p][j]} {u} {rname}" for j, (rname, u) in enumerate(res)]
        parts.append(f"Setiap {name} memerlukan {listing(uses)}.")
    period = r.choice(["per minggu", "per hari", "per bulan"])
    for j, (rname, u) in enumerate(res):
        parts.append(f"{rname.capitalize()} tersedia {num(caps[j])} {u} {period}.")
    parts.append(f"Keuntungan per unit {listing([f'{name} {rp(profit[p])}' for p, name in enumerate(prods)])}.")
    if bound:
        p = r.randrange(n_prod)
        parts.append(f"Permintaan {prods[p]} paling banyak {r.randint(5, 20)} unit.")
    if integer:
        parts.append("Jumlah produksi harus bilangan bulat.")
    parts.append("Tentukan jumlah produksi setiap produk agar keuntungan maksimum." + (f" {extra}" if extra else ""))
    return " ".join(parts)


def _diet(r: random.Random, n_food: int = 2, extra: str = "") -> str:
    labels = ["A", "B", "C"][:n_food]
    nutr = r.sample(DIET_NUTRIENTS, 2)
    content = [[r.randint(1, 6) for _ in nutr] for _ in labels]
    need = [r.randint(4, 10) * max(content[f][k] for f in range(n_food)) for k in range(len(nutr))]
    price = [r.randint(2, 9) * 1000 for _ in labels]
    parts = [
        f"Seorang ahli gizi mencampur {WORD[n_food]} jenis makanan, yaitu {listing([f'makanan {x}' for x in labels])}."
    ]
    for f, x in enumerate(labels):
        parts.append(
            f"Setiap porsi makanan {x} mengandung {listing([f'{content[f][k]} unit {n}' for k, n in enumerate(nutr)])}."
        )
    for k, n in enumerate(nutr):
        parts.append(f"Kebutuhan minimal {n} {need[k]} unit.")
    parts.append(f"Harga {listing([f'makanan {x} {rp(price[f])} per porsi' for f, x in enumerate(labels)])}.")
    parts.append("Tentukan campuran makanan dengan biaya minimum." + (f" {extra}" if extra else ""))
    return " ".join(parts)


# ---------------------------------------------------------------- transportasi & penugasan


def _transport(r: random.Random) -> str:
    m, n = r.choice([(2, 3), (3, 3), (3, 4)])
    supply = [r.randint(3, 12) * 10 for _ in range(m)]
    total = sum(supply)
    cuts = sorted(r.sample(range(1, total // 10), n - 1))
    demand = [b - a for a, b in zip([0, *cuts], [*cuts, total // 10], strict=True)]
    demand = [d * 10 for d in demand]
    cost = [[r.randint(2, 20) for _ in range(n)] for _ in range(m)]
    head = "Gudang\t" + "\t".join(f"T{j + 1}" for j in range(n)) + "\tKapasitas"
    rows = [f"G{i + 1}\t" + "\t".join(str(c) for c in cost[i]) + f"\t{supply[i]}" for i in range(m)]
    method = r.choice(["metode VAM", "metode biaya terkecil (least cost)", "metode pojok barat laut (NWC)"])
    return (
        f"Sebuah distributor mengirim barang dari {WORD[m]} gudang ke {WORD[n]} toko. Biaya angkut per unit (ribu rupiah), "
        f"kapasitas gudang, dan permintaan toko:\n{head}\n"
        + "\n".join(rows)
        + "\nPermintaan\t"
        + "\t".join(str(d) for d in demand)
        + f"\nTentukan rencana pengiriman dengan biaya minimum menggunakan {method} lalu uji optimalitasnya."
    )


def _assignment(r: random.Random) -> str:
    n = r.choice([3, 4])
    people = r.sample(["Andi", "Budi", "Citra", "Dewi", "Eko", "Fajar"], n)
    jobs = [f"J{j + 1}" for j in range(n)]
    t = [[r.randint(5, 20) for _ in range(n)] for _ in range(n)]
    return (
        f"Sebuah bengkel akan menugaskan {WORD[n]} mekanik pada {WORD[n]} pekerjaan; setiap mekanik hanya mengerjakan satu "
        f"pekerjaan. Waktu pengerjaan (jam):\nMekanik\t"
        + "\t".join(jobs)
        + "\n"
        + "\n".join(f"{p}\t" + "\t".join(str(x) for x in t[i]) for i, p in enumerate(people))
        + "\nTentukan penugasan dengan total waktu minimum."
    )


# ---------------------------------------------------------------- antrian & persediaan

QUEUE_PLACES = [
    ("Nasabah", "sebuah bank", "teller", "orang"),
    ("Pelanggan", "sebuah minimarket", "kasir", "orang"),
    ("Mobil", "sebuah tempat cuci mobil", "tempat cuci", "mobil"),
    ("Pasien", "sebuah klinik", "dokter", "orang"),
    ("Kendaraan", "sebuah SPBU", "pompa bensin", "kendaraan"),
]


def _mms(r: random.Random) -> str:
    who, where, server, unit = r.choice(QUEUE_PLACES)
    s = r.choice([1, 1, 2, 3])
    svc_min = r.choice([2, 3, 4, 5, 6, 10, 12, 15])
    mu = 60 // svc_min
    lam = r.randint(max(1, int(0.4 * s * mu)), max(2, int(0.85 * s * mu)))
    serv = f"Seorang {server}" if s == 1 else f"Terdapat {WORD[s]} {server}; setiap {server}"
    if r.random() < 0.5:
        svc = f"{serv} dapat melayani rata-rata {mu} {unit} per jam."
    else:
        svc = f"{serv} membutuhkan waktu pelayanan rata-rata {svc_min} menit per {unit}."
    return (
        f"{who} datang ke {where} rata-rata {lam} {unit} per jam (Poisson). {svc} Waktu pelayanan berdistribusi eksponensial. "
        "Hitunglah tingkat kesibukan, rata-rata panjang antrian, dan waktu tunggu."
    )


INV_ITEMS = [
    ("toko bangunan", "semen", "sak"),
    ("apotek", "masker", "kotak"),
    ("restoran", "beras", "karung"),
    ("bengkel", "oli", "botol"),
]


def _eoq(r: random.Random) -> str:
    where, item, unit = r.choice(INV_ITEMS)
    d = r.randint(12, 120) * 100
    k = r.randint(5, 50) * 10000
    price = r.randint(2, 30) * 5000
    if r.random() < 0.5:
        pct = r.choice([10, 15, 20, 25, 30])
        hold = f"biaya simpan {pct}% dari harga per unit per tahun"
    else:
        hold = f"biaya simpan {rp(price * r.choice([0.1, 0.2]))} per {unit} per tahun"
    return (
        f"Sebuah {where} menjual {item}. Permintaan tahunan {num(d)} {unit}. Biaya pemesanan {rp(k)} setiap kali pesan, "
        f"harga per unit {rp(price)}, dan {hold}. Hitunglah jumlah pesanan ekonomis (EOQ), frekuensi pemesanan, dan biaya total."
    )


# ---------------------------------------------------------------- statistik


def _data(r: random.Random, n: int, mean: float, sd: float, nd: int = 0) -> list[float]:
    return [round(r.gauss(mean, sd), nd) if nd else round(r.gauss(mean, sd)) for _ in range(n)]


def _fmt_list(xs: list[float]) -> str:
    return ", ".join(num(x) for x in xs)


def _t_one(r: random.Random) -> str:
    item, unit, mu0, sd = r.choice(
        [("kemasan kopi", "gram", 250, 4), ("botol air mineral", "ml", 600, 6), ("karung beras", "kg", 25, 0.4)]
    )
    n = r.randint(8, 14)
    shift = r.choice([-1.5, -0.8, 0, 0.8, 1.5]) * sd
    data = _data(r, n, mu0 + shift, sd, 1 if sd < 1 else 0)
    alt, q = r.choice([("less", "kurang dari"), ("two", "berbeda dari"), ("greater", "lebih dari")])
    a = r.choice([1, 5, 10])
    return (
        f"Sebuah produsen mengklaim rata-rata isi {item} adalah {num(mu0)} {unit}. Diambil sampel {n} {item} dengan isi: "
        f"{_fmt_list(data)}. Dengan taraf nyata {a}%, apakah rata-rata isi {q} {num(mu0)} {unit}?"
    )


def _z(r: random.Random) -> str:
    mu0 = r.randint(8, 15) * 100
    sigma = r.randint(5, 12) * 10
    n = r.choice([36, 40, 49, 64, 100])
    xbar = mu0 + r.choice([-1, 1]) * r.randint(1, 4) * 10
    q = "kurang dari" if xbar < mu0 else "lebih dari"
    return (
        f"Sebuah perusahaan lampu mengklaim rata-rata umur lampu {num(mu0)} jam dengan simpangan baku populasi {sigma} jam. "
        f"Sampel {n} lampu menghasilkan rata-rata {num(xbar)} jam. Dengan taraf nyata 5%, apakah rata-rata umur lampu {q} {num(mu0)} jam?"
    )


def _paired(r: random.Random) -> str:
    n = r.randint(6, 10)
    before = _data(r, n, 65, 8)
    after = [b + r.randint(-2, 9) for b in before]
    return (
        f"Nilai {n} siswa sebelum mengikuti bimbingan belajar: {_fmt_list(before)} dan sesudah bimbingan: {_fmt_list(after)}. "
        f"Dengan α = 0,05, ujilah apakah bimbingan belajar meningkatkan nilai siswa."
    )


def _independent(r: random.Random) -> str:
    n1, n2 = r.randint(6, 10), r.randint(6, 10)
    a, b = _data(r, n1, 70, 6), _data(r, n2, 70 + r.choice([-6, 0, 6]), 6)
    return (
        f"Dua kelompok mahasiswa diajar dengan metode berbeda. Nilai kelompok A: {_fmt_list(a)}. Nilai kelompok B: {_fmt_list(b)}. "
        "Dengan taraf nyata 5%, apakah terdapat perbedaan rata-rata nilai kedua kelompok independen tersebut?"
    )


def _proportion(r: random.Random) -> str:
    n = r.choice([200, 250, 300, 400, 500])
    p0 = r.choice([3, 5, 8, 10])
    x = int(n * (p0 + r.choice([-2, 0, 2, 3])) / 100)
    return (
        f"Dari {n} produk yang diperiksa, {x} di antaranya cacat. Perusahaan mengklaim persentase produk cacat tidak lebih "
        f"dari {p0}%. Dengan taraf nyata 5%, ujilah apakah persentase cacat lebih dari {p0}%."
    )


def _anova(r: random.Random, nonparam: bool = False) -> str:
    k = r.choice([3, 4])
    kind, unit = r.choice([("pupuk", "kuintal"), ("metode mengajar", "poin"), ("merek ban", "ribu km")])
    groups = [
        f"{kind.split()[0].capitalize()} {chr(65 + i)}: {_fmt_list(_data(r, r.randint(5, 7), 25 + r.choice([0, 2, 4]), 2))}"
        for i in range(k)
    ]
    test = "Kruskal-Wallis" if nonparam else "ANOVA satu arah"
    return (
        f"Hasil pengamatan ({unit}) untuk {WORD[k]} {kind}:\n"
        + "\n".join(groups)
        + f"\nDengan α = 5%, gunakan uji {test} untuk menguji apakah terdapat perbedaan antar kelompok."
    )


def _mann(r: random.Random) -> str:
    a, b = _data(r, r.randint(6, 9), 50, 8), _data(r, r.randint(6, 9), 55, 8)
    return f"Waktu (menit) penyelesaian tugas dengan cara lama: {_fmt_list(a)}. Dengan cara baru: {_fmt_list(b)}. Gunakan uji Mann-Whitney dengan taraf nyata 5% untuk menguji apakah kedua cara berbeda."


def _regression(r: random.Random, corr: bool = False) -> str:
    n = r.randint(7, 10)
    xname, yname, a, b = r.choice(
        [
            ("biaya iklan", "penjualan", 20, 4),
            ("jam belajar", "nilai ujian", 50, 4),
            ("luas lahan", "hasil panen", 5, 3),
        ]
    )
    x = sorted(r.randint(1, 12) for _ in range(n))
    y = [round(a + b * xi + r.gauss(0, 3)) for xi in x]
    if corr:
        return f"Data {xname}: {_fmt_list(x)} dan {yname}: {_fmt_list(y)}. Hitung koefisien korelasi untuk melihat keeratan hubungan keduanya."
    return f"Data {xname}: {_fmt_list(x)} dan {yname}: {_fmt_list(y)}. Tentukan persamaan regresi linier sederhana untuk memprediksi {yname} dari {xname}."


def _descriptive(r: random.Random) -> str:
    n = r.randint(10, 16)
    return f"Nilai ujian statistika {n} mahasiswa: {_fmt_list(_data(r, n, 72, 10))}. Hitung rata-rata, median, modus, kuartil, dan simpangan baku."


def _normality(r: random.Random) -> str:
    n = r.randint(12, 20)
    return f"Berat badan (kg) {n} responden: {_fmt_list(_data(r, n, 60, 7))}. Dengan taraf nyata 5%, ujilah apakah data berdistribusi normal menggunakan uji Shapiro-Wilk."


def _distribution(r: random.Random) -> str:
    kind = r.choice(["normal", "binomial", "poisson"])
    if kind == "normal":
        mu = r.randint(20, 80)
        sd = r.randint(2, 10)
        x = mu + r.choice([-2, -1, 1, 2]) * sd
        q = r.choice(["lebih dari", "kurang dari"])
        return f"Waktu perakitan sebuah produk berdistribusi normal dengan rata-rata {mu} menit dan simpangan baku {sd} menit. Berapa peluang waktu perakitan {q} {x} menit?"
    if kind == "binomial":
        p = r.choice([5, 10, 15, 20])
        n = r.randint(8, 15)
        k = r.randint(1, 3)
        q = r.choice(["paling banyak", "paling sedikit", "tepat"])
        return f"Peluang sebuah produk cacat {num(p / 100)}. Jika diambil {n} produk secara acak, berapa peluang {q} {k} produk cacat?"
    lam = r.randint(2, 6)
    k = r.randint(1, lam + 2)
    q = r.choice(["tepat", "paling banyak", "lebih dari"])
    return f"Banyaknya pelanggan yang datang ke loket berdistribusi Poisson dengan rata-rata {lam} pelanggan per 10 menit. Berapa peluang {q} {k} pelanggan datang dalam 10 menit?"


# ---------------------------------------------------------------- proyek, jaringan, Markov, keputusan, DP, peramalan


def _cpm(r: random.Random) -> str:
    n = r.randint(6, 8)
    codes = [chr(65 + i) for i in range(n)]
    lines = ["Aktivitas | Pendahulu | Durasi (hari)"]
    for i, c in enumerate(codes):
        if i == 0:
            preds: list[str] = []
        else:
            preds = sorted(r.sample(codes[max(0, i - 3) : i], r.randint(1, min(2, i))))
        lines.append(f"{c} | {', '.join(preds) or '-'} | {r.randint(2, 9)}")
    return (
        "Sebuah proyek renovasi terdiri atas aktivitas berikut:\n"
        + "\n".join(lines)
        + "\nTentukan jalur kritis dan waktu penyelesaian proyek."
    )


def _shortest(r: random.Random) -> str:
    layers = [["O"], ["A", "B", "C"][: r.randint(2, 3)], ["D", "E", "F"][: r.randint(2, 3)], ["T"]]
    edges = []
    for a_layer, b_layer in zip(layers, layers[1:], strict=False):
        for b in b_layer:
            for a in r.sample(a_layer, r.randint(1, len(a_layer))):
                edges.append((a, b, r.randint(2, 12)))
    for layer in layers[1:3]:
        if len(layer) >= 2 and r.random() < 0.6:
            a, b = r.sample(layer, 2)
            edges.append((a, b, r.randint(1, 5)))
    return (
        "Jarak (km) antarkota pada jaringan jalan:\n"
        + "\n".join(f"{a} {b} {w}" for a, b, w in edges)
        + "\nTentukan rute terpendek dari O ke T."
    )


def _markov(r: random.Random) -> str:
    states = r.choice([["Cerah", "Hujan"], ["Merek A", "Merek B", "Merek C"], ["Lancar", "Menunggak", "Macet"][:2]])
    rows = []
    for _ in states:
        cuts = sorted(r.sample(range(1, 10), len(states) - 1))
        probs = [b - a for a, b in zip([0, *cuts], [*cuts, 10], strict=True)]
        rows.append([p / 10 for p in probs])
    head = "\t" + "\t".join(states)
    body = "\n".join(f"{s}\t" + "\t".join(num(p) for p in row) for s, row in zip(states, rows, strict=True))
    return f"Matriks peluang transisi perpindahan antar-keadaan dari satu periode ke periode berikutnya:\n{head}\n{body}\nTentukan peluang keadaan tunak (steady state)."


def _decision(r: random.Random) -> str:
    states = ["Pasar baik", "Pasar buruk"]
    acts = ["Pabrik besar", "Pabrik kecil", "Tidak membangun"]
    pay = [[r.randint(15, 30) * 10, -r.randint(10, 20) * 10], [r.randint(6, 14) * 10, -r.randint(1, 4) * 10], [0, 0]]
    pg = r.choice([3, 4, 5, 6, 7])
    return (
        "Seorang investor mempertimbangkan pembangunan pabrik. Payoff (juta rupiah):\nAlternatif\t"
        + "\t".join(states)
        + "\n"
        + "\n".join(f"{a}\t" + "\t".join(str(v) for v in row) for a, row in zip(acts, pay, strict=True))
        + f"\nPeluang pasar baik {num(pg / 10)} dan pasar buruk {num((10 - pg) / 10)}. Tentukan keputusan terbaik dengan berbagai kriteria keputusan."
    )


def _knapsack(r: random.Random) -> str:
    n = r.randint(4, 5)
    names = [chr(65 + i) for i in range(n)]
    w = [r.randint(1, 6) for _ in names]
    v = [r.randint(2, 12) for _ in names]
    cap = max(5, int(sum(w) * 0.55))
    items = " ".join(f"Barang {x} berat {w[i]} kg dengan nilai {v[i]}." for i, x in enumerate(names))
    return f"Seorang pendaki membawa tas berkapasitas {cap} kg. {items} Setiap barang hanya dapat dibawa satu kali. Tentukan barang yang dibawa agar nilai total maksimum."


def _forecast(r: random.Random, method: str) -> str:
    n = r.randint(10, 14)
    base = r.randint(30, 60) * 10
    data = [round(base + 3 * i + r.gauss(0, 12)) for i in range(n)]
    h = r.randint(1, 3)
    if method == "ma":
        k = r.choice([3, 4, 5])
        how = f"metode rata-rata bergerak {k} bulan"
    else:
        a = r.choice([0.2, 0.3, 0.4, 0.5])
        how = f"pemulusan eksponensial dengan konstanta pemulusan α = {num(a)}"
    return f"Data penjualan {n} bulan terakhir (unit): {_fmt_list(data)}. Ramalkan penjualan {h} bulan ke depan menggunakan {how}."


GENERATORS: dict[str, Gen] = {
    "lp-graphical": lambda r: _product_mix(r, 2, r.choice([2, 3])),
    "simplex": lambda r: _product_mix(r, r.choice([2, 3]), r.choice([2, 3])),
    "big-m": lambda r: _diet(r, r.choice([2, 3]), "Selesaikan dengan metode Big-M."),
    "two-phase": lambda r: _diet(r, r.choice([2, 3]), "Selesaikan dengan metode dua fase."),
    "revised-simplex": lambda r: _product_mix(r, 3, 3),
    "duality": lambda r: _product_mix(r, 2, 3, extra="Tentukan juga harga bayangan (dual) setiap sumber daya."),
    "dual-simplex": lambda r: _diet(r, 2, "Selesaikan dengan metode dual simpleks."),
    "upper-bound": lambda r: _product_mix(r, 2, 2, bound=True, extra="Gunakan teknik batas atas."),
    "interior-point": lambda r: _product_mix(r, 2, 2, extra="Selesaikan dengan metode titik interior."),
    "mip": lambda r: _product_mix(r, 2, 2, integer=True),
    "transportation": _transport,
    "assignment": _assignment,
    "mms": _mms,
    "eoq": _eoq,
    "t-one-sample": _t_one,
    "z-test": _z,
    "t-paired": _paired,
    "t-independent": _independent,
    "proportion-test": _proportion,
    "anova-one-way": _anova,
    "kruskal-wallis": lambda r: _anova(r, nonparam=True),
    "mann-whitney": _mann,
    "regression-simple": _regression,
    "correlation": lambda r: _regression(r, corr=True),
    "descriptive": _descriptive,
    "shapiro-wilk": _normality,
    "distribution-calculator": _distribution,
    "cpm": _cpm,
    "shortest-path": _shortest,
    "markov-chain": _markov,
    "decision-criteria": _decision,
    "knapsack": _knapsack,
    "moving-average": lambda r: _forecast(r, "ma"),
    "exp-smoothing": lambda r: _forecast(r, "es"),
}


def generate(variant_ids: list[str], preferred: str | None = None, seed: int | None = None) -> dict[str, object]:
    supported = [v for v in variant_ids if v in GENERATORS]
    if not supported:
        raise SolverError("Generator soal cerita belum tersedia untuk halaman ini. Coba “Muat Contoh Soal”.")
    seed = seed if seed is not None else random.SystemRandom().randrange(1_000_000)
    r = random.Random(seed)
    vid = preferred if preferred in supported else r.choice(supported)
    return {"variant_id": vid, "seed": seed, "text": GENERATORS[vid](r)}
