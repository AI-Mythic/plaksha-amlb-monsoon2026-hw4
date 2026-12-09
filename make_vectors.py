#!/usr/bin/env python3
"""Build the HW4 16D stock and manager tables using only the supplied CSVs.

Dependencies: Python 3.10+ standard library only.
Run from this directory: python make_vectors.py

Method: construct a manager-stock matrix of filing-conditioned ownership rates,
subtract each stock's cross-manager ownership rate, and take its rank-16 SVD.
For stocks with no observed holdings by the 2026-03-02 cutoff, project a
deterministic company-name/ticker character-feature vector into the learned
stock space with ridge regression. Manager and stock vectors are the paired
truncated-SVD factors, so cosine is the only pair score.
"""
from __future__ import annotations

import csv
import argparse
import hashlib
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CUTOFF = "2026-03-02"
K = 16
HASH_DIMS = 85
CHAR_HASH_DIMS = 64
RIDGE = 0.01
QUARTER_WEIGHT = {
    "2025-03-31": 0.55,
    "2025-06-30": 0.70,
    "2025-09-30": 0.85,
    "2025-12-31": 1.00,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stable_sign(value: float) -> float:
    return 1.0 if value >= 0 else -1.0


def symmetric_eigen_jacobi(matrix: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    """Eigen-decompose a real symmetric matrix; eigenvectors are columns."""
    n = len(matrix)
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(80):
        largest = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                largest = max(largest, abs(apq))
                if abs(apq) < 1e-13:
                    continue
                tau = (a[q][q] - a[p][p]) / (2.0 * apq)
                t = stable_sign(tau) / (abs(tau) + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                app, aqq = a[p][p], a[q][q]
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = a[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp, arq = a[r][p], a[r][q]
                        a[r][p] = a[p][r] = c * arp - s * arq
                        a[r][q] = a[q][r] = s * arp + c * arq
                    vrp, vrq = v[r][p], v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq
        if largest < 1e-11:
            break
    order = sorted(range(n), key=lambda j: a[j][j], reverse=True)
    values = [max(0.0, a[j][j]) for j in order]
    vectors = [[v[i][j] for j in order] for i in range(n)]
    return values, vectors


def solve_linear(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Solve A X=B by deterministic Gauss-Jordan elimination with pivoting."""
    n, outputs = len(a), len(b[0])
    aug = [a[i][:] + b[i][:] for i in range(n)]
    width = n + outputs
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-14:
            raise ArithmeticError("singular ridge system")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [x / scale for x in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor:
                aug[row] = [aug[row][j] - factor * aug[col][j] for j in range(width)]
    return [row[n:] for row in aug]


def name_features(company: dict[str, str]) -> list[float]:
    """Signed character hashing plus name-derived sector cue features."""
    raw = (company["company_name"] + "  " + company["ticker"]).lower()
    text = "^" + " ".join("".join(ch for ch in raw if ch.isalnum() or ch.isspace()).split()) + "$"
    features = [0.0] * CHAR_HASH_DIMS
    grams: list[str] = []
    for word in text.split():
        padded = "^" + word + "$"
        grams.extend(padded[i : i + size] for size in (2, 3, 4) for i in range(max(0, len(padded) - size + 1)))
    for gram in grams:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8, person=b"HW4name").digest()
        index = int.from_bytes(digest[:4], "little") % CHAR_HASH_DIMS
        features[index] += 1.0 if digest[4] & 1 else -1.0
    norm = math.sqrt(sum(x * x for x in features))
    features = [x / norm for x in features] if norm else [1.0] + [0.0] * (CHAR_HASH_DIMS - 1)
    cues = (
        ("health", ("health", "medical", "med", "pharma", "therapeutic", "bio", "dental", "imaging", "surgical", "vision", "diagnostic")),
        ("software", ("software", "technology", "tech", "digital", "data", "intelligence", "cloud", "network", "cyber", "analytics", "mobile")),
        ("semiconductor", ("semiconductor", "micro", "chip", "sensor", "fiber", "computer", "device")),
        ("finance", ("financial", "finance", "bank", "banc", "capital", "market", "investment", "wealth", "fund", "credit", "exchange")),
        ("insurance", ("insurance", "insur", "risk", "coverage")),
        ("payments", ("payment", "paypay", "wallet", "transaction")),
        ("energy", ("energy", "renewable", "power", "electric", "solar", "oil", "gas", "battery", "carbon")),
        ("industrial", ("industrial", "infrastructure", "manufacturing", "machinery", "engineering", "construction", "equipment", "systems")),
        ("aerospace", ("aerospace", "space", "aircraft", "aviation", "satellite", "defense")),
        ("transport", ("transport", "mobility", "vehicle", "automotive", "transit", "logistics", "shipping")),
        ("consumer", ("coffee", "restaurant", "food", "beverage", "retail", "apparel", "consumer", "lifestyle", "home", "beauty")),
        ("education_media", ("education", "learning", "university", "media", "information", "publishing", "news")),
        ("materials", ("metal", "mining", "mineral", "resource", "chemical", "steel", "aluminum", "materials")),
        ("real_estate", ("real estate", "property", "properties", "housing")),
        ("crypto", ("blockchain", "crypto", "bitcoin", "digital asset")),
        ("agriculture", ("agriculture", "farming", "agribusiness", "agricultural")),
        ("telecom", ("telecom", "wireless", "communications", "phone")),
        ("hospitality", ("travel", "hotel", "airline", "booking", "hospitality", "casino", "gaming", "gambling")),
        ("automation", ("artificial intelligence", "robot", "robotics", "automation")),
        ("life_science_tools", ("life science", "bioscience", "biomedical", "laboratory", "diagnostics")),
        ("energy_materials", ("metal resources", "natural resources", "mineral resources", "oilfield")),
    )
    name = company["company_name"].lower()
    for index, (_, terms) in enumerate(cues):
        if any(term in name for term in terms):
            features.append(1.5)
        else:
            features.append(0.0)
    norm = math.sqrt(sum(x * x for x in features))
    return [x / norm for x in features]


def cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if not na or not nb:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def write_table(path: Path, id_name: str, ids: list[str], rows: list[list[float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([id_name] + [f"d{i}" for i in range(1, K + 1)])
        for entity_id, row in zip(ids, rows):
            writer.writerow([entity_id] + [format(x, ".12g") for x in row])


def main(cutoff: str = CUTOFF, output_dir: Path = HERE) -> None:
    companies = read_csv(DATA / "companies.csv")
    managers_info = read_csv(DATA / "manager_info.csv")
    filings = read_csv(DATA / "filings.csv")
    holdings = read_csv(DATA / "holdings.csv")
    manager_ids = [r["manager_id"] for r in managers_info]
    stock_ids = [r["stock_id"] for r in companies]
    mi = {x: i for i, x in enumerate(manager_ids)}
    si = {x: i for i, x in enumerate(stock_ids)}
    usable_filings = {
        (r["manager_id"], r["quarter_end"])
        for r in filings
        if r["filing_date"] <= cutoff and r["quarter_end"] <= cutoff
    }
    denominator = [0.0] * len(manager_ids)
    for manager_id, quarter in sorted(usable_filings):
        if quarter in QUARTER_WEIGHT and manager_id in mi:
            denominator[mi[manager_id]] += QUARTER_WEIGHT[quarter]

    numerator = [[0.0] * len(stock_ids) for _ in manager_ids]
    for row in holdings:
        manager_id, stock_id, quarter = row["manager_id"], row["stock_id"], row["quarter_end"]
        if (manager_id, quarter) not in usable_filings or quarter not in QUARTER_WEIGHT:
            continue
        if manager_id not in mi or stock_id not in si or row["filing_date"] > cutoff:
            continue
        numerator[mi[manager_id]][si[stock_id]] += QUARTER_WEIGHT[quarter]

    rates = [[0.0] * len(stock_ids) for _ in manager_ids]
    total_denominator = sum(denominator)
    popularity = [0.0] * len(stock_ids)
    for i in range(len(manager_ids)):
        if denominator[i]:
            rates[i] = [x / denominator[i] for x in numerator[i]]
    for j in range(len(stock_ids)):
        popularity[j] = (
            sum(rates[i][j] * denominator[i] for i in range(len(manager_ids))) / total_denominator
            if total_denominator else 0.0
        )
    matrix = [[rates[i][j] - popularity[j] for j in range(len(stock_ids))] for i in range(len(manager_ids))]

    gram = [[0.0] * len(manager_ids) for _ in manager_ids]
    for i in range(len(manager_ids)):
        for j in range(i, len(manager_ids)):
            value = sum(matrix[i][s] * matrix[j][s] for s in range(len(stock_ids)))
            gram[i][j] = gram[j][i] = value
    eigenvalues, eigenvectors = symmetric_eigen_jacobi(gram)
    active = [j for j, value in enumerate(eigenvalues) if value > 1e-12][:K]
    if len(active) < K:
        raise RuntimeError(f"matrix rank is only {len(active)}; need {K}")

    manager_vectors = [[0.0] * K for _ in manager_ids]
    stock_vectors = [[0.0] * K for _ in stock_ids]
    for dim, eig_index in enumerate(active):
        eigenvalue = eigenvalues[eig_index]
        sigma = math.sqrt(eigenvalue)
        root_sigma = math.sqrt(sigma)
        for i in range(len(manager_ids)):
            manager_vectors[i][dim] = eigenvectors[i][eig_index] * root_sigma
        if root_sigma > 0:
            for s in range(len(stock_ids)):
                stock_vectors[s][dim] = sum(
                    matrix[i][s] * eigenvectors[i][eig_index] for i in range(len(manager_ids))
                ) / root_sigma

    # Fit a low-capacity ridge map from names to known collaborative stock vectors.
    features = [name_features(c) for c in companies]
    observed = [j for j in range(len(stock_ids)) if any(numerator[i][j] > 0 for i in range(len(manager_ids)))]
    if len(observed) < HASH_DIMS // 2:
        raise RuntimeError(f"only {len(observed)} stocks have observed holdings; cold-start map is underfit")
    xtx = [[0.0] * HASH_DIMS for _ in range(HASH_DIMS)]
    xty = [[0.0] * K for _ in range(HASH_DIMS)]
    for j in observed:
        x, y = features[j], stock_vectors[j]
        for a in range(HASH_DIMS):
            for b in range(HASH_DIMS):
                xtx[a][b] += x[a] * x[b]
            for dim in range(K):
                xty[a][dim] += x[a] * y[dim]
    for a in range(HASH_DIMS):
        xtx[a][a] += RIDGE
    mapping = solve_linear(xtx, xty)
    fallback = [sum(stock_vectors[j][d] for j in observed) / len(observed) for d in range(K)]
    for j in range(len(stock_ids)):
        if j not in observed:
            predicted = [sum(features[j][a] * mapping[a][d] for a in range(HASH_DIMS)) for d in range(K)]
            stock_vectors[j] = predicted if math.sqrt(sum(x * x for x in predicted)) > 1e-10 else fallback[:]

    mean_manager = [sum(row[d] for row in manager_vectors) / len(manager_vectors) for d in range(K)]
    for i, row in enumerate(manager_vectors):
        if math.sqrt(sum(x * x for x in row)) < 1e-12:
            manager_vectors[i] = mean_manager[:]
    for label, rows in (("manager", manager_vectors), ("stock", stock_vectors)):
        for i, row in enumerate(rows):
            if not all(math.isfinite(x) for x in row) or sum(abs(x) for x in row) == 0:
                raise RuntimeError(f"invalid {label} vector at row {i}")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_table(output_dir / "stocks.csv", "stock_id", stock_ids, stock_vectors)
    write_table(output_dir / "managers.csv", "manager_id", manager_ids, manager_vectors)
    print(f"Wrote {len(stock_ids)} stock rows and {len(manager_ids)} manager rows.")
    print(f"Cutoff={cutoff}; observed stocks={len(observed)}; cold-start projected={len(stock_ids)-len(observed)}.")
    print(f"Rank-16 reconstruction basis; top eigenvalue={eigenvalues[active[0]]:.8g}; last={eigenvalues[active[-1]]:.8g}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", default=CUTOFF, help="last date on which public data may be used")
    parser.add_argument("--output-dir", type=Path, default=HERE, help="directory for stocks.csv and managers.csv")
    args = parser.parse_args()
    main(args.cutoff, args.output_dir)
