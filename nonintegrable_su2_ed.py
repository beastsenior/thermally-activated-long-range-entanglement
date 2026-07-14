import csv
import itertools
import math
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, csc_matrix


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)


def fixed_sz_basis(n, n_up):
    return [sum(1 << i for i in comb) for comb in itertools.combinations(range(n), n_up)]


def heisenberg_operator(n, basis, couplings, constant=0.0):
    index = {state: k for k, state in enumerate(basis)}
    op = np.eye(len(basis), dtype=float) * constant
    for i, j, strength in couplings:
        # Fill one row at a time to avoid materializing operator strings.
        for row, state in enumerate(basis):
            bi = (state >> i) & 1
            bj = (state >> j) & 1
            op[row, row] += strength * (0.25 if bi == bj else -0.25)
            if bi != bj:
                flipped = state ^ (1 << i) ^ (1 << j)
                col = index[flipped]
                op[row, col] += 0.5 * strength
    return op


def spin_squared(n, basis, sites):
    pairs = [(i, j, 2.0) for i, j in itertools.combinations(sites, 2)]
    return heisenberg_operator(n, basis, pairs, constant=0.75 * len(sites))


def heisenberg_sparse(n, basis, couplings, constant=0.0):
    index = {state: k for k, state in enumerate(basis)}
    diagonal = np.full(len(basis), constant, dtype=float)
    rows, cols, values = [], [], []
    for i, j, strength in couplings:
        for row, state in enumerate(basis):
            bi = (state >> i) & 1
            bj = (state >> j) & 1
            diagonal[row] += strength * (0.25 if bi == bj else -0.25)
            if bi != bj:
                rows.append(row)
                cols.append(index[state ^ (1 << i) ^ (1 << j)])
                values.append(0.5 * strength)
    rows.extend(range(len(basis)))
    cols.extend(range(len(basis)))
    values.extend(diagonal)
    return coo_matrix((values, (rows, cols)), shape=(len(basis), len(basis))).tocsc()


def noncrossing_pairings(points):
    points = tuple(points)
    if not points:
        return [()]
    first = points[0]
    out = []
    for split in range(1, len(points), 2):
        partner = points[split]
        for left in noncrossing_pairings(points[1:split]):
            for right in noncrossing_pairings(points[split + 1:]):
                out.append(((first, partner),) + left + right)
    return out


def valence_bond_matrix(n, basis):
    index = {state: k for k, state in enumerate(basis)}
    pairings = noncrossing_pairings(range(n))
    rows, cols, values = [], [], []
    normalization = 2.0 ** (-(n // 2) / 2.0)
    for col, pairing in enumerate(pairings):
        for choices in range(1 << (n // 2)):
            state = 0
            sign = 1.0
            for k, (a, b) in enumerate(pairing):
                if (choices >> k) & 1:
                    state |= 1 << b
                    sign *= -1.0
                else:
                    state |= 1 << a
            rows.append(index[state])
            cols.append(col)
            values.append(sign * normalization)
    return csc_matrix((values, (rows, cols)), shape=(len(basis), len(pairings)))


def singlet_data_valence(n, j2=0.37):
    basis = fixed_sz_basis(n, n // 2)
    u = valence_bond_matrix(n, basis)
    nearest = [(i, i + 1, 1.0) for i in range(n - 1)]
    next_nearest = [(i, i + 2, j2) for i in range(n - 2)]
    h = heisenberg_sparse(n, basis, nearest + next_nearest)
    half = list(range(n // 2))
    half_pairs = [(i, j, 2.0) for i, j in itertools.combinations(half, 2)]
    half_s2 = heisenberg_sparse(n, basis, half_pairs, constant=0.75 * len(half))

    gram = (u.T @ u).toarray()
    hvb = (u.T @ (h @ u)).toarray()
    savb = (u.T @ (half_s2 @ u)).toarray()
    energy, energy_vec = eigh(hvb, gram, driver="gvd")
    ja_eval, ja_vec = eigh(savb, gram, driver="gvd")
    overlap = ja_vec.T @ gram @ energy_vec
    j_labels = np.rint((-1.0 + np.sqrt(1.0 + 4.0 * np.maximum(ja_eval, 0.0))) / 2.0 * 2.0) / 2.0
    return energy, overlap, j_labels


def singlet_data(n, j2=0.37):
    basis = fixed_sz_basis(n, n // 2)
    nearest = [(i, i + 1, 1.0) for i in range(n - 1)]
    next_nearest = [(i, i + 2, j2) for i in range(n - 2)]
    h = heisenberg_operator(n, basis, nearest + next_nearest)
    s2 = spin_squared(n, basis, range(n))

    s2_eval, s2_vec = eigh(s2, driver="evr")
    singlet = np.abs(s2_eval) < 1e-8
    u0 = s2_vec[:, singlet]
    hs = u0.T @ h @ u0
    energy, evec = eigh(hs)

    half_s2 = u0.T @ spin_squared(n, basis, range(n // 2)) @ u0
    ja_eval, ja_vec = eigh(half_s2)
    j_labels = np.rint((-1.0 + np.sqrt(1.0 + 4.0 * np.maximum(ja_eval, 0.0))) / 2.0 * 2.0) / 2.0
    return energy, evec, ja_vec, j_labels


def representation_yield(data, beta):
    energy, evec, ja_vec, j_labels = data
    weights = np.exp(-beta * (energy - energy.min()))
    rho_energy = evec @ np.diag(weights / weights.sum()) @ evec.T
    rho_j = ja_vec.T @ rho_energy @ ja_vec
    p = {}
    for j in np.unique(j_labels):
        p[float(j)] = float(np.diag(rho_j)[j_labels == j].sum())
    yield_bits = sum(prob * math.log2(2.0 * j + 1.0) for j, prob in p.items())
    mean_j2 = sum(prob * j * (j + 1.0) for j, prob in p.items())
    return yield_bits, mean_j2, p


def representation_yield_valence(data, beta):
    energy, overlap, j_labels = data
    weights = np.exp(-beta * (energy - energy.min()))
    weights /= weights.sum()
    p = {}
    for j in np.unique(j_labels):
        p[float(j)] = float((np.abs(overlap[j_labels == j, :]) ** 2 @ weights).sum())
    yield_bits = sum(prob * math.log2(2.0 * j + 1.0) for j, prob in p.items())
    mean_j2 = sum(prob * j * (j + 1.0) for j, prob in p.items())
    return yield_bits, mean_j2, p


def main():
    betas = (0.0, 0.25, 0.5, 1.0)
    print("Open J1-J2 chain, J2/J1=0.37, global singlet Gibbs ensemble")
    print("N beta yield_bits yield_minus_half_log2N <j(j+1)>")
    summary_rows = []
    distribution_rows = []
    for n in (4, 6, 8, 10, 12, 14):
        data = singlet_data(n)
        for beta in betas:
            y, j2, p = representation_yield(data, beta)
            print(f"{n:2d} {beta:4.2f} {y:10.6f} {y-0.5*math.log2(n):10.6f} {j2:10.6f}")
            summary_rows.append((n, beta, y, j2))
            distribution_rows.extend((n, beta, j, prob) for j, prob in sorted(p.items()))
    n = 16
    data = singlet_data_valence(n)
    for beta in betas:
        y, j2, p = representation_yield_valence(data, beta)
        print(f"{n:2d} {beta:4.2f} {y:10.6f} {y-0.5*math.log2(n):10.6f} {j2:10.6f}")
        summary_rows.append((n, beta, y, j2))
        distribution_rows.extend((n, beta, j, prob) for j, prob in sorted(p.items()))

    with (DATA / "nonintegrable_ed_data.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["N", "betaJ", "representation_yield_bits", "mean_j_jplus1"])
        writer.writerows(sorted(summary_rows, key=lambda row: (row[1], row[0])))
    with (DATA / "nonintegrable_pj_data.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["N", "betaJ", "j", "probability"])
        writer.writerows(sorted(distribution_rows, key=lambda row: (row[1], row[0], row[2])))


if __name__ == "__main__":
    main()
