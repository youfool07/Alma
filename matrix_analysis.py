import numpy as np
from scipy.linalg import lu
from scipy.sparse import csr_matrix, coo_matrix


A_DEFAULT = np.array(
    [
        [1.0, 0.0, 0.0, -1.0],
        [-1.0, 1.0, 0.0, 0.0],
        [0.0, -1.0, 1.0, 0.0],
        [0.0, 0.0, -1.0, 1.0],
    ],
    dtype=float,
)

DEFAULT_FLOWS = {
    "A": (50.0, 20.0),
    "B": (15.0, 35.0),
    "C": (10.0, 30.0),
    "D": (45.0, 35.0),
}


def rref(matrix: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, list[int]]:
    """Compute Reduced Row Echelon Form and pivot column indices."""
    M = matrix.astype(float).copy()
    rows, cols = M.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        pivot = r + int(np.argmax(np.abs(M[r:, c])))
        if abs(M[pivot, c]) <= tol:
            M[r:, c] = 0.0
            continue
        if pivot != r:
            M[[r, pivot]] = M[[pivot, r]]
        M[r] = M[r] / M[r, c]
        for i in range(rows):
            if i != r and abs(M[i, c]) > tol:
                M[i] -= M[i, c] * M[r]
        M[np.abs(M) <= tol] = 0.0
        pivots.append(c)
        r += 1
    return M, pivots


def analyze_traffic(in_flows: list[float], out_flows: list[float], tol: float = 1e-9) -> dict:
    """Run full matrix algebra analysis on the 4-intersection one-way ring."""
    in_arr = np.asarray(in_flows, dtype=float)
    out_arr = np.asarray(out_flows, dtype=float)
    b = in_arr - out_arr
    A = A_DEFAULT

    aug = np.column_stack([A, b])
    rref_A, piv_A = rref(A, tol)
    rref_aug, piv_aug = rref(aug, tol)

    rank_A = len(piv_A)
    rank_aug = len(piv_aug)
    consistent = rank_A == rank_aug and abs(float(np.sum(b))) <= tol

    # Nullspace basis for this 4-cycle is span{(1, 1, 1, 1)^T}
    v_null = np.ones(4, dtype=float)
    nullity = 4 - rank_A

    # Particular solution with x_4 = 0 when consistent: x_p = [b1, b1+b2, b1+b2+b3, 0]
    x_part = np.array([b[0], b[0] + b[1], b[0] + b[1] + b[2], 0.0], dtype=float) if consistent else None
    t_min_physical = float(np.max(-x_part)) if consistent else None

    # Pseudoinverse / Least squares / Minimum-norm solution
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    A_pinv = np.linalg.pinv(A)
    x_hat = A_pinv @ b
    Ax_hat = A @ x_hat
    residual = b - Ax_hat

    # Eigenvalues & diagonalization
    eigvals, P = np.linalg.eig(A)
    order = np.argsort(np.abs(eigvals))
    eigvals = eigvals[order]
    P = P[:, order]
    D = np.diag(eigvals)

    # LU decomposition (no pivoting needed for A_DEFAULT)
    P_lu, L_lu, U_lu = lu(A)

    # Sparsity
    nnz = int(np.count_nonzero(A))
    total_entries = A.size
    csr = csr_matrix(A)
    coo = coo_matrix(A)

    return {
        "A": A,
        "b": b,
        "aug": aug,
        "rref_A": rref_A,
        "rref_aug": rref_aug,
        "pivots_A": piv_A,
        "rank_A": rank_A,
        "rank_aug": rank_aug,
        "nullity": nullity,
        "consistent": consistent,
        "v_null": v_null,
        "x_part": x_part,
        "t_min_physical": t_min_physical,
        "x_hat": x_hat,
        "Ax_hat": Ax_hat,
        "residual": residual,
        "residual_norm": float(np.linalg.norm(residual)),
        "At_r": A.T @ residual,
        "eigvals": eigvals,
        "P": P,
        "D": D,
        "P_lu": P_lu,
        "L_lu": L_lu,
        "U_lu": U_lu,
        "U_svd": U,
        "sigma": s,
        "Vt_svd": Vt,
        "A_pinv": A_pinv,
        "nnz": nnz,
        "sparsity_pct": (total_entries - nnz) / total_entries * 100.0,
        "csr_entries": len(csr.data) + len(csr.indices) + len(csr.indptr),
        "coo_entries": 3 * coo.nnz,
        "dense_entries": total_entries,
    }
