import numpy as np
from matrix_analysis import analyze_traffic


def run_checks():
    # 1. Default consistent case from PDF
    res = analyze_traffic([50, 15, 10, 45], [20, 35, 30, 35])
    assert res["consistent"] is True
    assert res["rank_A"] == 3 and res["nullity"] == 1
    assert np.allclose(res["b"], [30, -20, -20, 10])
    assert np.allclose(res["x_part"], [30, 10, -10, 0])
    assert np.isclose(res["t_min_physical"], 10.0)
    assert np.allclose(res["x_hat"], [22.5, 2.5, -17.5, -7.5])
    assert np.isclose(np.dot(res["x_hat"], res["x_hat"]), 875.0)
    assert res["nnz"] == 8 and np.isclose(res["sparsity_pct"], 50.0)
    assert res["csr_entries"] == 21 and res["coo_entries"] == 24
    assert np.allclose(res["sigma"], [2.0, np.sqrt(2), np.sqrt(2), 0.0])
    assert np.allclose(res["A"] @ res["A_pinv"] @ res["A"], res["A"])

    # 2. Inconsistent case (D_in = 49) from PDF
    res2 = analyze_traffic([50, 15, 10, 49], [20, 35, 30, 35])
    assert res2["consistent"] is False
    assert np.allclose(res2["b"], [30, -20, -20, 14])
    assert np.allclose(res2["x_hat"], [23, 2, -19, -6])
    assert np.allclose(res2["Ax_hat"], [29, -21, -21, 13])
    assert np.allclose(res2["residual"], [1, 1, 1, 1])
    assert np.isclose(res2["residual_norm"], 2.0)
    assert np.allclose(res2["At_r"], 0.0)

    print("All matrix analysis checks passed!")


if __name__ == "__main__":
    run_checks()
