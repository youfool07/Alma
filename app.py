import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from matrix_analysis import DEFAULT_FLOWS, analyze_traffic

st.set_page_config(
    page_title="Analisis Aljabar Matriks — Arus Lalu Lintas",
    page_icon="🚦",
    layout="wide",
)


def fmt_matrix(M: np.ndarray, decimals: int = 3) -> pd.DataFrame:
    arr = np.round(M, decimals)
    arr[np.abs(arr) < 1e-10] = 0.0
    return pd.DataFrame(arr)


def draw_network(in_flows: list[float], out_flows: list[float], x: np.ndarray) -> plt.Figure:
    """Draw the 4-intersection one-way ring diagram matching Gambar 1 in the portfolio."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.8, 1.8)
    ax.set_aspect("equal")
    ax.axis("off")

    nodes = {"A": (-0.8, 0.8), "B": (0.8, 0.8), "C": (0.8, -0.8), "D": (-0.8, -0.8)}
    for name, (px, py) in nodes.items():
        ax.plot(px, py, "o", color="#1f2937", markersize=9, zorder=5)
        offset_x = -0.16 if px < 0 else 0.16
        offset_y = -0.16 if py > 0 else 0.16
        ax.text(px + offset_x, py + offset_y, name, fontsize=11, fontweight="bold", style="italic", ha="center", va="center")

    edges = [
        ("A", "B", x[0], "$x_1$", (0, 0.16)),
        ("B", "C", x[1], "$x_2$", (0.20, 0)),
        ("C", "D", x[2], "$x_3$", (0, -0.18)),
        ("D", "A", x[3], "$x_4$", (-0.20, 0)),
    ]
    for u, v, val, label, (lx, ly) in edges:
        x0, y0 = nodes[u]
        x1, y1 = nodes[v]
        color = "#dc2626" if val < -1e-9 else "#0f766e"
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, shrinkA=6, shrinkB=6),
        )
        mx, my = (x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly
        ax.text(mx, my, f"{label} = {val:.1f}", fontsize=10, color=color, fontweight="bold", ha="center", va="center")

    ext = [
        # (node, in_start, out_end, in_label_pos, out_label_pos)
        ("A", (-1.55, 0.8), (-0.8, 1.55), (-1.65, 0.8), (-0.8, 1.67)),
        ("B", (0.8, 1.55), (1.55, 0.8), (0.8, 1.67), (1.65, 0.8)),
        ("C", (1.55, -0.8), (0.8, -1.55), (1.65, -0.8), (0.8, -1.67)),
        ("D", (-0.8, -1.55), (-1.55, -0.8), (-0.8, -1.67), (-1.65, -0.8)),
    ]
    for idx, (node, p_in, p_out, t_in, t_out) in enumerate(ext):
        nx, ny = nodes[node]
        ax.annotate("", xy=(nx, ny), xytext=p_in, arrowprops=dict(arrowstyle="-|>", color="#374151", lw=1.5, shrinkB=6))
        ax.annotate("", xy=p_out, xytext=(nx, ny), arrowprops=dict(arrowstyle="-|>", color="#374151", lw=1.5, shrinkA=6))
        ax.text(*t_in, f"{in_flows[idx]:.0f}", fontsize=9.5, ha="center", va="center", color="#1d4ed8", fontweight="bold")
        ax.text(*t_out, f"{out_flows[idx]:.0f}", fontsize=9.5, ha="center", va="center", color="#b45309", fontweight="bold")

    ax.set_title("Skema Jaringan Arus Lalu Lintas (kendaraan/menit)", fontsize=11, pad=8)
    return fig


st.title("Pemodelan dan Analisis Aljabar Matriks pada Arus Lalu Lintas Empat Simpang Satu Arah")
st.caption("Dashboard Interaktif Portofolio Aljabar Matriks — Topik 1 (Arus Lalu Lintas di Beberapa Simpang)")

with st.sidebar:
    st.header("Parameter Arus Eksternal")
    preset = st.radio(
        "Pilih Skenario Data",
        [
            "Studi Kasus Utama (Konsisten: D masuk = 45)",
            "Studi Kasus Tak Konsisten (D masuk = 49)",
            "Kustom",
        ],
    )

    if preset.startswith("Studi Kasus Utama"):
        in_flows = [DEFAULT_FLOWS[k][0] for k in ("A", "B", "C", "D")]
        out_flows = [DEFAULT_FLOWS[k][1] for k in ("A", "B", "C", "D")]
    elif preset.startswith("Studi Kasus Tak Konsisten"):
        in_flows = [50.0, 15.0, 10.0, 49.0]
        out_flows = [20.0, 35.0, 30.0, 35.0]
    else:
        in_flows, out_flows = [], []
        for name in ("A", "B", "C", "D"):
            d_in, d_out = DEFAULT_FLOWS[name]
            c1, c2 = st.columns(2)
            in_flows.append(c1.number_input(f"{name} Masuk", value=float(d_in), step=1.0))
            out_flows.append(c2.number_input(f"{name} Keluar", value=float(d_out), step=1.0))

    res = analyze_traffic(in_flows, out_flows)
    st.divider()
    st.metric("Total Masuk / Keluar", f"{sum(in_flows):.0f} / {sum(out_flows):.0f}")
    st.metric("Selisih Neto (Σ bᵢ)", f"{np.sum(res['b']):.2f}")
    if res["consistent"]:
        st.success("Sistem Konsisten (rank[A|b] = rank(A) = 3)")
    else:
        st.error("Sistem Tidak Konsisten (rank[A|b] ≠ rank(A))")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. SPL, OBE & Rank",
        "2. Ruang Null & Simulasi Aliran",
        "3. Norma Minimum & Least Squares",
        "4. Eigen, Transformasi & Dekomposisi",
    ]
)

with tab1:
    st.subheader("Konstruksi SPL Ax = b dan Eliminasi Gauss-Jordan (OBE)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Matriks Koefisien A (4×4)**")
        st.dataframe(fmt_matrix(res["A"], 0), use_container_width=True)
        st.markdown("**Vektor Selisih Neto b = masuk − keluar**")
        st.dataframe(
            pd.DataFrame({"Simpang": ["A", "B", "C", "D"], "Masuk": in_flows, "Keluar": out_flows, "b": res["b"]}),
            use_container_width=True,
            hide_index=True,
        )
    with c2:
        st.markdown("**Matriks Diperbesar [A | b] → RREF**")
        rref_df = fmt_matrix(res["rref_aug"], 3)
        rref_df.columns = ["x₁", "x₂", "x₃", "x₄", "b"]
        st.dataframe(rref_df, use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("rank(A)", res["rank_A"])
        m2.metric("rank[A | b]", res["rank_aug"])
        m3.metric("nullity(A)", res["nullity"])

    st.info(
        "Dependensi Linier & Basis Ruang Kolom: `c₁ + c₂ + c₃ + c₄ = 0` sehingga `rank(A) = 3 < 4`. "
        "Basis `Col(A)` terdiri atas 3 kolom pivot pertama `A` (`c₁, c₂, c₃`)."
    )

with tab2:
    st.subheader("Basis Ruang Null, Solusi Umum, dan Simulasi Parameter t")
    st.markdown(r"Basis ruang null: $\ker(A) = \operatorname{span}\{(1, 1, 1, 1)^T\}$, $\dim(\ker(A)) = 1$.")

    if res["consistent"]:
        x_p = res["x_part"]
        t_min = res["t_min_physical"]
        t_val = st.slider(
            "Parameter Sirkulasi Melingkar t (kendaraan/menit)",
            min_value=float(np.floor(t_min - 20.0)),
            max_value=float(np.ceil(t_min + 40.0)),
            value=float(t_min),
            step=0.5,
        )
        x_t = x_p + t_val * res["v_null"]

        col_l, col_r = st.columns([1.1, 1.2])
        with col_l:
            st.latex(
                rf"x(t) = \begin{{bmatrix}} {x_p[0]:.1f} \\ {x_p[1]:.1f} \\ {x_p[2]:.1f} \\ {x_p[3]:.1f} \end{{bmatrix}} + t \begin{{bmatrix}} 1 \\ 1 \\ 1 \\ 1 \end{{bmatrix}} = \begin{{bmatrix}} {x_t[0]:.1f} \\ {x_t[1]:.1f} \\ {x_t[2]:.1f} \\ {x_t[3]:.1f} \end{{bmatrix}}"
            )
            st.metric("Syarat Layak Fisik (xᵢ ≥ 0)", f"t ≥ {t_min:.1f}")
            st.metric("Total Arus Internal (∑ xᵢ)", f"{np.sum(x_t):.1f} kendaraan/menit")
            if np.all(x_t >= -1e-9):
                st.success("Semua ruas satu arah memiliki aliran tak-negatif (layak secara fisik).")
            else:
                st.error("Terdapat ruas bernilai negatif (melawan arah jalan satu arah).")
        with col_r:
            st.pyplot(draw_network(in_flows, out_flows, x_t), use_container_width=True)
    else:
        st.warning(
            "Sistem tidak konsisten (`∑ bᵢ ≠ 0`), sehingga tidak ada solusi eksak `Ax = b`. "
            "Buka tab **3. Norma Minimum & Least Squares** untuk melihat solusi kuadrat terkecil `x̂ = A⁺b`."
        )

with tab3:
    st.subheader("Ortogonalitas, Solusi Norma Minimum, dan Kuadrat Terkecil")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Solusi Kuadrat Terkecil Bernorma Minimum (`x̂ = A⁺b`)**")
        df_ls = pd.DataFrame(
            {
                "Ruas": ["x₁ (A→B)", "x₂ (B→C)", "x₃ (C→D)", "x₄ (D→A)"],
                "x̂ = A⁺b": np.round(res["x_hat"], 4),
            }
        )
        st.dataframe(df_ls, use_container_width=True, hide_index=True)
        st.metric("‖x̂‖²", f"{float(np.dot(res['x_hat'], res['x_hat'])):.2f}")
        st.metric("∑ x̂ᵢ (ortogonal ke ker(A))", f"{float(np.sum(res['x_hat'])):.4f}")

        if res["consistent"]:
            x_fisik = res["x_part"] + res["t_min_physical"] * res["v_null"]
            st.info(
                f"Solusi fisik norma terkecil (`t = {res['t_min_physical']:.1f}`): "
                f"`x_fisik = {np.round(x_fisik, 2).tolist()}`, dengan `‖x_fisik‖² = {float(np.dot(x_fisik, x_fisik)):.2f}`."
            )

    with c2:
        st.markdown("**Residual Kuadrat Terkecil (`r = b − Ax̂`)**")
        df_res = pd.DataFrame(
            {
                "Simpang": ["A", "B", "C", "D"],
                "b": np.round(res["b"], 4),
                "Ax̂": np.round(res["Ax_hat"], 4),
                "r = b − Ax̂": np.round(res["residual"], 4),
            }
        )
        st.dataframe(df_res, use_container_width=True, hide_index=True)
        st.metric("‖r‖", f"{res['residual_norm']:.4f}")
        st.metric("‖Aᵀr‖ (ortogonalitas ke Col(A))", f"{float(np.linalg.norm(res['At_r'])):.2e}")

with tab4:
    st.subheader("Nilai Eigen, Transformasi Linier, Dekomposisi (LU, SVD, A⁺) & Sparsitas")

    st.markdown("#### 1. Nilai Eigen dan Diagonalisasi (`A = P D P⁻¹`)")
    eig_df = pd.DataFrame(
        {
            "λ": [f"{v.real:.3f} + {v.imag:.3f}i" if abs(v.imag) > 1e-9 else f"{v.real:.3f}" for v in res["eigvals"]]
        }
    )
    c1, c2 = st.columns([1, 2])
    c1.dataframe(eig_df, use_container_width=True, hide_index=True)
    c2.metric("Verifikasi ‖AP − PD‖", f"{float(np.linalg.norm(res['A'] @ res['P'] - res['P'] @ res['D'])):.2e}")
    c2.caption("A dapat didiagonalisasi di ℂ (4 nilai eigen berbeda), tidak di ℝ karena terdapat nilai eigen kompleks `1 ± i`.")

    st.divider()
    st.markdown("#### 2. Transformasi Linier `T(x) = Ax` & Teorema Rank-Nullity")
    t_cols = st.columns(4)
    x_in = np.array(
        [t_cols[i].number_input(f"x{i+1}", value=float([40, 20, 0, 10][i]), step=1.0, key=f"tx_{i}") for i in range(4)]
    )
    tx = res["A"] @ x_in
    st.write(f"`T(x) = Ax = {np.round(tx, 3).tolist()}` | `∑ T(x)ᵢ = {np.sum(tx):.3f}` | `rank(T) + nullity(T) = {res['rank_A']} + {res['nullity']} = 4`")

    st.divider()
    st.markdown("#### 3. Dekomposisi LU, SVD, dan Pseudoinvers `A⁺`")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown("**Faktor L (LU)**")
        st.dataframe(fmt_matrix(res["L_lu"], 2), use_container_width=True)
    with d2:
        st.markdown("**Faktor U (Pivot U₄₄ = 0)**")
        st.dataframe(fmt_matrix(res["U_lu"], 2), use_container_width=True)
    with d3:
        st.markdown("**Pseudoinvers `A⁺ = V Σ⁺ Uᵀ`**")
        st.dataframe(fmt_matrix(res["A_pinv"], 4), use_container_width=True)
    st.caption(
        f"Nilai singular σ = {np.round(res['sigma'], 4).tolist()} | "
        f"Verifikasi `‖A A⁺ A − A‖ = {float(np.linalg.norm(res['A'] @ res['A_pinv'] @ res['A'] - res['A'])):.2e}`"
    )

    st.divider()
    st.markdown("#### 4. Sparsitas dan Format Penyimpanan (Dense vs CSR vs COO)")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("nnz(A)", res["nnz"])
    s2.metric("Sparsitas(A)", f"{res['sparsity_pct']:.0f}%")
    s3.metric("Dense / CSR / COO", f"{res['dense_entries']} / {res['csr_entries']} / {res['coo_entries']}")
    n_ring = s4.slider("Ukuran Jaringan Cincin (n simpang)", min_value=4, max_value=15, value=4)
    st.caption(
        f"Untuk cincin `n = {n_ring}` simpang (`nnz = 2n = {2*n_ring}`): "
        f"Dense = `{n_ring**2}` entri vs CSR = `{5*n_ring + 1}` entri "
        f"({'CSR lebih hemat' if 5*n_ring + 1 < n_ring**2 else 'Dense lebih hemat'}; titik impas mulai `n ≥ 6`)."
    )
