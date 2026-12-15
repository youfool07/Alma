import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Solusi SPL Arus Lalu Lintas", page_icon="🚗")

st.title("Dashboard Solusi SPL - Arus Lalu Lintas 4 Simpang")
st.write(
    "Tugas Portofolio Aljabar Matriks (Topik 1: Arus Lalu Lintas di Beberapa Simpang). "
    "Menghitung solusi sistem persamaan linier **Ax = b** untuk 4 simpang satu arah (A, B, C, D)."
)

# Matriks koefisien A untuk 4 simpang melingkar:
# A: x1 - x4 = b1
# B: -x1 + x2 = b2
# C: -x2 + x3 = b3
# D: -x3 + x4 = b4
A = np.array([
    [1, 0, 0, -1],
    [-1, 1, 0, 0],
    [0, -1, 1, 0],
    [0, 0, -1, 1],
], dtype=float)


def gauss_jordan(M):
    """Fungsi sederhana untuk mencari bentuk RREF (OBE)."""
    M = M.copy().astype(float)
    baris, kolom = M.shape
    r = 0
    for c in range(kolom):
        if r >= baris:
            break
        # Cari baris dengan nilai terbesar di kolom c
        pivot = r + np.argmax(np.abs(M[r:, c]))
        if abs(M[pivot, c]) < 1e-9:
            continue
        # Tukar baris
        M[[r, pivot]] = M[[pivot, r]]
        # Jadikan pivot = 1
        M[r] = M[r] / M[r, c]
        # Nol-kan baris lainnya
        for i in range(baris):
            if i != r:
                M[i] = M[i] - M[i, c] * M[r]
        r += 1
    M[np.abs(M) < 1e-9] = 0.0
    return M


def _fmt_num(val):
    return f"{val:.0f}" if abs(val - round(val)) < 1e-6 else f"{val:.2f}"


def gambar_jaringan(masuk, keluar, x):
    """Visualisasi skema 4 simpang satu arah sesuai input dan nilai x."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.6, 2.6)
    ax.set_aspect("equal")
    ax.axis("off")

    titik = {"A": (-1, 1), "B": (1, 1), "C": (1, -1), "D": (-1, -1)}
    geser_nama = {"A": (0.18, -0.22), "B": (-0.18, -0.22), "C": (-0.18, 0.22), "D": (0.18, 0.22)}
    for nama, (px, py) in titik.items():
        ax.plot(px, py, "ko", markersize=6)
        dx, dy = geser_nama[nama]
        ax.text(px + dx, py + dy, nama, fontsize=11, style="italic", ha="center", va="center")

    def panah(p1, p2):
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "k-", lw=1.4)
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        dx, dy = (p2[0] - p1[0]) * 0.08, (p2[1] - p1[1]) * 0.08
        ax.annotate("", xy=(mx + dx, my + dy), xytext=(mx - dx, my - dy),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4))

    ruas = [
        ("A", "B", (0, 1.22), "center"),
        ("B", "C", (1.15, 0), "left"),
        ("C", "D", (0, -1.25), "center"),
        ("D", "A", (-1.15, 0), "right"),
    ]
    for i, (u, v, pos, align) in enumerate(ruas):
        panah(titik[u], titik[v])
        ax.text(pos[0], pos[1], f"$x_{i+1}$ = {_fmt_num(x[i])}", fontsize=10, ha=align, va="center")

    eksternal = [
        ((-2, 1), (-1, 1), (-2.25, 1), masuk[0]),
        ((-1, 1), (-1, 2), (-1, 2.25), keluar[0]),
        ((1, 2), (1, 1), (1, 2.25), masuk[1]),
        ((1, 1), (2, 1), (2.25, 1), keluar[1]),
        ((2, -1), (1, -1), (2.25, -1), masuk[2]),
        ((1, -1), (1, -2), (1, -2.25), keluar[2]),
        ((-1, -2), (-1, -1), (-1, -2.25), masuk[3]),
        ((-1, -1), (-2, -1), (-2.25, -1), keluar[3]),
    ]
    for p1, p2, pos, val in eksternal:
        panah(p1, p2)
        ax.text(pos[0], pos[1], _fmt_num(val), fontsize=10, ha="center", va="center")

    return fig


st.subheader("1. Input Arus Kendaraan Eksternal (kendaraan/menit)")
col1, col2 = st.columns(2)

with col1:
    a_in = st.number_input("Simpang A Masuk", value=50.0, step=1.0)
    b_in = st.number_input("Simpang B Masuk", value=15.0, step=1.0)
    c_in = st.number_input("Simpang C Masuk", value=10.0, step=1.0)
    d_in = st.number_input("Simpang D Masuk", value=45.0, step=1.0)

with col2:
    a_out = st.number_input("Simpang A Keluar", value=20.0, step=1.0)
    b_out = st.number_input("Simpang B Keluar", value=35.0, step=1.0)
    c_out = st.number_input("Simpang C Keluar", value=30.0, step=1.0)
    d_out = st.number_input("Simpang D Keluar", value=35.0, step=1.0)

masuk = np.array([a_in, b_in, c_in, d_in])
keluar = np.array([a_out, b_out, c_out, d_out])
b = masuk - keluar

st.write(f"Total masuk: **{masuk.sum():.0f}** | Total keluar: **{keluar.sum():.0f}**")

st.subheader("2. Matriks Ax = b dan Hasil OBE (RREF)")
aug = np.column_stack([A, b])
rref_aug = gauss_jordan(aug)

c_mat1, c_mat2 = st.columns(2)
with c_mat1:
    st.write("Matriks [A | b]:")
    st.dataframe(pd.DataFrame(aug, columns=["x1", "x2", "x3", "x4", "b"]))
with c_mat2:
    st.write("Hasil RREF (Gauss-Jordan):")
    st.dataframe(pd.DataFrame(rref_aug, columns=["x1", "x2", "x3", "x4", "b"]))

rank_A = int(np.linalg.matrix_rank(A))
rank_aug = int(np.linalg.matrix_rank(aug))
st.write(f"rank(A) = **{rank_A}**, rank([A | b]) = **{rank_aug}**")

st.subheader("3. Solusi SPL")
if rank_A == rank_aug:
    st.success("Sistem konsisten (memiliki tak hingga banyak solusi karena rank(A) < 4).")

    # Dari RREF: x1 - x4 = rref[0,4], x2 - x4 = rref[1,4], x3 - x4 = rref[2,4]
    x_khusus = np.array([rref_aug[0, 4], rref_aug[1, 4], rref_aug[2, 4], 0.0])
    t_min = float(np.max(-x_khusus))

    t = st.slider(
        "Pilih nilai parameter t (arus ruas x4: D -> A)",
        min_value=float(t_min - 10),
        max_value=float(t_min + 40),
        value=float(t_min),
        step=1.0,
    )

    x = x_khusus + t * np.array([1.0, 1.0, 1.0, 1.0])

    hasil_df = pd.DataFrame({
        "Ruas Jalan": ["x1 (A -> B)", "x2 (B -> C)", "x3 (C -> D)", "x4 (D -> A)"],
        "Arus (kendaraan/menit)": x,
    })
    st.dataframe(hasil_df, hide_index=True)

    if np.all(x >= 0):
        st.info(f"Solusi layak secara fisik (semua arus >= 0, syarat t >= {t_min:.1f}).")
    else:
        st.warning(f"Ada arus negatif! Agar semua arus >= 0, pilih t >= {t_min:.1f}.")

    fig = gambar_jaringan(masuk, keluar, x)
    st.pyplot(fig)
    plt.close(fig)
    st.bar_chart(hasil_df.set_index("Ruas Jalan"))
else:
    st.error("Sistem tidak konsisten (total masuk != total keluar).")
    x_ls, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    Ax_hat = A @ x_ls
    r = b - Ax_hat
    norm_r = float(np.linalg.norm(r))

    st.write("Pendekatan solusi kuadrat terkecil (least squares) x̂:")
    st.dataframe(
        pd.DataFrame({
            "Ruas Jalan": ["x1 (A -> B)", "x2 (B -> C)", "x3 (C -> D)", "x4 (D -> A)"],
            "Perkiraan Arus (x̂)": np.round(x_ls, 2),
        }),
        hide_index=True,
    )

    st.write("Vektor residual **r = b − Ax̂**:")
    st.dataframe(
        pd.DataFrame({
            "Simpang": ["A", "B", "C", "D"],
            "b": np.round(b, 2),
            "Ax̂": np.round(Ax_hat, 2),
            "r = b − Ax̂": np.round(r, 2),
        }),
        hide_index=True,
    )
    st.write(f"Norma residual **||r|| = {norm_r:.4f}**")

    fig = gambar_jaringan(masuk, keluar, x_ls)
    st.pyplot(fig)
    plt.close(fig)
