# Analisis Aljabar Matriks — Arus Lalu Lintas Empat Simpang Satu Arah

Dashboard interaktif Streamlit untuk portofolio **Aljabar Matriks (Topik 1: Arus Lalu Lintas di Beberapa Simpang)**.

## Fitur Utama
- **SPL, OBE (RREF) & Rank**: Perhitungan `RREF([A|b])`, uji konsistensi Kronecker–Capelli, dependensi linier, dan basis ruang kolom.
- **Ruang Null & Simulasi Aliran**: Visualisasi skema jaringan 4 simpang dengan slider parameter sirkulasi `t` dan pengecekan kelayakan fisik (`xᵢ ≥ 0`).
- **Norma Minimum & Least Squares**: Solusi norma minimum `x_min = A⁺b` dan analisis residual kuadrat terkecil untuk sistem tak konsisten.
- **Eigen, Transformasi & Dekomposisi**: Nilai eigen kompleks, diagonalisasi `A = PDP⁻¹`, transformasi linier `T(x) = Ax`, dekomposisi `LU`, `SVD`, pseudoinvers `A⁺`, serta analisis sparsitas (`CSR`/`COO`).

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
