import os
import mysql.connector
import numpy as np
import pypdf
import streamlit as st
from sentence_transformers import SentenceTransformer

# -----------------------------------------------------------------------------
# CONFIGURASI HALAMAN
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Platform Atma Kesehatan - Riset Kesehatan", layout="wide"
)

# -----------------------------------------------------------------------------
# INITIALIZATION / LOAD MODEL
# -----------------------------------------------------------------------------


@st.cache_resource
def load_embedding_model():
    # Menggunakan model multilingual yang mendukung bahasa Indonesia
    return SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )


model = load_embedding_model()


# -----------------------------------------------------------------------------
# KONEKSI DATABASE
# -----------------------------------------------------------------------------
def get_db_config():
    # Di hosting kredensial diisi lewat Secrets; lokal tetap pakai default ini.
    try:
        return dict(st.secrets["mysql"])
    except (FileNotFoundError, KeyError):
        return {
            "host": "localhost",
            "user": "root",
            "password": "",
            "database": "atma_health",
        }


def get_db_connection():
    return mysql.connector.connect(**get_db_config())


# -----------------------------------------------------------------------------
# FUNGSI PENDUKUNG
# -----------------------------------------------------------------------------
def extract_text_from_pdf(pdf_file):
    """Membaca teks dari file PDF rekam medis"""
    pdf_reader = pypdf.PdfReader(pdf_file)
    extracted_text = ""
    for page in pdf_reader.pages:
        text = page.extract_text()
        if text:
            extracted_text += text + "\n"
    return extracted_text


def cosine_similarity(a, b):
    """Menghitung kemiripan cosine antara dua vektor"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# -----------------------------------------------------------------------------
# ANTARMUKA UTAMA (STREAMLIT UI)
# -----------------------------------------------------------------------------
st.title("Riset Kesehatan")

tab1, tab2 = st.tabs(
    ["1. Upload & Analisis Rekam Medis", "2. Pencarian Kasus Serupa"]
)

# =============================================================================
# TAB 1: UPLOAD & ANALISIS REKAM MEDIS
# =============================================================================
with tab1:
    st.header("Unggah Berkas Rekam Medis (PDF)")

    nama_pasien = st.text_input("Nama Pasien")
    uploaded_file = st.file_uploader(
        "Pilih file PDF Rekam Medis", type=["pdf"]
    )

    if st.button("Proses & Simpan"):
        if not nama_pasien:
            st.warning("Silakan masukkan nama pasien terlebih dahulu.")
        elif uploaded_file is None:
            st.warning("Silakan pilih file PDF rekam medis.")
        else:
            with st.spinner("Mengekstrak teks & membuat embedding..."):
                # 1. Ekstraksi Teks dari PDF
                text_content = extract_text_from_pdf(uploaded_file)

                if not text_content.strip():
                    st.error(
                        "Gagal membaca teks dari PDF. Pastikan PDF berisi teks, bukan skrip gambar/scan."
                    )
                else:
                    # 2. Generate Vector Embedding
                    embedding_vector = model.encode(text_content)
                    embedding_blob = embedding_vector.astype(
                        np.float32
                    ).tobytes()

                    # 3. Simpan ke Database MySQL
                    try:
                        conn = get_db_connection()
                        cursor = conn.cursor()
                        sql = """
                            INSERT INTO rekam_medis (nama_pasien, konten_teks, embedding)
                            VALUES (%s, %s, %s)
                        """
                        cursor.execute(
                            sql, (nama_pasien, text_content, embedding_blob)
                        )
                        conn.commit()
                        cursor.close()
                        conn.close()

                        st.success(
                            f"Berhasil menyimpan rekam medis untuk pasien: **{nama_pasien}**"
                        )

                        with st.expander("Lihat Hasil Ekstraksi Teks"):
                            st.text_area(
                                "Konten Teks",
                                value=text_content,
                                height=300,
                                disabled=True,
                            )
                    except Exception as e:
                        st.error(f"Terjadi kesalahan database: {e}")

# =============================================================================
# TAB 2: PENCARIAN KASUS SERUPA
# =============================================================================
with tab2:
    st.header("Cari Rekam Medis Berdasarkan Gejala/Kasus")

    # PERBAIKAN 1: Menggunakan st.text_area untuk input gejala
    query_gejala = st.text_area(
        "Ketik gejala atau deskripsi keluhan:",
        height=120,
        placeholder="Contoh: Pasien sesak napas dan punya riwayat asma, penggunaan inhaler salbutamol...",
    )

    if st.button("Cari Pasien Serupa"):
        if not query_gejala.strip():
            st.warning("Silakan masukkan deskripsi gejala terlebih dahulu.")
        else:
            with st.spinner("Mencari kasus medis dengan kemiripan tertinggi..."):
                # 1. Ubah query gejala menjadi embedding
                query_vec = model.encode(query_gejala)

                # 2. Ambil data dari database MySQL
                try:
                    conn = get_db_connection()
                    cursor = conn.cursor()
                    cursor.execute(
                        "SELECT id, nama_pasien, konten_teks, embedding FROM rekam_medis"
                    )
                    records = cursor.fetchall()
                    cursor.close()
                    conn.close()

                    if not records:
                        st.info("Belum ada data rekam medis di database.")
                    else:
                        results = []
                        for rec in records:
                            doc_id, nama, teks, blob = rec
                            doc_vec = np.frombuffer(
                                blob, dtype=np.float32
                            )

                            # Hitung persentase kemiripan
                            similarity = cosine_similarity(query_vec, doc_vec)
                            results.append(
                                {
                                    "id": doc_id,
                                    "nama": nama,
                                    "teks": teks,
                                    "score": similarity,
                                }
                            )

                        # Urutkan berdasarkan kemiripan tertinggi
                        results = sorted(
                            results, key=lambda x: x["score"], reverse=True
                        )

                        st.subheader("Hasil Pasien dengan Kasus Terdekat:")

                        # PERBAIKAN 2: Tampilkan hasil secara lengkap tanpa terpotong
                        for idx, res in enumerate(results, start=1):
                            similarity_pct = round(res["score"] * 100, 2)

                            st.markdown(
                                f"### {idx}. Nama Pasien: **{res['nama']}**"
                            )
                            st.write(
                                f"**Skor Kemiripan (Similarity):** `{similarity_pct}%`"
                            )

                            # Menggunakan Expander agar rekam medis lengkap bisa dibaca penuh
                            with st.expander(
                                f"📄 Lihat Catatan Medis Lengkap ({res['nama']})",
                                expanded=(idx == 1),
                            ):
                                st.text_area(
                                    label="Isi Rekam Medis",
                                    value=res["teks"],
                                    height=350,
                                    key=f"text_area_{res['id']}_{idx}",
                                )

                            st.divider()

                except Exception as e:
                    st.error(f"Gagal mengambil data dari database: {e}")