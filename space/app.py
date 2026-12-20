import spaces

import gradio as gr
import numpy as np
import pypdf
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Di ZeroGPU torch.cuda.is_available() bernilai True lewat emulasi paket spaces.
model = SentenceTransformer(
    MODEL_NAME, device="cuda" if torch.cuda.is_available() else "cpu"
)

# Data contoh sintetis untuk demo; bukan rekam medis pasien sungguhan.
CONTOH_REKAM_MEDIS = [
    {
        "id": 1,
        "nama": "Contoh 1 - Asma Bronkial",
        "teks": (
            "Pasien laki-laki 34 tahun datang ke poli dengan keluhan sesak napas "
            "sejak 2 hari, disertai mengi dan batuk berdahak. Riwayat asma sejak "
            "kecil, rutin memakai inhaler salbutamol saat kambuh. Pemeriksaan: "
            "wheezing di kedua lapang paru, SpO2 95%. Diagnosis: asma bronkial "
            "eksaserbasi ringan. Tatalaksana: salbutamol inhalasi, metilprednisolon "
            "oral 3 hari, edukasi menghindari pemicu."
        ),
    },
    {
        "id": 2,
        "nama": "Contoh 2 - Demam Berdarah Dengue",
        "teks": (
            "Pasien perempuan 22 tahun datang dengan demam tinggi mendadak 4 hari, "
            "nyeri kepala, nyeri di belakang mata, mual, dan bercak merah di lengan. "
            "Tanda vital: suhu 38,9 C, TD 110/70 mmHg, nadi 96 kali/menit. "
            "Laboratorium: trombosit 85.000, hematokrit naik 15%, NS1 positif. "
            "Diagnosis: demam berdarah dengue tanpa syok. Tatalaksana: cairan oral "
            "dan intravena, parasetamol, pantau trombosit tiap 12 jam."
        ),
    },
    {
        "id": 3,
        "nama": "Contoh 3 - Diabetes Melitus Tipe 2",
        "teks": (
            "Pasien laki-laki 56 tahun kontrol rutin. Keluhan sering haus, sering "
            "berkemih malam hari, dan berat badan turun 5 kg dalam 3 bulan. GDS 265 "
            "mg/dL, HbA1c 8,7%. Riwayat hipertensi dan obesitas. Diagnosis: diabetes "
            "melitus tipe 2 tidak terkontrol. Tatalaksana: metformin 2x500 mg, diet "
            "rendah gula, olahraga teratur, kontrol 1 bulan."
        ),
    },
    {
        "id": 4,
        "nama": "Contoh 4 - Hipertensi Esensial",
        "teks": (
            "Pasien perempuan 61 tahun datang dengan keluhan pusing dan tengkuk kaku. "
            "TD 165/100 mmHg pada dua kali pengukuran, nadi 84 kali/menit. Riwayat "
            "hipertensi 5 tahun tidak rutin minum obat. Laboratorium: kreatinin 1,1, "
            "kalium 4,0. Diagnosis: hipertensi esensial derajat 2. Tatalaksana: "
            "amlodipin 5 mg, batasi garam, kontrol 2 minggu."
        ),
    },
]


def extract_text_from_pdf(pdf_path):
    reader = pypdf.PdfReader(pdf_path)
    parts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            parts.append(text)
    return "\n".join(parts)


def simpan_rekam_medis(nama, pdf_path, records):
    """Ekstrak teks dari PDF rekam medis dan tambahkan ke rekam medis sesi ini."""
    if not nama or not nama.strip():
        return "Isi nama pasien terlebih dahulu.", "", records
    if not pdf_path:
        return "Pilih file PDF rekam medis terlebih dahulu.", "", records

    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        return (
            "Gagal membaca teks dari PDF. Pastikan PDF berisi teks, bukan hasil scan gambar.",
            "",
            records,
        )

    new_id = max((r["id"] for r in records), default=0) + 1
    records = records + [{"id": new_id, "nama": nama.strip(), "teks": text}]
    return (
        f"Berhasil menyimpan rekam medis untuk pasien: **{nama.strip()}**",
        text,
        records,
    )


@spaces.GPU(duration=15)
def cari_pasien_serupa(query, records):
    """Cari rekam medis dengan skor kemiripan tertinggi terhadap gejala yang diketik."""
    if not query or not query.strip():
        return "Masukkan gejala atau keluhan terlebih dahulu.", []
    if not records:
        return "Belum ada data rekam medis.", []

    vecs = model.encode(
        [r["teks"] for r in records] + [query.strip()],
        normalize_embeddings=True,
    )
    query_vec = vecs[-1]
    hasil = sorted(
        (
            (float(np.dot(query_vec, vec)), rec)
            for vec, rec in zip(vecs[:-1], records)
        ),
        key=lambda item: item[0],
        reverse=True,
    )

    rows = [
        [i, rec["nama"], round(score * 100, 2)]
        for i, (score, rec) in enumerate(hasil, start=1)
    ]
    detail = "\n\n---\n\n".join(
        f"### {i}. {rec['nama']}\n"
        f"**Skor Kemiripan (Similarity):** `{round(score * 100, 2)}%`\n\n"
        f"{rec['teks']}"
        for i, (score, rec) in enumerate(hasil, start=1)
    )
    return detail, rows


with gr.Blocks(title="Asisten Diagnosa") as demo:
    gr.Markdown(
        "# Asisten Diagnosa\n"
        "Cari rekam medis dengan kemiripan teks tertinggi terhadap gejala yang diketik. "
        "Demo ini memakai data contoh sintetis; rekam medis yang diunggah hanya tersimpan "
        "selama sesi browser ini."
    )
    records_state = gr.State(CONTOH_REKAM_MEDIS)

    with gr.Tabs():
        with gr.Tab("1. Upload & Analisis Rekam Medis"):
            nama_pasien = gr.Textbox(label="Nama Pasien")
            file_pdf = gr.File(label="File PDF Rekam Medis", file_types=[".pdf"])
            btn_simpan = gr.Button("Proses & Simpan", variant="primary")
            pesan_simpan = gr.Markdown()
            hasil_teks = gr.Textbox(
                label="Hasil Ekstraksi Teks", lines=12, interactive=False
            )
            btn_simpan.click(
                fn=simpan_rekam_medis,
                inputs=[nama_pasien, file_pdf, records_state],
                outputs=[pesan_simpan, hasil_teks, records_state],
            )

        with gr.Tab("2. Pencarian Kasus Serupa"):
            query_gejala = gr.Textbox(
                label="Ketik gejala atau deskripsi keluhan",
                placeholder=(
                    "Contoh: Pasien sesak napas dan mengi, riwayat asma, "
                    "memakai inhaler salbutamol"
                ),
                lines=4,
            )
            btn_cari = gr.Button("Cari Pasien Serupa", variant="primary")
            tabel_hasil = gr.Dataframe(
                headers=["#", "Nama Pasien", "Similarity (%)"],
                datatype=["number", "str", "number"],
                interactive=False,
                label="Hasil",
            )
            detail_hasil = gr.Markdown()
            gr.Examples(
                examples=[
                    [
                        "Pasien sesak napas dan mengi, punya riwayat asma, memakai inhaler salbutamol"
                    ],
                    ["Demam tinggi mendadak, bercak merah di kulit, trombosit turun"],
                ],
                inputs=query_gejala,
                cache_examples=False,
            )
            btn_cari.click(
                fn=cari_pasien_serupa,
                inputs=[query_gejala, records_state],
                outputs=[detail_hasil, tabel_hasil],
            )

demo.launch()
