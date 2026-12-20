---
title: Asisten Diagnosa
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
short_description: Cari rekam medis dengan kemiripan teks/gejala
pinned: false
---

# Asisten Diagnosa

Demo pencarian rekam medis berbasis kemiripan teks. Teks rekam medis (dari PDF
atau data contoh) diubah menjadi embedding dengan
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, lalu query gejala
dibandingkan memakai cosine similarity.

Space ini adalah versi demo dari aplikasi Streamlit di repo GitHub
[AtmaaJa/Asisten-Diagnosa](https://github.com/AtmaaJa/Asisten-Diagnosa):
tidak memakai MySQL, melainkan data contoh sintetis + rekam medis yang diunggah
selama sesi browser terbuka.
