---
title: Asisten Diagnosa
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.40.0
app_file: python/app.py
pinned: false
---

# Asisten-Diagnosa

Pencarian rekam medis berbasis kemiripan teks. Dokumen PDF rekam medis diekstrak
teksnya, diubah jadi vektor embedding, lalu disimpan ke MySQL. Pengguna bisa
mengetik gejala dan sistem menampilkan rekam medis dengan skor kemiripan
tertinggi.

Model embedding: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
(multibahasa, termasuk Indonesia).

## Menjalankan lokal

```powershell
pip install -r python/requirements.txt
streamlit run python/app.py
```

Butuh MySQL lokal dengan tabel berikut:

```sql
CREATE DATABASE atma_health;

CREATE TABLE atma_health.rekam_medis (
  id INT AUTO_INCREMENT PRIMARY KEY,
  nama_pasien VARCHAR(255) NOT NULL,
  konten_teks LONGTEXT NOT NULL,
  embedding LONGBLOB NOT NULL
);
```

Kredensial database dibaca dari `.streamlit/secrets.toml`. Kalau file itu tidak
ada, aplikasi memakai default `localhost` / `root` / tanpa password. Contoh isi
file ada di `.streamlit/secrets.toml.example`.

## Deploy ke Hugging Face Spaces

1. Buat Space baru, pilih SDK **Streamlit**, lalu hubungkan atau push repo ini.
2. Isi **Settings → Variables and secrets** dengan:

   ```toml
   [mysql]
   host = "host-db-cloud"
   user = "user"
   password = "password"
   database = "atma_health"
   ```

   Tambahkan `ssl_ca = "/path/ca.pem"` bila penyedia DB mewajibkan TLS
   (mis. TiDB Cloud).
3. Push ke remote Space:

   ```powershell
   git remote add space https://huggingface.co/spaces/<user>/<space>
   git push space main
   ```

MySQL `localhost` tidak bisa dipakai di hosting; pakai layanan DB cloud yang
kompatibel MySQL seperti TiDB Cloud Serverless.

## Catatan

- Jangan commit data pasien asli atau file `secrets.toml`.
- Model embedding diunduh saat aplikasi start (~470 MB), jadi boot pertama lambat.
