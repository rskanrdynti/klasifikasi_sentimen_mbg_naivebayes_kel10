"""Klasifikasi Sentimen MBG - Streamlit. Jalankan: streamlit run app.py
Butuh model_mbg.json (hasil ekspor notebook) di folder yang sama."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

PINK, HIJAU, ABU = "#E44C99", "#1b602f", "#5f6368"
WARNA = {"negatif": PINK, "netral": ABU, "positif": HIJAU}
CONTOH = [
    "lanjutkan MBG",
    "makanannya basi",
    "kapan dibagikan?",
]
FILE_MODEL = Path(__file__).parent / "model_mbg.json"

st.set_page_config(page_title="Sentimen MBG", page_icon="🍱")
st.markdown(
    f"""<style>
    .stButton button[kind="primary"], .stFormSubmitButton button {{
        background:{HIJAU}; border-color:{HIJAU}; color:#fff; }}
    .stButton button[kind="primary"]:hover, .stFormSubmitButton button:hover {{
        background:#144a24; border-color:#144a24; color:#fff; }}
    .hasil {{ border-radius:12px; padding:18px 22px; color:#fff; margin-bottom:14px; }}
    .hasil b {{ font-size:2rem; display:block; line-height:1.2; }}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def muat_model():
    m = json.loads(FILE_MODEL.read_text(encoding="utf-8"))
    m["indeks"] = {f: i for i, f in enumerate(m["fitur"])}
    for k in ("idf", "logprob", "prior"):
        m[k] = np.array(m[k])
    m["stopword"] = set(m["stopword"])
    return m, StemmerFactory().create_stemmer()


def preprocess(t, m, stemmer):
    """Sama dengan preprocess() di notebook pelatihan."""
    t = t.lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = t.replace("#", " ")
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)
    toks = [m["slang"].get(w, w) for w in t.split()]
    toks = [w for w in toks if w not in m["stopword"] and len(w) > 1]
    return " ".join(m["stem"].get(w) or stemmer.stem(w) for w in toks)


def klasifikasi(bersih, m):
    """TF-IDF (unigram + bigram, norma L2) lalu Multinomial Naive Bayes."""
    toks = re.findall(r"\b\w\w+\b", bersih)
    gram = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
    hit = Counter(m["indeks"][g] for g in gram if g in m["indeks"])
    if not hit:
        return None
    idx = np.array(list(hit))
    x = np.array(list(hit.values())) * m["idf"][idx]
    x = x / np.linalg.norm(x)
    skor = m["prior"] + m["logprob"][:, idx] @ x
    p = np.exp(skor - skor.max())
    p /= p.sum()
    a, b = np.argsort(p)[::-1][:2]
    pengaruh = x * (m["logprob"][a, idx] - m["logprob"][b, idx])
    kata = sorted(((m["fitur"][i], v) for i, v in zip(idx, pengaruh) if v > 0),
                  key=lambda kv: -kv[1])[:5]
    return dict(zip(m["kelas"], p)), m["kelas"][a], m["kelas"][b], kata


st.title("Klasifikasi Sentimen MBG")
st.caption("Naïve Bayes + TF-IDF · Kelompok 10 · Penambangan Data (A)")

if not FILE_MODEL.exists():
    st.error("File model_mbg.json belum ada. Taruh di folder yang sama dengan app.py, lalu muat ulang halaman.")
    st.stop()

model, stemmer = muat_model()


def pakai_contoh(c):
    st.session_state.teks = c
    st.session_state.kirim = True


st.write("Coba contoh:")
for kolom, c in zip(st.columns(len(CONTOH)), CONTOH):
    kolom.button(c, on_click=pakai_contoh, args=(c,), width="stretch")

with st.form("f"):
    teks = st.text_area("Tulis kata atau kalimat", key="teks", height=110,
                        placeholder="Contoh: programnya bagus, lanjutkan")
    klik = st.form_submit_button("Klasifikasikan")

if klik or st.session_state.pop("kirim", False):
    bersih = preprocess(teks, model, stemmer)
    if not bersih:
        st.warning("Teks kosong setelah praproses (hanya stopword, angka, atau emoji). Coba kalimat lain.")
        st.stop()
    hasil = klasifikasi(bersih, model)
    if hasil is None:
        st.warning("Tidak ada kata yang dikenal model, jadi teks ini tidak bisa diklasifikasikan.")
        st.stop()

    prob, kelas, pesaing, kata = hasil
    st.markdown(f'<div class="hasil" style="background:{WARNA[kelas]}">Terklasifikasi sebagai'
                f"<b>{kelas.upper()}</b></div>", unsafe_allow_html=True)
    for k, v in sorted(prob.items(), key=lambda kv: -kv[1]):
        st.progress(float(min(v, 1.0)), text=f"{k}: {v * 100:.1f}%".replace(".", ","))

    st.markdown("**Teks setelah praproses**")
    st.code(bersih, language=None, wrap_lines=True)
    st.markdown(f"**Kata yang mendorong ke {kelas}** (dibanding {pesaing})")
    if kata:
        st.table({"Kata": [k for k, _ in kata],
                  "Pengaruh": [f"+{v:.2f}".replace(".", ",") for _, v in kata]})
    else:
        st.write("Tidak ada. Hasil ditentukan oleh prior kelas.")
    st.caption("Persentase adalah skor model, bukan jaminan benar. "
               "Macro-F1 data uji 0,505, dan kelas netral paling sering salah ditebak.")
