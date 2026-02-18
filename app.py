import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os

# 1. Konfigurasi Halaman
st.set_page_config(page_title="Analisis Sentimen Mobile JKN", page_icon="📲")

# 2. Path Folder Model
model_path = "./HERLIA" 

# 3. Fungsi Load Model dengan AutoClass
@st.cache_resource
def load_model():
    if not os.path.exists(model_path):
        st.error(f"Folder '{model_path}' tidak ditemukan!")
        st.stop()  
    
    # AutoTokenizer & AutoModel lebih aman untuk IndoBERT
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, 
        num_labels=2, 
        ignore_mismatched_sizes=True 
    )
    return tokenizer, model

# Eksekusi dengan Spinner agar tidak terlihat blank putih saat loading
st.title("📲 Analisis Sentimen Mobile JKN")
with st.spinner("Menginisialisasi AI..."):
    tokenizer, model = load_model()

# 4. Input Teks
user_input = st.text_area("Masukkan teks ulasan Mobile JKN:", height=150, placeholder="Contoh: Aplikasi sangat membantu saat berobat...")

if st.button("Analisis Sentimen"):
    if user_input.strip() == "":
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
    else:
        # Menampilkan progress bar kecil
        with st.status("Menganalisis teks...", expanded=False):
            inputs = tokenizer(user_input, return_tensors="pt", truncation=True, padding=True, max_length=128)
            model.eval()
            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                prediction = torch.argmax(probs, dim=-1).item()
                conf_score = probs[0][prediction].item() * 100

        # Mapping Label
        label_map = {0: "NEGATIF 🔴", 1: "POSITIF 🔵"}
        hasil = label_map.get(prediction)

        # Tampilan Hasil
        st.success("Analisis Selesai!")
        st.subheader(f"Hasil Prediksi: {hasil}")
        st.progress(conf_score / 100)
        st.write(f"Tingkat Keyakinan: **{conf_score:.2f}%**")
# Footer
st.markdown("---")
st.caption("Aplikasi Prediksi Sentimen - IndoBERT")