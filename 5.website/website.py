import re
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import gradio as gr

# 1. PREPROCESSING (case folding, cleaning, tokenization, stemming)
stemmer = StemmerFactory().create_stemmer()
def preprocess(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()                         
    text = re.sub(r'[^a-z\s]', '', text)        
    tokens = text.split()                       
    tokens = [stemmer.stem(t) for t in tokens] 
    return ' '.join(tokens)

# 2. SCRAPING TOKOPEDIA
def scrape_reviews(url):
    if '?' in url:
        url = url.split('?')[0]
    if not url.endswith('/review'):
        url += '/review'
    opts = webdriver.ChromeOptions()
    opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=opts)
    driver.get(url)
    WebDriverWait(driver, 15).until(EC.presence_of_element_located((By.CSS_SELECTOR, "article.css-15m2bcr")))
    comments = []
    while True:
        for btn in driver.find_elements(By.XPATH, "//button[contains(., 'Selengkapnya')]"):
            try: driver.execute_script("arguments[0].click();", btn)
            except: pass
        for el in driver.find_elements(By.CSS_SELECTOR, "span[data-testid='lblItemUlasan']"):
            txt = el.text.strip()
            if txt and txt not in comments:
                comments.append(txt)
        try:
            next_btn = WebDriverWait(driver, 5).until(EC.element_to_be_clickable((By.CSS_SELECTOR, "button[aria-label^='Laman berikutnya']")))
            driver.execute_script("arguments[0].click();", next_btn)
            WebDriverWait(driver, 10).until(EC.presence_of_all_elements_located((By.CSS_SELECTOR, "article.css-15m2bcr")))
        except:
            break
    driver.quit()
    return comments

# 3. LOAD INDOBERT MODEL
MODEL_DIR = "4.indobert-tf-idf"   
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

def predict(text):
    proc = preprocess(text)
    if not proc:
        return "Negatif", 0.0
    inputs = tokenizer(proc, return_tensors="pt", truncation=True, padding="max_length", max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    prob_pos = torch.softmax(out.logits, dim=1)[0][1].item()
    return ("Positif", prob_pos) if prob_pos >= 0.5 else ("Negatif", prob_pos)

# 4. FUNGSI UTAMA
def analyze(url):
    if "wilson" not in url.lower():
        return "URL harus mengandung kata 'wilson'", None, None, None
    comments = scrape_reviews(url)
    if not comments:
        return "Tidak ada komentar", None, None, None
    df = pd.DataFrame(comments, columns=["komentar"])
    # klasifikasi
    hasil = []
    for com in comments:
        label, prob = predict(com)
        hasil.append({"komentar": com, "label": label, "prob_positif": round(prob, 3)})
    df_result = pd.DataFrame(hasil)
    # ringkasan
    pos = (df_result["label"] == "Positif").sum()
    neg = len(df_result) - pos
    persen_pos = pos/len(df_result)*100
    ringkasan = f"""
    <div style='text-align:center; padding:15px; border:2px solid #2a9d8f; border-radius:10px;'>
        <h2>Hasil Analisis</h2>
        <p>Total komentar: {len(df_result)}</p>
        <p>Positif: {pos} ({persen_pos:.1f}%) &nbsp;|&nbsp; Negatif: {neg} ({100-persen_pos:.1f}%)</p>
    </div>
    """
    # grafik sederhana
    plt.figure(figsize=(4,3))
    plt.bar(["Positif", "Negatif"], [pos, neg], color=["#2a9d8f","#e63946"])
    plt.title("Distribusi Sentimen")
    buf = BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    chart = base64.b64encode(buf.read()).decode()
    chart_html = f"<img src='data:image/png;base64,{chart}' style='display:block;margin:auto;'/>"
    return ringkasan, chart_html, df_result, f"Proses selesai. {len(df_result)} ulasan dianalisis."

# 5. GRADIO INTERFACE
with gr.Blocks(title="Analisis Sentimen Wilson - IndoBERT") as demo:
    gr.Markdown("# Analisis Sentimen Produk Wilson (IndoBERT)")
    url_input = gr.Textbox(label="URL Review Tokopedia", placeholder="https://www.tokopedia.com/.../wilson...")
    btn = gr.Button("Analisis")
    status = gr.Textbox(label="Status")
    with gr.Row():
        hasil = gr.HTML(label="Ringkasan")
        grafik = gr.HTML(label="Grafik")
    tabel = gr.Dataframe(label="Detail Ulasan", headers=["Komentar", "Label", "Probabilitas Positif"])
    btn.click(analyze, inputs=url_input, outputs=[hasil, grafik, tabel, status])

if __name__ == "__main__":
    demo.launch()