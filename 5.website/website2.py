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
import os

# ========== 1. BACA GAMBAR UNTUK HERO CAROUSEL ==========
def get_image_base64(path, fmt="webp"):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode(), fmt
    return None, fmt

# Path gambar relatif dari lokasi script ini
_base_dir = os.path.dirname(os.path.abspath(__file__))
_img_dir  = os.path.join(_base_dir, "..", "image")

_img1_data, _fmt1 = get_image_base64(os.path.join(_img_dir, "wilson-raket.webp"), "webp")
_img2_data, _fmt2 = get_image_base64(os.path.join(_img_dir, "wilson-tas.webp"),   "webp")

img_src1 = f"data:image/{_fmt1};base64,{_img1_data}" if _img1_data else "https://via.placeholder.com/800x400?text=Wilson+Raket"
img_src2 = f"data:image/{_fmt2};base64,{_img2_data}" if _img2_data else "https://via.placeholder.com/800x400?text=Wilson+Tas"

hero_html = f"""
<div style="background: linear-gradient(135deg, #7B0000 0%, #C62828 50%, #FF3B3B 100%); padding: 30px 20px; text-align: center; color: white; border-radius: 20px; margin-bottom: 20px; box-shadow: 0 6px 20px rgba(123,0,0,0.35);">
    <div style="max-width: 800px; margin: auto;">
        <div style="font-size: 2.5em; font-weight: bold;">Wilson Sentiment Analyzer</div>
        <div style="font-size: 1.2em; margin-top: 10px;">Powered by IndoBERT</div>
    </div>
</div>

<!-- Hero Slideshow: 2 gambar dari folder image -->
<div style="position: relative; max-width: 800px; margin: 20px auto; overflow: hidden; border-radius: 20px; box-shadow: 0 8px 25px rgba(0,0,0,0.25);">
    <div style="display: flex; width: 200%; animation: heroSlide 8s ease-in-out infinite;" id="heroCarousel">
        <img src="{img_src1}" style="width: 50%; flex-shrink: 0; object-fit: cover; max-height: 420px; display: block;" alt="Wilson Raket">
        <img src="{img_src2}" style="width: 50%; flex-shrink: 0; object-fit: cover; max-height: 420px; display: block;" alt="Wilson Tas">
    </div>
    <!-- Dot indicators -->
    <div style="position: absolute; bottom: 12px; left: 50%; transform: translateX(-50%); display: flex; gap: 8px;">
        <span style="width: 10px; height: 10px; border-radius: 50%; background: rgba(255,255,255,0.9); display: inline-block;"></span>
        <span style="width: 10px; height: 10px; border-radius: 50%; background: rgba(255,255,255,0.4); display: inline-block;"></span>
    </div>
</div>

<style>
    @keyframes heroSlide {{
        0%   {{ transform: translateX(0); }}
        40%  {{ transform: translateX(0); }}
        50%  {{ transform: translateX(-50%); }}
        90%  {{ transform: translateX(-50%); }}
        100% {{ transform: translateX(0); }}
    }}
    #heroCarousel:hover {{
        animation-play-state: paused;
    }}
</style>
"""

# ========== 2. PREPROCESSING ==========
stemmer = StemmerFactory().create_stemmer()
def preprocess(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [stemmer.stem(t) for t in tokens]
    return ' '.join(tokens)

# ========== 3. SCRAPING TOKOPEDIA ==========
def scrape_reviews(url):
    if '?' in url:
        url = url.split('?')[0]
    if not url.endswith('/review'):
        url += '/review'
    opts = webdriver.ChromeOptions()
    # opts.add_argument("--headless=new")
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

# ========== 4. LOAD INDOBERT MODEL ==========
MODEL_DIR = "4.indobert-tf-idf"   # Sesuaikan path folder model Anda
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

# ========== 5. FUNGSI UTAMA ==========
def analyze(url):
    if "wilson" not in url.lower():
        error_html = "<div style='text-align:center;color:red;padding:20px;'>URL harus mengandung kata 'wilson'</div>"
        return error_html, "", pd.DataFrame()
    comments = scrape_reviews(url)
    if not comments:
        error_html = "<div style='text-align:center;color:red;padding:20px;'>Tidak ada komentar ditemukan</div>"
        return error_html, "", pd.DataFrame()
    results = []
    for com in comments:
        label, _ = predict(com)
        results.append({"Komentar": com, "Label": label})
    df_result = pd.DataFrame(results)
    total = len(df_result)
    pos = (df_result["Label"] == "Positif").sum()
    neg = total - pos
    persen_pos = pos / total * 100 if total > 0 else 0
    persen_neg = neg / total * 100 if total > 0 else 0
    
    ringkasan_html = f"""
    <div style='text-align:center; padding:20px; background:#ffffff; border-radius:12px; font-family:sans-serif; border: 1px solid #f5c6c6; box-shadow: 0 4px 12px rgba(123,0,0,0.1);'>
        <h3 style='margin:0 0 10px 0; color:#7B0000;'>Total Ulasan : {total}</h3>
        <div style='display:flex; justify-content:center; gap:40px; margin:10px 0;'>
            <div><span style='font-size:24px; font-weight:bold; color:#C62828;'>{pos}</span><br/><span style='color:#555;'>Positif</span></div>
            <div><span style='font-size:24px; font-weight:bold; color:#FF3B3B;'>{neg}</span><br/><span style='color:#555;'>Negatif</span></div>
        </div>
        <div style='background:#f5e5e5; border-radius:6px; margin:10px 0; height:22px; overflow:hidden;'>
            <div style='background:linear-gradient(90deg,#7B0000,#FF3B3B); width:{persen_pos}%; height:100%; text-align:center; color:white; font-size:13px; line-height:22px; border-radius:6px;'>{persen_pos:.1f}%</div>
        </div>
        <p style='font-size:18px; font-weight:bold; margin:5px 0; color:#7B0000;'>{persen_pos:.0f}% Ulasan Positif</p>
    </div>
    """
    
    plt.figure(figsize=(4,3))
    plt.bar(["Positif", "Negatif"], [pos, neg], color=["#C62828", "#FF3B3B"])
    plt.gca().set_facecolor("#fff5f5")
    plt.gcf().patch.set_facecolor("#ffffff")
    plt.title("Distribusi Sentimen")
    buf = BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    chart = base64.b64encode(buf.read()).decode()
    plt.close()
    chart_html = f"<img src='data:image/png;base64,{chart}' style='display:block;margin:auto;'/>"
    
    return ringkasan_html, chart_html, df_result

# ========== 6. GRADIO INTERFACE ==========
with gr.Blocks(title="Analisis Sentimen Wilson - IndoBERT", theme=gr.themes.Base(
    primary_hue=gr.themes.colors.red,
    neutral_hue=gr.themes.colors.gray,
    font=gr.themes.GoogleFont("Inter"),
)) as demo:
    gr.HTML(hero_html)
    
    with gr.Row():
        with gr.Column(scale=4):
            url_input = gr.Textbox(label="", placeholder="https://www.tokopedia.com/.../wilson...")
        with gr.Column(scale=1):
            btn = gr.Button("Analisis", variant="primary")
    
    with gr.Row():
        hasil_ringkasan = gr.HTML(label="")
        grafik = gr.HTML(label="")
    
    tabel = gr.Dataframe(
        label="Komentar dan Label",
        headers=["Komentar", "Label"],
        wrap=True,
        interactive=False
    )
    
    btn.click(analyze, inputs=url_input, outputs=[hasil_ringkasan, grafik, tabel])

if __name__ == "__main__":
    demo.launch()