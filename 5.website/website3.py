import re
import os
import uuid
import base64
import threading
import time
from io import BytesIO

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, jsonify, send_from_directory

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ========== PATH ==========
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
IMG_DIR   = os.path.join(BASE_DIR, "..", "image")
MODEL_DIR = os.path.join(BASE_DIR, "..", "4.indobert-tf-idf")

app = Flask(__name__, template_folder="templates")

# ========== PREPROCESSING ==========
# Sastrawi relatif ringan, tetap dimuat saat startup
stemmer = StemmerFactory().create_stemmer()

def preprocess(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [stemmer.stem(t) for t in tokens]
    return ' '.join(tokens)

# ========== LAZY LOAD INDOBERT ==========
# Model tidak dimuat saat startup agar RAM tidak langsung habis.
# Model dimuat pertama kali saat ada request analisis masuk.
_model_lock   = threading.Lock()
_tokenizer    = None
_model_bert   = None
_device       = None

def _ensure_model_loaded():
    """Muat model hanya sekali, thread-safe."""
    global _tokenizer, _model_bert, _device
    if _model_bert is not None:
        return
    with _model_lock:
        if _model_bert is not None:   # double-check setelah lock
            return
        _device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model_bert = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        _model_bert.to(_device)
        _model_bert.eval()

def predict(text):
    _ensure_model_loaded()
    proc = preprocess(text)
    if not proc:
        return "Negatif"
    inputs = _tokenizer(proc, return_tensors="pt", truncation=True,
                        padding="max_length", max_length=128)
    inputs = {k: v.to(_device) for k, v in inputs.items()}
    with torch.no_grad():
        out = _model_bert(**inputs)
    prob_pos = torch.softmax(out.logits, dim=1)[0][1].item()
    return "Positif" if prob_pos >= 0.5 else "Negatif"

# ========== SCRAPING ==========
_scrape_lock = threading.Lock()

def scrape_reviews(url):
    if '?' in url:
        url = url.split('?')[0]
    if not url.endswith('/review'):
        url += '/review'

    opts = webdriver.ChromeOptions()
    opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_argument("--window-size=1366,768")
    opts.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    )
    # Hemat RAM tanpa mengganggu rendering Tokopedia
    opts.add_argument("--disable-extensions")
    opts.add_argument("--disable-default-apps")
    opts.add_argument("--disable-notifications")
    opts.add_argument("--disable-sync")
    opts.add_argument("--no-first-run")
    opts.add_argument("--disable-popup-blocking")
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    opts.add_experimental_option("useAutomationExtension", False)

    with _scrape_lock:
        driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()), options=opts)

    driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
        "source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
    })
    driver.get(url)
    WebDriverWait(driver, 20).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "article.css-15m2bcr")))

    comments = []
    while True:
        # Klik semua tombol "Selengkapnya" — re-find setiap iterasi
        for btn in driver.find_elements(By.XPATH, "//button[contains(., 'Selengkapnya')]"):
            try:
                driver.execute_script("arguments[0].click();", btn)
                time.sleep(0.3)
            except Exception:
                pass

        # Re-find elemen ulasan setelah DOM berubah
        elements = driver.find_elements(
            By.CSS_SELECTOR, "span[data-testid='lblItemUlasan']")
        for el in elements:
            try:
                txt = el.text.strip()
                if txt and txt not in comments:
                    comments.append(txt)
            except Exception:
                pass

        # Pindah ke halaman berikutnya
        try:
            next_btn = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable(
                    (By.CSS_SELECTOR, "button[aria-label^='Laman berikutnya']")))
            driver.execute_script("arguments[0].click();", next_btn)
            time.sleep(1)
            WebDriverWait(driver, 10).until(
                EC.presence_of_all_elements_located(
                    (By.CSS_SELECTOR, "article.css-15m2bcr")))
        except Exception:
            break

    driver.quit()
    return comments

# ========== TASK STORAGE ==========
_tasks: dict = {}   # task_id -> {"status": "pending"|"scraping"|"predicting"|"done"|"error", ...}

def _run_task(task_id: str, url: str):
    """Jalankan scraping + predict di background thread."""
    try:
        _tasks[task_id]["status"] = "scraping"
        comments = scrape_reviews(url)

        if not comments:
            _tasks[task_id].update(
                status="error",
                error="Tidak ada komentar ditemukan pada URL tersebut.")
            return

        _tasks[task_id]["status"] = "predicting"
        results = []
        for com in comments:
            label = predict(com)
            results.append({"komentar": com, "label": label})

        df    = pd.DataFrame(results)
        total = len(df)
        pos   = int((df["label"] == "Positif").sum())
        neg   = total - pos
        pct   = round(pos / total * 100, 1) if total > 0 else 0.0

        # Bar chart
        fig, ax = plt.subplots(figsize=(4, 3))
        bars = ax.bar(["Positif", "Negatif"], [pos, neg],
                      color=["#16a34a", "#FF6B6B"], width=0.5,
                      edgecolor="none", zorder=3)
        ax.set_facecolor("#fff5f5")
        fig.patch.set_facecolor("#ffffff")
        ax.set_title("Distribusi Sentimen", fontsize=13, color="#7B0000",
                     fontweight="bold", pad=10)
        ax.tick_params(colors="#555")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#eee")
        ax.spines["bottom"].set_color("#eee")
        ax.yaxis.grid(True, color="#f0e0e0", zorder=0)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.3, str(int(bar.get_height())),
                    ha="center", va="bottom", fontweight="bold", color="#7B0000")
        buf = BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", dpi=120)
        buf.seek(0)
        chart_b64 = base64.b64encode(buf.read()).decode()
        plt.close()

        _tasks[task_id].update(
            status="done",
            result=dict(total=total, positif=pos, negatif=neg,
                        persen_pos=pct, chart_b64=chart_b64, rows=results)
        )

    except Exception as e:
        _tasks[task_id].update(status="error", error=str(e))

# ========== ROUTES ==========

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/image/<path:filename>")
def serve_image(filename):
    return send_from_directory(IMG_DIR, filename)

@app.route("/analyze", methods=["POST"])
def analyze():
    """Terima request, langsung kembalikan task_id, proses di background."""
    data = request.get_json(force=True)
    url  = (data or {}).get("url", "").strip()

    if not url:
        return jsonify(error="URL tidak boleh kosong."), 400
    if "wilson" not in url.lower():
        return jsonify(error="URL harus mengandung kata 'wilson'."), 400

    task_id = str(uuid.uuid4())
    _tasks[task_id] = {"status": "pending", "result": None, "error": None}

    t = threading.Thread(target=_run_task, args=(task_id, url), daemon=True)
    t.start()

    return jsonify(task_id=task_id)

@app.route("/status/<task_id>")
def task_status(task_id):
    """Frontend polling endpoint."""
    task = _tasks.get(task_id)
    if not task:
        return jsonify(error="Task tidak ditemukan."), 404

    if task["status"] == "done":
        _tasks.pop(task_id, None)
        return jsonify(status="done", result=task["result"])

    if task["status"] == "error":
        _tasks.pop(task_id, None)
        return jsonify(status="error", error=task["error"])

    return jsonify(status=task["status"])

if __name__ == "__main__":
    # use_reloader=False: cegah Flask spawn 2 proses Python sekaligus
    app.run(debug=True, port=5001, threaded=True, use_reloader=False)
