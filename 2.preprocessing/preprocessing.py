import pandas as pd
import re
import string
import emoji

# Load data
df = pd.read_csv("1.scrapping-ulasan/ulasan_final.csv")

kolom_komentar = "Ulasan"

# Hapus data kosong
df = df.dropna(
    subset=[kolom_komentar]
)

data_awal = len(df)

# Hapus emoji
def remove_emoji(text):

    text = str(text)
    text = emoji.replace_emoji(
        text,
        replace=""
    )

    return text.strip()

df[kolom_komentar] = df[kolom_komentar].apply(
    remove_emoji
)

# Hapus data tanpa huruf
df = df[
    df[kolom_komentar].str.contains(
        r'[a-zA-Z]',
        regex=True
    )
]

# Hapus spasi berlebih
df[kolom_komentar] = df[kolom_komentar].str.strip()

# Hapus duplikat (abaikan kapital)
df["cek_duplikat"] = df[kolom_komentar].str.lower()

df = df.drop_duplicates(
    subset=["cek_duplikat"],
    keep="first"
)

df = df.drop(
    columns=["cek_duplikat"]
)

data_akhir = len(df)
data_hapus = data_awal - data_akhir

print("===== DATA CLEANING AWAL =====")
print(f"Data sebelum cleaning : {data_awal}")
print(f"Data sesudah cleaning : {data_akhir}")
print(f"Data yang dihapus    : {data_hapus}")
print("==============================")

# Case folding
def case_folding(text):
    return str(text).lower()

# Cleaning
def cleaning(text):

    text = str(text)

    text = re.sub(
        r'http\S+|www\S+',
        '',
        text
    )

    text = re.sub(
        r'@\w+|#\w+',
        '',
        text
    )

    text = re.sub(
        r'\d+',
        '',
        text
    )

    text = text.translate(
        str.maketrans(
            "",
            "",
            string.punctuation
        )
    )

    text = re.sub(
        r'[^a-zA-Z\s]',
        '',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    )

    return text.strip()

# Tokenization
def tokenizing(text):
    return text.split()

# Preprocessing
df["case_folding"] = df[kolom_komentar].apply(
    case_folding
)

df["cleaning"] = df["case_folding"].apply(
    cleaning
)

# Hapus hasil cleaning kosong
df = df[
    df["cleaning"].str.contains(
        r'[a-zA-Z]',
        regex=True
    )
]

df["tokenization"] = df["cleaning"].apply(
    tokenizing
)

df["hasil_preprocessing"] = df["tokenization"].apply(
    lambda x: " ".join(x)
)

# Simpan Excel
df.to_excel(
    "preprocessing/ulasan_preprocessing.xlsx",
    index=False,
    engine="openpyxl"
)

print(
    "Selesai. File tersimpan: preprocessing/ulasan_preprocessing.xlsx"
)

print(
    df[
        [
            kolom_komentar,
            "hasil_preprocessing"
        ]
    ].head(10)
)