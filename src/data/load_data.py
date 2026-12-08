import pandas as pd
import numpy as np
from datasets import load_dataset
from pathlib import Path

def load_data():
    data = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
    return data

def convert_data(ds):
    print(ds)
    print(ds.keys())
    df = ds["train"].to_pandas()
    # test_df = ds["test"].to_pandas()
    return df

def analyse_data(df):
    print(f"Shape: {df.shape}")
    print(f"les premieres 5 lignnes: {df.head()}")
    print(f"les dernieres 5 lignnes: {df.tail()}")
    print("Informations: ")
    df.info()
    print(f"Les types de donnees: {df.dtypes}")
    print(f"Statistiques descriptives: {df.describe()}")

def compter_manquant(df):
    res = df.isnull().sum()
    return res

def compter_doublons(df):
    res = df.duplicated().sum()
    return res

def percent_manquant(df):
    per = (compter_manquant(df) / len(df)) * 100
    return per

def analyser_categories(df):
    print("Distribution des categories:")
    print(df["category"].value_counts())

def analyser_intentions(df):
    print("Distribution des intentions:")
    print(df["intent"].value_counts())

def analyser_valeurs_uniques(df):
    for col in df.select_dtypes(include="object").columns:
        print(f"-------{col}--------")
        print(f"Nombre de valeurs unique: {df[col].nunique()}")
        print(df[col].value_counts().head(10))

def verifier_format_textuel(df):
    for col in df.select_dtypes(include="object").columns:
        espaces = df[col].astype(str).str.strip().ne(df[col].astype(str))
        majuscules = df[col].dropna().str.lower().nunique()
        print(f"\nColonne: {col}")
        print("Valeurs avec espaces inutiles:", espaces.sum())
        print("Valeurs uniques apres lower():", majuscules)

def verifier_category_intent(df):
    combinations = df.groupby(["category", "intent"]).size().reset_index(name="count")
    print(combinations.sort_values("count"))

def verifier_textes(df):
    print("Instructions vides:", df["instruction"].isna().sum())
    print("Responses vides:", df["response"].isna().sum())
    print("\nInstructions tres courtes:")
    print(df[df["instruction"].str.len() < 5])
    print("\nResponses tres courtes:")
    print(df[df["response"].str.len() < 5])

def save_data(df, source, name):
    source = Path(source)
    source.mkdir(parents=True, exist_ok=True)
    file_path = source / name
    df.to_csv(file_path, index=False, encoding="utf-8-sig")
    print(f"Les donnees sont sauvgardees avec succes: {file_path}")