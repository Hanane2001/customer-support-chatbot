import pandas as pd
import re

def supprimer_valeurs_manquantes(df):
    return df.dropna(subset=["instruction", "response"]).copy()

def supprimer_doublons(df):
    return df.drop_duplicates(subset=["instruction", "response"]).copy()

def nettoyer_texte(text):
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text

def nettoyer_colonnes_textuelles(df):
    text_columns = ["instruction", "response"]
    for col in text_columns:
        df[col] = df[col].apply(nettoyer_texte)
    return df

def supprimer_textes_vides(df):
    return df[(df["instruction"] != "") & (df["response"] != "")].copy()

def preparer_format_conversationnel(df):
    df["messages"] = df.apply(
        lambda row: [
            {
                "role": "system",
                "content": "You are helpful customer support assistant"
            },
            {
                "role": "user",
                "content": row["instruction"]
            },
            {
                "role": "assistant",
                "content": row["response"]
            }
        ],
        axis=1
    )
    return df

def preparer_chat_template(df, tokenizer):
    df = df.copy()
    def format_conversation(row):
        messages = [
            {
                "role": "system",
                "content": "You are a helpful customer support assistant."
            },
            {
                "role": "user",
                "content": row["instruction"]
            },
            {
                "role": "assistant",
                "content": row["response"]
            }
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    df["text"] = df.apply(format_conversation, axis=1)
    return df

def preprocess_data(df):
    df = df.copy()
    df = supprimer_valeurs_manquantes(df)
    df = supprimer_doublons(df)
    df = nettoyer_colonnes_textuelles(df)
    df = supprimer_textes_vides(df)
    df = preparer_format_conversationnel(df)
    return df