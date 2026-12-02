# 00_setup.py
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 123
df = pd.read_csv("02_Credit.csv")
df["Gender"] = df["Gender"].str.strip()
df = df.drop(columns="ID")
for c in ["Student", "Married"]:
    df[c] = df[c].map({"No": 0, "Yes": 1})
df["Female"] = (df["Gender"] == "Female").astype(int)
df = df.drop(columns="Gender")
df = pd.get_dummies(df, columns=["Ethnicity"], dtype=int)  # Caucasian como referência: dropar a coluna Ethnicity_Caucasian nos modelos

treino, teste = train_test_split(df, test_size=0.3, random_state=SEED, stratify=df["Student"])