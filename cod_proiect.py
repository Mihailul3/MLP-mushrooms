import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from itertools import product

# date
col_names = [
    "class", "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color", "stalk-shape",
    "stalk-root", "stalk-surface-above-ring", "stalk-surface-below-ring",
    "stalk-color-above-ring", "stalk-color-below-ring", "veil-type", "veil-color",
    "ring-number", "ring-type", "spore-print-color", "population", "habitat"
]

df = pd.read_csv("https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data", header=None, names=col_names)
#df = df.replace('?', np.nan).dropna()

'''def count_things(df_original):
    temp_df = df_original[df_original["stalk-root"] == "?"]  # "odor" = "f"
    edible_count = temp_df[temp_df["class"] == "e"].shape[0]
    poisonous_count = temp_df[temp_df["class"] == "p"].shape[0]

    print(f" Total: {temp_df.shape[0]}")
    print(f" e: {edible_count}")
    print(f" p: {poisonous_count}")
    return edible_count, poisonous_count
count_things(df)'''

# Codificare etichete si atribute
label_encoders = {}
for col in df.columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

X = df.drop("class", axis=1)
y = df["class"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Parametrii de variat
n_features = X.shape[1]
neuroni_options = [n_features // 2, n_features, n_features * 2]
second_layer_ratios = [0.5, 1, 2]  # jumatate, egal, dublu
learning_rates = [0.1, 0.01]

results = []

# Combinatii pentru un strat
for neurons, lr in product(neuroni_options, learning_rates):
    layers = (neurons,)
    clf = MLPClassifier(hidden_layer_sizes=layers,
                        learning_rate_init=lr,
                        max_iter=100,
                        random_state=42)
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"Straturi: 1, Neuroni: {neurons}, LR: {lr}, Acuratete: {acc:.4f}")

# Combinatii pentru doua straturi
for neurons1, ratio, lr in product(neuroni_options, second_layer_ratios, learning_rates):
    neurons2 = int(neurons1 * ratio)
    layers = (neurons1, neurons2)
    clf = MLPClassifier(hidden_layer_sizes=layers,
                        learning_rate_init=lr,
                        max_iter=100,
                        random_state=42)
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"Straturi: 2, Neuroni: {neurons1} -> {neurons2}, LR: {lr}, Acuratete: {acc:.4f}")
    #print("Matrice confuzie:\n", confusion_matrix(y_test, y_pred))
    #print("Raport clasificare:\n", classification_report(y_test, y_pred))
