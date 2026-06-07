import pandas as pd
import joblib
import sys
import os

# Ensure project root is in python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.config import DATA_FILE, MODEL_FILE, FEATURES, TARGET, TEST_SIZE, RANDOM_STATE

# 1. Cargar datos
print(f"Cargando datos desde {DATA_FILE}...")
df = pd.read_csv(DATA_FILE)

# 2. Separar variables predictoras y variable objetivo
X = df[FEATURES]
y = df[TARGET]

# 3. Separar entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=TEST_SIZE, 
    random_state=RANDOM_STATE,
    stratify=y
)

# 4. Crear pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(random_state=RANDOM_STATE))
])

# 5. Entrenar modelo
pipeline.fit(X_train, y_train)

# 6. Evaluar modelo
y_pred = pipeline.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred))
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred))

# 7. Guardar modelo
os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
joblib.dump(pipeline, MODEL_FILE)

print(f"\nModelo guardado en {MODEL_FILE}")