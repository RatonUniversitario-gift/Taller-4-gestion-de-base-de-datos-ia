import os

# Root directory of the project
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)

# Data paths
DATA_DIR = os.path.join(PROJECT_DIR, "data")
DATA_FILE = os.path.join(DATA_DIR, "alumnos.csv")

# Model paths
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
MODEL_FILE = os.path.join(MODELS_DIR, "modelo_pipeline.pkl")

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Feature variables and Target variable
FEATURES = ["asistencia", "participacion", "nota_actividad_1"]
TARGET = "pasa_curso"

# Training parameters
TEST_SIZE = 0.25
RANDOM_STATE = 42
