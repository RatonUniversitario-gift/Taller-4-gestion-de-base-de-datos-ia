import os
import logging
import joblib
import pandas as pd
from src.config import DATA_FILE, MODEL_FILE

def setup_logging():
    """Configure basic logging for the pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    return logging.getLogger("proyecto_predictor")

logger = setup_logging()

def load_data(file_path=DATA_FILE):
    """Load dataset from a CSV file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"El archivo de datos no existe en: {file_path}")
    logger.info(f"Cargando datos desde {file_path}")
    return pd.read_csv(file_path)

def save_model(model, file_path=MODEL_FILE):
    """Serialize and save model pipeline to disk."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    logger.info(f"Guardando modelo entrenado en {file_path}")
    joblib.dump(model, file_path)

def load_model(file_path=MODEL_FILE):
    """Load model pipeline from disk."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"El archivo de modelo no existe en: {file_path}. Ejecuta el entrenamiento primero.")
    logger.info(f"Cargando modelo desde {file_path}")
    return joblib.load(file_path)
