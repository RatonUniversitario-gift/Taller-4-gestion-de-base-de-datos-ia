import sys
import os
import pandas as pd

# Ensure parent directory is in path if executed directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_model, logger
from src.config import FEATURES

def get_academic_orientation(asistencia, participacion, nota_actividad_1):
    """Generate academic orientation recommendations based on criteria."""
    orientations = []
    
    if asistencia < 70:
        orientations.append("La asistencia es baja. Se recomienda reforzar la asistencia a clases.")
        
    if participacion <= 2:
        orientations.append("La participación es baja. Se recomienda mayor interacción en clases.")
        
    if nota_actividad_1 < 4.0:
        orientations.append("La nota inicial está bajo el mínimo esperado. Se recomienda apoyo académico.")
        
    if asistencia >= 80 and participacion >= 4 and nota_actividad_1 >= 5.0:
        orientations.append("El estudiante presenta un buen perfil inicial de desempeño.")
        
    # If no warnings and not explicitly good profile, return a generic neutral suggestion
    if not orientations:
        orientations.append("El estudiante mantiene un desempeño regular. Se aconseja continuar con el ritmo de estudio.")
        
    return orientations

def predict_student_status(asistencia, participacion, nota_actividad_1):
    """
    Predict whether a student will pass or not, along with probabilities and recommendations.
    
    Returns:
        dict: A dictionary containing prediction label, probabilities, and orientation advice.
    """
    # 1. Load model
    try:
        model = load_model()
    except Exception as e:
        logger.error(f"Error al cargar el modelo: {e}")
        raise e
        
    # 2. Build input dataframe matching training feature names
    input_df = pd.DataFrame({
        "asistencia": [asistencia],
        "participacion": [participacion],
        "nota_actividad_1": [nota_actividad_1]
    })
    
    # 3. Predict class and probability
    pred = int(model.predict(input_df)[0])
    probs = model.predict_proba(input_df)[0]
    
    # 4. Extract target probabilities
    prob_no_pasa = float(probs[0])
    prob_pasa = float(probs[1])
    
    # 5. Get orientation advice
    orientation = get_academic_orientation(asistencia, participacion, nota_actividad_1)
    
    return {
        "pasa": pred == 1,
        "probabilidad_pasa": prob_pasa,
        "probabilidad_no_pasa": prob_no_pasa,
        "orientacion": orientation
    }

if __name__ == "__main__":
    # Test prediction
    import argparse
    parser = argparse.ArgumentParser(description="Predict student approval status.")
    parser.add_argument("--asistencia", type=float, default=75.0, help="Asistencia % (0-100)")
    parser.add_argument("--participacion", type=int, default=3, help="Participacion (1-5)")
    parser.add_argument("--nota", type=float, default=4.0, help="Nota actividad 1 (1.0-7.0)")
    
    args = parser.parse_args()
    
    try:
        res = predict_student_status(args.asistencia, args.participacion, args.nota)
        print("\nResultado de la prueba:")
        print(f"Pasa de curso: {'Sí' if res['pasa'] else 'No'}")
        print(f"Probabilidad de pasar: {res['probabilidad_pasa'] * 100:.2f}%")
        print("Orientación Académica:")
        for note in res['orientacion']:
            print(f"- {note}")
    except Exception as e:
        print(f"Error en predicción de prueba: {e}")
