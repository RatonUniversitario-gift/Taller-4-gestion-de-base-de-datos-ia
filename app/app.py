import streamlit as st
import joblib
import pandas as pd
import os

# Set up page configurations
st.set_page_config(
    page_title="Predicción de aprobación de estudiantes",
    page_icon="🎓",
    layout="centered"
)

# Resolve model path dynamically
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "modelo_pipeline.pkl")

# Custom premium CSS styling
st.markdown("""
<style>
    /* Gradient title */
    .title-text {
        background: linear-gradient(135deg, #a78bfa 0%, #6366f1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 800;
        font-size: 2.25rem;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    .subtitle-text {
        color: #94a3b8;
        font-size: 1.1rem;
        text-align: center;
        margin-bottom: 2rem;
    }
    /* Buttons custom style */
    div.stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
        color: white !important;
        border: none !important;
        padding: 0.6rem 2.5rem !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        transition: all 0.2s ease-in-out !important;
        width: 100%;
        box-shadow: 0 4px 10px rgba(99, 102, 241, 0.3) !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 15px rgba(99, 102, 241, 0.4) !important;
    }
</style>
""", unsafe_allow_html=True)

# Cargar modelo entrenado
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"⚠️ No se pudo cargar el modelo desde {MODEL_PATH}. Por favor, entrena el modelo ejecutando el pipeline primero.")
    st.info("Ejecuta: `py main.py train` para generar el modelo.")
    st.stop()

st.markdown('<h1 class="title-text">Predicción de aprobación de estudiantes</h1>', unsafe_allow_html=True)

st.markdown("""
<p class="subtitle-text">
Esta aplicación predice si un estudiante tiene probabilidad de pasar de curso 
según su asistencia, participación y nota en la primera actividad.
</p>
""", unsafe_allow_html=True)

st.divider()

# Inputs del usuario
asistencia = st.slider(
    "Asistencia del estudiante (%)",
    min_value=0,
    max_value=100,
    value=75
)

participacion = st.slider(
    "Participación en clases",
    min_value=1,
    max_value=5,
    value=3
)

nota_actividad_1 = st.number_input(
    "Nota primera actividad",
    min_value=1.0,
    max_value=7.0,
    value=4.0,
    step=0.1
)

# Crear dataframe con los datos ingresados
nuevo_alumno = pd.DataFrame({
    "asistencia": [asistencia],
    "participacion": [participacion],
    "nota_actividad_1": [nota_actividad_1]
})

st.subheader("Datos ingresados")
st.dataframe(nuevo_alumno, use_container_width=True)

# Botón de predicción
if st.button("Predecir resultado"):
    prediccion = model.predict(nuevo_alumno)[0]
    probabilidad = model.predict_proba(nuevo_alumno)[0]

    prob_no_pasa = probabilidad[0]
    prob_pasa = probabilidad[1]

    if prediccion == 1:
        st.success("Resultado: El estudiante probablemente PASA de curso.")
        st.metric("Probabilidad de pasar", f"{prob_pasa * 100:.2f}%")
    else:
        st.error("Resultado: El estudiante probablemente NO pasa de curso.")
        st.metric("Probabilidad de no pasar", f"{prob_no_pasa * 100:.2f}%")

st.divider()

st.subheader("Orientación académica")

# Display warnings or orientation messages
warned = False
if asistencia < 70:
    st.warning("La asistencia es baja. Se recomienda reforzar la asistencia a clases.")
    warned = True

if participacion <= 2:
    st.warning("La participación es baja. Se recomienda mayor interacción en clases.")
    warned = True

if nota_actividad_1 < 4.0:
    st.warning("La nota inicial está bajo el mínimo esperado. Se recomienda apoyo académico.")
    warned = True

if asistencia >= 80 and participacion >= 4 and nota_actividad_1 >= 5.0:
    st.info("El estudiante presenta un buen perfil inicial de desempeño.")
    warned = True

if not warned:
    st.info("El estudiante mantiene un desempeño dentro de los rangos normales.")


