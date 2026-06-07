# Predictor de Aprobación de Estudiantes - Taller 4

Este proyecto implementa un pipeline de aprendizaje automático para predecir si un estudiante aprobará o reprobará un curso en base a tres métricas clave:
- Asistencia (%)
- Participación en clase (escala de 1 a 5)
- Calificación de la primera actividad (escala de 1.0 a 7.0)

La solución incluye un pipeline de entrenamiento (`src/train.py`), una aplicación de predicción interactiva construida en Streamlit con diseño premium (`app/app.py`), y soporte para despliegue mediante un túnel público con `ngrok`.

---

## Estructura del Proyecto

El proyecto está organizado de la siguiente manera directamente dentro de la carpeta `taller4`:

```
taller4/
│
├── data/
│   └── alumnos.csv               # Dataset de entrenamiento en CSV
│
├── models/
│   └── modelo_pipeline.pkl       # Pipeline entrenado (Scaler + LogisticRegression)
│
├── notebooks/
│   └── exploracion.ipynb         # Carpeta opcional para Jupyter Notebooks
│
├── src/
│   ├── config.py                 # Configuración de rutas y parámetros
│   ├── utils.py                  # Helpers para logging, guardar y cargar modelos
│   ├── train.py                  # Pipeline de entrenamiento y evaluación
│   └── predict.py                # Wrapper para predicciones y lógica de orientación
│
├── app/
│   └── app.py                    # Aplicación web Streamlit (Interfaz Premium)
│
├── requirements.txt              # Dependencias del proyecto
├── README.md                     # Documentación general
├── .gitignore                    # Archivos ignorados por Git
└── main.py                       # Orquestador del proyecto (CLI)
```

---

## Requisitos de Instalación

1. Asegúrate de tener Python 3.8 o superior instalado. En sistemas Windows, puedes utilizar el lanzador `py`.
2. Instala las dependencias del proyecto ejecutando:

```bash
py -m pip install -r requirements.txt
```

---

## Instrucciones de Uso (CLI Orquestador)

Para facilitar la ejecución de las diferentes etapas, se provee el script `main.py` como un orquestador central.

### 1. Entrenar el Modelo

Ejecuta el pipeline para cargar los datos, dividir el conjunto en entrenamiento/prueba, escalar las variables, entrenar el clasificador, imprimir las métricas en consola y guardar el modelo en la carpeta `models/`:

```bash
py main.py train
```

### 2. Realizar una Predicción por Consola

Puedes verificar el comportamiento del modelo directamente desde la línea de comandos indicando los valores del estudiante:

```bash
py main.py predict --asistencia 85 --participacion 4 --nota 5.8
```

### 3. Iniciar Streamlit Localmente

Para abrir la interfaz interactiva de Streamlit en tu navegador local (por defecto en `http://localhost:8501`):

```bash
py main.py app
```

### 4. Desplegar e Iniciar con ngrok (URL Pública)

Si necesitas compartir la aplicación para revisión mediante una URL pública temporal usando `ngrok`, puedes hacerlo directamente especificando tu token de ngrok:

```bash
py main.py tunnel --token TU_NGROK_AUTHTOKEN_AQUI
```

Esto iniciará el servidor de Streamlit y el agente de ngrok en segundo plano y te mostrará la URL pública en pantalla.
