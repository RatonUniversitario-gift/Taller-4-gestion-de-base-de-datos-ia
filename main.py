import sys
import os
import argparse
import subprocess
import time

# Ensure current directory is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def run_train():
    """Execute training pipeline."""
    train_script = os.path.join("src", "train.py")
    print(f"Ejecutando pipeline de entrenamiento desde {train_script}...")
    try:
        subprocess.run([sys.executable, train_script], check=True)
    except Exception as e:
        print(f"Error al ejecutar entrenamiento: {e}")

def run_predict(asistencia, participacion, nota):
    """Run CLI prediction."""
    from src.predict import predict_student_status
    try:
        res = predict_student_status(asistencia, participacion, nota)
        print("\n" + "="*50)
        print("RESULTADO DE LA PREDICCIÓN")
        print("="*50)
        print(f"Asistencia: {asistencia}%")
        print(f"Participación: {participacion} / 5")
        print(f"Nota 1ª Actividad: {nota}")
        print("-"*50)
        print(f"Resultado: {'PASA de curso' if res['pasa'] else 'NO pasa de curso'}")
        prob = res['probabilidad_pasa'] if res['pasa'] else res['probabilidad_no_pasa']
        print(f"Probabilidad estimada: {prob * 100:.2f}%")
        print("\nOrientación Académica:")
        for advice in res['orientacion']:
            print(f"- {advice}")
        print("="*50 + "\n")
    except Exception as e:
        print(f"Error al realizar predicción: {e}")

def run_app():
    """Launch Streamlit application locally."""
    app_path = os.path.join("app", "app.py")
    print(f"Iniciando aplicación Streamlit desde {app_path}...")
    try:
        # Run streamlit run app/app.py via python module runner
        subprocess.run([sys.executable, "-m", "streamlit", "run", app_path], check=True)
    except KeyboardInterrupt:
        print("\nAplicación detenida por el usuario.")
    except Exception as e:
        print(f"Error al iniciar Streamlit: {e}")

def run_tunnel(token=None):
    """Launch Streamlit and expose via ngrok tunnel."""
    try:
        from pyngrok import ngrok, conf
    except ImportError:
        print("Error: El paquete 'pyngrok' no está instalado. Instálalo con 'pip install pyngrok' o 'pip install -r requirements.txt'")
        sys.exit(1)
        
    app_path = os.path.join("app", "app.py")
    
    # Set authtoken if provided
    if token:
        print(f"Configurando authtoken de ngrok...")
        ngrok.set_auth_token(token)
    else:
        # Check if token is already configured
        print("Aviso: Iniciando ngrok sin token explícito. Si falla, pasa tu token con --token <YOUR_TOKEN>.")
        
    print("Iniciando servidor Streamlit en segundo plano...")
    # Run Streamlit in background via python module runner
    st_process = subprocess.Popen([sys.executable, "-m", "streamlit", "run", app_path, "--server.port", "8501"])
    
    # Give Streamlit a couple of seconds to initialize
    time.sleep(3)
    
    print("Iniciando túnel ngrok en el puerto 8501...")
    try:
        # Connect tunnel to Streamlit default port 8501
        public_url = ngrok.connect(8501)
        print("\n" + "="*70)
        print("🎉 TÚNEL CREADO CON ÉXITO")
        print("="*70)
        print(f"👉 URL Pública: {public_url}")
        print("="*70)
        print("Presiona Ctrl+C para cerrar el túnel y detener la aplicación Streamlit.\n")
        
        # Keep process running
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\nDeteniendo túnel ngrok y servidor Streamlit...")
    finally:
        ngrok.kill()
        st_process.terminate()
        st_process.wait()
        print("Servidores apagados correctamente.")

def main():
    parser = argparse.ArgumentParser(
        description="Predictor de aprobación de alumnos - CLI de administración.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Comandos disponibles")
    
    # Subcommand: train
    subparsers.add_parser("train", help="Ejecuta el pipeline de entrenamiento del modelo.")
    
    # Subcommand: predict
    predict_parser = subparsers.add_parser("predict", help="Ejecuta una predicción desde la línea de comandos.")
    predict_parser.add_argument("--asistencia", type=float, required=True, help="Porcentaje de asistencia (0-100)")
    predict_parser.add_argument("--participacion", type=int, required=True, help="Participación en clase (1-5)")
    predict_parser.add_argument("--nota", type=float, required=True, help="Nota de la primera actividad (1.0-7.0)")
    
    # Subcommand: app
    subparsers.add_parser("app", help="Inicia la interfaz gráfica de Streamlit de forma local.")
    
    # Subcommand: tunnel
    tunnel_parser = subparsers.add_parser("tunnel", help="Inicia Streamlit y expone una URL pública usando ngrok.")
    tunnel_parser.add_argument("--token", type=str, help="Tu token de autenticación de ngrok.com (requerido si no está configurado).")
    
    args = parser.parse_args()
    
    if args.command == "train":
        run_train()
    elif args.command == "predict":
        run_predict(args.asistencia, args.participacion, args.nota)
    elif args.command == "app":
        run_app()
    elif args.command == "tunnel":
        run_tunnel(args.token)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
