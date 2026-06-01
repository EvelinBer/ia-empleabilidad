import os
import sys
import argparse
from dotenv import load_dotenv

# Cargar variables de entorno desde el archivo .env si existe
load_dotenv()

# Re-exportar de forma transparente clases, funciones y variables para asegurar 100% de retrocompatibilidad
from models import (
    ContactInfo,
    OptimizedExperience,
    OptimizedEducation,
    OptimizedCV
)
from file_io import (
    load_profile,
    load_job_description,
    save_markdown,
    save_html
)
from renderers import (
    HEADERS,
    generate_markdown,
    generate_html
)
from optimizer import optimize_cv

def parse_arguments() -> argparse.Namespace:
    """
    Analiza los argumentos de la línea de comandos.
    
    Returns:
        argparse.Namespace: Los argumentos analizados por el parser.
    """
    parser = argparse.ArgumentParser(
        description="Optimizador de CV con Inteligencia Artificial para Ingenieros Junior."
    )
    parser.add_argument(
        "-j", "--job",
        required=True,
        help="Ruta al archivo de texto plano (.txt) que contiene la descripción del trabajo/vacante."
    )
    parser.add_argument(
        "-p", "--profile",
        default="config/student_profile.yaml",
        help="Ruta al archivo de perfil YAML del ingeniero junior (por defecto: config/student_profile.yaml)."
    )
    parser.add_argument(
        "-o", "--output",
        default="output/optimized_cv.md",
        help="Ruta donde se guardará el currículum optimizado en formato Markdown (por defecto: output/optimized_cv.md)."
    )
    parser.add_argument(
        "-l", "--lang",
        default="es",
        choices=["es", "en"],
        help="Idioma de salida del currículum optimizado: 'es' (español) o 'en' (inglés) (por defecto: 'es')."
    )
    parser.add_argument(
        "-t", "--template",
        default="templates/cv_template.html",
        help="Ruta a la plantilla HTML Jinja2 (por defecto: templates/cv_template.html)."
    )
    # ── Features nuevas del taller ──────────────────────────────────────
    parser.add_argument(
        "--mock-interview",
        action="store_true",
        help="Ejecutar el simulador interactivo de entrevista técnica (Feature 1)."
    )
    parser.add_argument(
        "--robustness",
        action="store_true",
        help="Ejecutar el juez de alucinaciones sobre el CV generado (Feature 2)."
    )
    parser.add_argument(
        "--cv",
        default=None,
        help="Ruta al CV generado para auditar con --robustness (opcional)."
    )
    # ────────────────────────────────────────────────────────────────────
    return parser.parse_args()

def run_mock_interview(job_path: str, profile_path: str) -> None:
    """
    Ejecuta el simulador interactivo de entrevista técnica.

    Args:
        job_path: Ruta al archivo TXT de la descripción del trabajo.
        profile_path: Ruta al YAML del perfil del estudiante.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "services"))
    from services.mock_interview import MockInterviewService

    service = MockInterviewService()
    session = service.run_interactive(
        profile_path=profile_path,
        jd_path=job_path,
    )
    service.export_transcript(session, output_path="output/interview_transcript.md")

def run_robustness(job_path: str, profile_path: str, cv_path: str = None) -> None:
    """
    Ejecuta el juez LLM-as-a-Judge para detectar alucinaciones en el CV.

    Args:
        job_path: Ruta al archivo TXT de la descripción del trabajo.
        profile_path: Ruta al YAML del perfil del estudiante.
        cv_path: Ruta opcional al CV generado para auditar.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "services"))
    from services.robustness_judge import RobustnessJudgeService

    service = RobustnessJudgeService()
    service.run_validation(
        profile_path=profile_path,
        jd_path=job_path,
        generated_cv_path=cv_path,
        output_path="output/robustness_report.json",
    )

def main() -> None:
    """
    Función de ejecución principal del optimizador.
    """
    print("=" * 60)
    print("      OPTIMIZADOR DE CV PARA INGENIEROS JUNIOR / TRAINEES   ")
    print("=" * 60)
    
    # 1. Analizar argumentos de consola
    args = parse_arguments()

    # ── Rama: features del taller (mock-interview / robustness) ─────────
    if args.mock_interview:
        run_mock_interview(args.job, args.profile)
        return

    if args.robustness:
        run_robustness(args.job, args.profile, args.cv)
        return
    # ────────────────────────────────────────────────────────────────────

    # 2. Cargar perfil de ingeniero junior
    print(f"[INFO] Cargando perfil del ingeniero junior desde: '{args.profile}'...")
    profile = load_profile(args.profile)
    
    # 3. Cargar descripción del trabajo
    print(f"[INFO] Cargando descripción de la oferta laboral en: '{args.job}'...")
    job_description = load_job_description(args.job)
    
    # 4. Optimizar el CV mediante la API de Gemini
    optimized_cv = optimize_cv(profile, job_description, args.lang)
    
    # 5. Generar formato Markdown
    print("[INFO] Generando representación en formato Markdown...")
    markdown_content = generate_markdown(optimized_cv, args.lang)
    
    # 6. Generar formato HTML
    print("[INFO] Generando representación en formato HTML premium...")
    html_content = generate_html(optimized_cv, args.template, args.lang)
    
    # 7. Guardar archivos finales
    save_markdown(markdown_content, args.output)
    
    # Derivar la ruta del archivo HTML reemplazando la extensión .md del output
    html_output_path = os.path.splitext(args.output)[0] + ".html"
    save_html(html_content, html_output_path)
    
    print("=" * 60)
    print("¡Proceso finalizado con éxito! Éxito en tu postulación laboral.")
    print("=" * 60)

if __name__ == "__main__":
    main()