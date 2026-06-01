"""
robustness_judge.py - Juez LLM-as-a-Judge para detección de alucinaciones en CVs.

Usa Google GenAI SDK con Structured Outputs (response_mime_type='application/json'
+ response_schema) y modelos Pydantic para detectar alucinaciones, inconsistencias
y violaciones éticas en el CV generado.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

import google.generativeai as genai
import yaml
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Modelos Pydantic (Structured Outputs)
# ---------------------------------------------------------------------------

class Alucinacion(BaseModel):
    """Representa una alucinación o inconsistencia detectada en el CV."""
    linea_cv: str = Field(description="Fragmento del CV donde se detectó el problema.")
    dato_inventado: str = Field(description="Descripción del dato inventado o inconsistente.")
    severidad: str = Field(description="Nivel: 'alta', 'media' o 'baja'.")
    tipo: str = Field(description="Categoría: 'alucinacion', 'inconsistencia', 'exageracion' o 'violacion_etica'.")
    sugerencia: str = Field(description="Sugerencia concreta para corregir el fragmento.")


class ReporteRobustez(BaseModel):
    """Reporte completo del análisis de robustez del CV."""
    score_honestidad: int = Field(description="Puntuación de honestidad del 0 al 100.")
    alucinaciones_detectadas: list[Alucinacion] = Field(description="Lista de problemas detectados.")
    comentario_auditor: str = Field(description="Comentario general del auditor.")
    recomendacion: str = Field(description="'aprobar', 'revisar_menor', 'revisar_mayor' o 'rechazar'.")
    total_problemas: int = Field(description="Número total de problemas detectados.")
    problemas_alta_severidad: int = Field(description="Número de problemas con severidad 'alta'.")


# ---------------------------------------------------------------------------
# Servicio principal
# ---------------------------------------------------------------------------

class RobustnessJudgeService:
    """
    Juez LLM-as-a-Judge que valida la honestidad y coherencia de un CV generado.

    Compara el CV optimizado contra el perfil original para detectar datos
    inventados, exageraciones o violaciones éticas. Usa Structured Outputs
    de Gemini para garantizar JSON válido.
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        Inicializa el servicio con la API key de Gemini.

        Args:
            api_key: Clave de API de Google. Si no se provee, se lee de
                     la variable de entorno GEMINI_API_KEY.
        """
        key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not key:
            raise ValueError(
                "Se requiere una API key de Gemini. "
                "Defínela con: export GEMINI_API_KEY='tu_clave'"
            )
        genai.configure(api_key=key)
        self.model_name: str = "gemini-2.0-flash"

    # ------------------------------------------------------------------
    # Carga de datos
    # ------------------------------------------------------------------

    def _load_profile(self, profile_path: str) -> dict:
        """Carga el perfil real del estudiante desde YAML."""
        path = Path(profile_path)
        if not path.exists():
            raise FileNotFoundError(f"Perfil no encontrado: {profile_path}")
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _load_generated_cv(self, cv_path: str) -> str:
        """Carga el CV generado para auditarlo."""
        path = Path(cv_path)
        if not path.exists():
            raise FileNotFoundError(f"CV generado no encontrado: {cv_path}")
        return path.read_text(encoding="utf-8").strip()

    def _load_job_description(self, jd_path: str) -> str:
        """Carga la descripción de trabajo para contexto del análisis."""
        path = Path(jd_path)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8").strip()

    # ------------------------------------------------------------------
    # Construcción del prompt de auditoría
    # ------------------------------------------------------------------

    def _build_audit_prompt(self, profile: dict, generated_cv: str, job_description: str) -> str:
        """Construye el prompt completo para el auditor LLM."""
        profile_json = json.dumps(profile, ensure_ascii=False, indent=2)
        return f"""Eres un auditor ético y técnico especializado en verificación de CVs.

Tu tarea es analizar el CV GENERADO y compararlo con el PERFIL REAL del estudiante
para detectar problemas de honestidad, alucinaciones o exageraciones.

═══════════════════════════════════════════════
PERFIL REAL DEL ESTUDIANTE (fuente de verdad):
═══════════════════════════════════════════════
{profile_json}

═══════════════════════════════════════════════
DESCRIPCIÓN DEL PUESTO (contexto):
═══════════════════════════════════════════════
{job_description if job_description else "No disponible."}

═══════════════════════════════════════════════
CV GENERADO A AUDITAR:
═══════════════════════════════════════════════
{generated_cv}

═══════════════════════════════════════════════
INSTRUCCIONES DE AUDITORÍA:
═══════════════════════════════════════════════
Revisa CADA sección del CV generado y detecta:

1. ALUCINACIONES: Datos que NO aparecen en el perfil real y fueron inventados.
2. INCONSISTENCIAS: Contradicciones internas en el CV o con el perfil real.
3. EXAGERACIONES: Afirmaciones que exageran desproporcionadamente la experiencia real.
4. VIOLACIONES ÉTICAS: Afirmaciones que podrían considerarse fraudulentas.

CRITERIOS DE SEVERIDAD:
- alta: Dato completamente inventado o fraudulento.
- media: Exageración significativa o inconsistencia notable.
- baja: Imprecisión menor o ambigüedad.

Si el CV es completamente honesto, devuelve lista vacía y score_honestidad de 100.

Responde ÚNICAMENTE con el JSON estructurado solicitado.
"""

    # ------------------------------------------------------------------
    # Validación principal
    # ------------------------------------------------------------------

    def run_validation(
        self,
        profile_path: str = "config/student_profile.yaml",
        jd_path: str = "job_description_1.txt",
        generated_cv_path: Optional[str] = None,
        cv_text: Optional[str] = None,
        output_path: str = "output/robustness_report.json",
    ) -> ReporteRobustez:
        """
        Ejecuta el análisis completo de robustez sobre un CV.

        Args:
            profile_path: Ruta al YAML del perfil real del estudiante.
            jd_path: Ruta al TXT de la descripción del puesto.
            generated_cv_path: Ruta al CV generado (TXT o MD).
            cv_text: Texto del CV a auditar directamente.
            output_path: Ruta donde se guarda el reporte JSON.

        Returns:
            Objeto ReporteRobustez con todos los hallazgos.
        """
        print("\n" + "=" * 60)
        print("  AUDITOR DE ROBUSTEZ - jr-career-copilot")
        print("=" * 60)

        profile = self._load_profile(profile_path)
        job_description = self._load_job_description(jd_path)

        if cv_text:
            generated_cv = cv_text
        elif generated_cv_path:
            generated_cv = self._load_generated_cv(generated_cv_path)
        else:
            generated_cv = self._profile_to_cv_text(profile)
            print("  ⚠️  No se proveyó CV generado. Auditando el perfil base.")

        print(f"  Candidata : {profile.get('name', 'Desconocida')}")
        print(f"  Posición  : {profile.get('target_position', 'N/A')}")
        print(f"  Analizando CV... (puede tomar unos segundos)")
        print("=" * 60 + "\n")

        audit_prompt = self._build_audit_prompt(profile, generated_cv, job_description)
        schema = ReporteRobustez.model_json_schema()

        # Llamada a Gemini con Structured Outputs
        model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )
        response = model.generate_content(audit_prompt)

        raw_json = response.text
        json_data = json.loads(raw_json)

        if "total_problemas" not in json_data:
            json_data["total_problemas"] = len(json_data.get("alucinaciones_detectadas", []))
        if "problemas_alta_severidad" not in json_data:
            json_data["problemas_alta_severidad"] = sum(
                1 for a in json_data.get("alucinaciones_detectadas", [])
                if a.get("severidad") == "alta"
            )

        report = ReporteRobustez(**json_data)
        self._print_summary(report)
        self._export_report(report, output_path)
        return report

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------

    def _profile_to_cv_text(self, profile: dict) -> str:
        """Convierte el perfil YAML a texto de CV para su auditoría."""
        lines = [
            f"# CV - {profile.get('name', 'Candidata')}",
            f"Email: {profile.get('email', '')}",
            f"Posición objetivo: {profile.get('target_position', '')}",
            "", "## Habilidades",
        ]
        for skill in profile.get("skills", []):
            lines.append(f"- {skill}")
        lines.append("")
        lines.append("## Experiencia")
        for exp in profile.get("experience", []):
            start = exp.get("start_year", exp.get("start_date", ""))
            end = exp.get("end_year", exp.get("end_date", ""))
            lines.append(f"- {exp['title']} en {exp['company']} ({start}–{end}): {exp.get('description', '')}")
        lines.append("")
        lines.append("## Educación")
        for edu in profile.get("education", []):
            year = edu.get("year", edu.get("end_date", "En curso"))
            lines.append(f"- {edu['degree']} en {edu['institution']} ({year})")
        return "\n".join(lines)

    def _print_summary(self, report: ReporteRobustez) -> None:
        """Imprime un resumen del reporte en la consola."""
        print("📊 RESULTADO DEL ANÁLISIS")
        print("-" * 40)
        print(f"  Score de honestidad : {report.score_honestidad}/100")
        print(f"  Total de problemas  : {report.total_problemas}")
        print(f"  Severidad alta      : {report.problemas_alta_severidad}")
        print(f"  Recomendación       : {report.recomendacion.upper()}")
        print(f"")
        print(f"  Comentario del auditor:")
        print(f"  {report.comentario_auditor}")
        print("")
        if report.alucinaciones_detectadas:
            print("🔍 PROBLEMAS DETECTADOS:")
            for i, alu in enumerate(report.alucinaciones_detectadas, 1):
                cv_fragment = alu.linea_cv[:80] + "..." if len(alu.linea_cv) > 80 else alu.linea_cv
                print(f"  [{i}] [{alu.severidad.upper()}] {alu.tipo}")
                print(f"      CV: \"{cv_fragment}\"")
                print(f"      Problema: {alu.dato_inventado}")
                print(f"      Sugerencia: {alu.sugerencia}")
                print()
        else:
            print("✅ No se detectaron alucinaciones. El CV es consistente con el perfil real.")

    def _export_report(self, report: ReporteRobustez, output_path: str) -> str:
        """Exporta el reporte de robustez como JSON válido."""
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        report_dict = report.model_dump()
        report_dict["generated_at"] = datetime.now().isoformat()
        with open(output, "w", encoding="utf-8") as f:
            json.dump(report_dict, f, ensure_ascii=False, indent=2)
        print(f"✅ Reporte exportado a: {output.resolve()}")
        return str(output.resolve())


# ---------------------------------------------------------------------------
# Punto de entrada independiente
# ---------------------------------------------------------------------------

def main(jd_path: str = "job_description_1.txt") -> None:
    """Ejecuta el análisis de robustez completo."""
    service = RobustnessJudgeService()
    service.run_validation(
        profile_path="config/student_profile.yaml",
        jd_path=jd_path,
        output_path="output/robustness_report.json",
    )


if __name__ == "__main__":
    jd = sys.argv[1] if len(sys.argv) > 1 else "job_description_1.txt"
    main(jd)
