"""
mock_interview.py - Simulador interactivo de entrevista técnica con Gemini.

Usa Google GenAI SDK con multi-turn chat (Chat Memory) para simular un
reclutador técnico que hace preguntas contextuales basadas en el CV y la
descripción de trabajo (JD). Máximo 7 preguntas, luego cierra con feedback.
"""

import os
import sys
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

import google.generativeai as genai
import yaml


# ---------------------------------------------------------------------------
# Modelos de datos simples
# ---------------------------------------------------------------------------

class InterviewSession:
    """Almacena el estado de una sesión de entrevista."""

    def __init__(self, candidate_name: str, job_title: str):
        self.candidate_name: str = candidate_name
        self.job_title: str = job_title
        self.messages: list[dict] = []
        self.question_count: int = 0
        self.max_questions: int = 7
        self.started_at: str = datetime.now().isoformat()
        self.finished: bool = False
        self.final_feedback: str = ""

    def add_exchange(self, role: str, text: str) -> None:
        """Registra un turno en el historial de mensajes."""
        self.messages.append({"role": role, "text": text})

    def to_transcript(self) -> str:
        """Genera la transcripción en formato Markdown."""
        lines = [
            f"# Transcripción de Entrevista Técnica",
            f"",
            f"**Candidata:** {self.candidate_name}",
            f"**Posición:** {self.job_title}",
            f"**Fecha:** {self.started_at[:10]}",
            f"**Preguntas realizadas:** {self.question_count}",
            f"",
            f"---",
            f"",
        ]
        for msg in self.messages:
            role_label = "🤖 **Entrevistador**" if msg["role"] == "model" else "👤 **Candidata**"
            lines.append(f"### {role_label}")
            lines.append(f"")
            lines.append(msg["text"])
            lines.append(f"")
            lines.append(f"---")
            lines.append(f"")

        if self.final_feedback:
            lines.append(f"## Feedback Final")
            lines.append(f"")
            lines.append(self.final_feedback)

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Servicio principal
# ---------------------------------------------------------------------------

class MockInterviewService:
    """
    Simulador de entrevista técnica usando Gemini con memoria de chat.

    El entrevistador solo hace preguntas sobre tecnologías mencionadas en
    el CV y en la descripción del trabajo. Máximo 7 preguntas, luego
    cierra con feedback estructurado.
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
        self.model_name: str = "gemini-2.5-flash"
        self.session: Optional[InterviewSession] = None

    # ------------------------------------------------------------------
    # Carga de datos
    # ------------------------------------------------------------------

    def _load_profile(self, profile_path: str) -> dict:
        """Carga y devuelve el perfil del estudiante desde YAML."""
        path = Path(profile_path)
        if not path.exists():
            raise FileNotFoundError(f"Perfil no encontrado: {profile_path}")
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _load_job_description(self, jd_path: str) -> str:
        """Carga y devuelve la descripción de trabajo desde TXT."""
        path = Path(jd_path)
        if not path.exists():
            raise FileNotFoundError(f"Descripción de trabajo no encontrada: {jd_path}")
        return path.read_text(encoding="utf-8").strip()

    def _build_system_instruction(self, profile: dict, job_description: str) -> str:
        """Construye el system prompt para el entrevistador."""
        skills = ", ".join(profile.get("skills", []))

        experience_text = ""
        for exp in profile.get("experience", []):
            start = exp.get("start_year", exp.get("start_date", ""))
            end = exp.get("end_year", exp.get("end_date", ""))
            desc = exp.get("description", "")
            experience_text += f"- {exp['title']} en {exp['company']} ({start}–{end}): {desc}\n"

        education_text = ""
        for edu in profile.get("education", []):
            year = edu.get("year", edu.get("end_date", "En curso"))
            education_text += f"- {edu['degree']} en {edu['institution']} ({year})\n"

        return f"""Eres un reclutador técnico senior realizando una entrevista de trabajo.

PERFIL DE LA CANDIDATA:
- Nombre: {profile.get('name', 'Candidata')}
- Posición objetivo: {profile.get('target_position', 'Backend Developer')}
- Habilidades: {skills}
- Experiencia:
{experience_text}
- Educación:
{education_text}

DESCRIPCIÓN DEL PUESTO AL QUE APLICA:
{job_description}

REGLAS ESTRICTAS:
1. SOLO haz preguntas sobre tecnologías o experiencias del CV o del JD.
2. NO inventes tecnologías que no estén mencionadas.
3. Haz máximo 7 preguntas en total.
4. Después de la pregunta 7, da feedback estructurado con:
   - Puntos fuertes demostrados
   - Áreas de mejora
   - Recomendación final (Avanzar / Considerar / No avanzar)
5. Sé profesional, directo y constructivo.
6. Empieza presentándote brevemente y haciendo la primera pregunta técnica.
7. Responde siempre en español.
"""

    # ------------------------------------------------------------------
    # Ejecución de la entrevista
    # ------------------------------------------------------------------

    def run_interactive(
        self,
        profile_path: str = "config/student_profile.yaml",
        jd_path: str = "job_description_1.txt",
    ) -> InterviewSession:
        """
        Ejecuta la sesión de entrevista en modo interactivo (terminal).

        Args:
            profile_path: Ruta al YAML del perfil del estudiante.
            jd_path: Ruta al TXT con la descripción de trabajo.

        Returns:
            La sesión de entrevista con el historial completo.
        """
        profile = self._load_profile(profile_path)
        job_description = self._load_job_description(jd_path)
        job_title = self._extract_job_title(job_description)

        self.session = InterviewSession(
            candidate_name=profile.get("name", "Candidata"),
            job_title=job_title,
        )

        system_instruction = self._build_system_instruction(profile, job_description)

        # Crear modelo con system instruction y chat con memoria
        model = genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=system_instruction,
        )
        chat = model.start_chat(history=[])

        print("\n" + "=" * 60)
        print("  SIMULADOR DE ENTREVISTA TÉCNICA - jr-career-copilot")
        print("=" * 60)
        print(f"  Candidata : {self.session.candidate_name}")
        print(f"  Posición  : {job_title}")
        print(f"  Máx. preguntas: {self.session.max_questions}")
        print("=" * 60)
        print("  Escribe 'salir' en cualquier momento para terminar.")
        print("=" * 60 + "\n")

        # Primera respuesta del entrevistador
        opening_prompt = "Inicia la entrevista presentándote brevemente y haciendo la primera pregunta técnica."
        response = chat.send_message(opening_prompt)
        interviewer_text = response.text
        self.session.add_exchange("model", interviewer_text)
        self.session.question_count += 1
        print(f"🤖 Entrevistador:\n{interviewer_text}\n")

        # Bucle principal
        while self.session.question_count < self.session.max_questions and not self.session.finished:
            user_input = input("👤 Tú: ").strip()

            if user_input.lower() in ("salir", "exit", "quit"):
                print("\n[Entrevista finalizada por el usuario.]\n")
                self.session.finished = True
                break

            if not user_input:
                continue

            self.session.add_exchange("user", user_input)

            # En la última pregunta pedir feedback
            is_last = self.session.question_count >= self.session.max_questions - 1
            if is_last:
                user_input += "\n\n(Esta fue la última respuesta. Ahora da el feedback final estructurado con puntos fuertes, áreas de mejora y recomendación.)"

            response = chat.send_message(user_input)
            interviewer_text = response.text
            self.session.add_exchange("model", interviewer_text)
            self.session.question_count += 1
            print(f"\n🤖 Entrevistador:\n{interviewer_text}\n")

            # Detectar si el modelo ya cerró con feedback
            feedback_keywords = ["puntos fuertes", "recomendación", "feedback", "no avanzar", "avanzar", "áreas de mejora"]
            if any(kw in interviewer_text.lower() for kw in feedback_keywords):
                self.session.final_feedback = interviewer_text
                self.session.finished = True

        if not self.session.finished:
            response = chat.send_message(
                "La entrevista ha concluido. Por favor da el feedback final estructurado."
            )
            feedback_text = response.text
            self.session.add_exchange("model", feedback_text)
            self.session.final_feedback = feedback_text
            self.session.finished = True
            print(f"\n🤖 Entrevistador:\n{feedback_text}\n")

        print("\n" + "=" * 60)
        print("  ENTREVISTA FINALIZADA")
        print("=" * 60 + "\n")
        return self.session

    def _extract_job_title(self, job_description: str) -> str:
        """Extrae el título del puesto de las primeras líneas del JD."""
        for line in job_description.splitlines():
            line = line.strip()
            if line:
                return line[:80]
        return "Posición sin título"

    # ------------------------------------------------------------------
    # Exportación
    # ------------------------------------------------------------------

    def export_transcript(
        self,
        session: Optional[InterviewSession] = None,
        output_path: str = "output/interview_transcript.md",
    ) -> str:
        """
        Exporta la transcripción de la sesión a un archivo Markdown.

        Args:
            session: Sesión a exportar. Si es None, usa self.session.
            output_path: Ruta del archivo de salida.

        Returns:
            Ruta absoluta del archivo generado.
        """
        target_session = session or self.session
        if target_session is None:
            raise ValueError("No hay sesión activa. Ejecuta run_interactive() primero.")

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        transcript = target_session.to_transcript()
        output.write_text(transcript, encoding="utf-8")
        print(f"✅ Transcripción exportada a: {output.resolve()}")
        return str(output.resolve())


# ---------------------------------------------------------------------------
# Punto de entrada independiente
# ---------------------------------------------------------------------------

def main(jd_path: str = "job_description_1.txt") -> None:
    """Ejecuta el simulador de entrevista completo."""
    service = MockInterviewService()
    session = service.run_interactive(
        profile_path="config/student_profile.yaml",
        jd_path=jd_path,
    )
    service.export_transcript(session)


if __name__ == "__main__":
    jd = sys.argv[1] if len(sys.argv) > 1 else "job_description_1.txt"
    main(jd)
