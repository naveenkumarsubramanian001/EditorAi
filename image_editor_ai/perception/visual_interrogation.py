from __future__ import annotations

import base64
import json
import re
import urllib.request
from dataclasses import dataclass, field

import cv2
import numpy as np

from image_editor_ai.perception.image_stats import ImageStats


@dataclass
class VisualInterrogationResult:
    lighting: str
    face_visible: bool
    background_complexity: str
    noise_level: str
    subject_count: int
    dominant_objects: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "lighting": self.lighting,
            "face_visible": self.face_visible,
            "background_complexity": self.background_complexity,
            "noise_level": self.noise_level,
            "subject_count": self.subject_count,
            "dominant_objects": self.dominant_objects,
            "questions": self.questions,
            "answers": self.answers,
        }


class VisualInterrogationAgent:
    """Question-driven visual interrogation with capped VLM calls and robust fallback."""

    def __init__(self, max_questions: int = 6) -> None:
        self.max_questions = int(np.clip(max_questions, 5, 8))

    def interrogate(
        self,
        image: np.ndarray,
        prompt: str,
        transcript_summary: str,
        image_stats: ImageStats,
    ) -> VisualInterrogationResult:
        questions = self._generate_questions(prompt=prompt, transcript_summary=transcript_summary)
        questions = questions[: self.max_questions]

        answers: list[str] = []
        for q in questions:
            answer = self._ask_vlm(image, q)
            if answer is None:
                answer = self._heuristic_answer(q, transcript_summary, image_stats)
            answers.append(answer)

        return self._aggregate(questions=questions, answers=answers, transcript_summary=transcript_summary, stats=image_stats)

    def _generate_questions(self, prompt: str, transcript_summary: str) -> list[str]:
        _ = prompt
        _ = transcript_summary
        return [
            "What type of lighting is present in the image?",
            "Is the subject face clearly visible?",
            "Is the background cluttered or simple?",
            "Does the image look noisy or grainy?",
            "How many primary subjects are visible?",
            "List the most dominant objects in the scene.",
        ]

    def _ask_vlm(self, image: np.ndarray, question: str) -> str | None:
        try:
            _, buffer = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            b64_image = base64.b64encode(buffer).decode("utf-8")
            payload = {
                "model": "llama3.2-vision:latest",
                "messages": [
                    {"role": "user", "content": question, "images": [b64_image]},
                ],
                "stream": False,
                "temperature": 0.1,
            }
            req = urllib.request.Request(
                "http://localhost:11434/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as response:
                raw = json.loads(response.read().decode("utf-8"))
            return str(raw.get("message", {}).get("content", "")).strip() or None
        except Exception:
            return None

    def _heuristic_answer(self, question: str, transcript_summary: str, stats: ImageStats) -> str:
        q = question.lower()
        t = transcript_summary.lower()

        if "lighting" in q:
            if stats.brightness_mean > 0.7:
                return "bright daylight"
            if stats.brightness_mean < 0.35:
                return "low light"
            return "balanced lighting"

        if "face" in q:
            return "yes, face likely visible" if any(k in t for k in ("portrait", "person", "face")) else "face not clearly visible"

        if "background" in q:
            return "background appears cluttered" if any(k in t for k in ("street", "city", "crowd")) else "background appears simple"

        if "noisy" in q or "grainy" in q:
            return "image appears noisy" if stats.noise_level > 0.35 else "noise is low"

        if "how many primary subjects" in q:
            if any(k in t for k in ("people", "group", "crowd")):
                return "multiple subjects"
            return "one subject"

        if "dominant objects" in q:
            if "street" in t:
                return "person, street, buildings"
            if "portrait" in t:
                return "person, face"
            return "subject, background"

        return "not sure"

    def _aggregate(
        self,
        questions: list[str],
        answers: list[str],
        transcript_summary: str,
        stats: ImageStats,
    ) -> VisualInterrogationResult:
        joined = " ".join(a.lower() for a in answers)
        transcript_l = transcript_summary.lower()

        lighting = "balanced"
        if "daylight" in joined or "bright" in joined:
            lighting = "bright daylight"
        elif "low light" in joined or "dark" in joined:
            lighting = "low light"

        face_visible = "yes" in joined and "face" in joined
        if not face_visible and any(k in transcript_l for k in ("portrait", "face", "person")):
            face_visible = True

        if "clutter" in joined or "busy" in joined:
            background_complexity = "high"
        elif "simple" in joined or "clean" in joined:
            background_complexity = "low"
        else:
            background_complexity = "moderate"

        if "noisy" in joined or stats.noise_level > 0.35:
            noise_level = "high"
        elif stats.noise_level < 0.18:
            noise_level = "low"
        else:
            noise_level = "moderate"

        subject_count = 1
        if "multiple" in joined or "crowd" in joined:
            subject_count = 2

        objects = self._extract_objects(joined)
        if not objects:
            objects = ["subject", "background"]

        return VisualInterrogationResult(
            lighting=lighting,
            face_visible=face_visible,
            background_complexity=background_complexity,
            noise_level=noise_level,
            subject_count=subject_count,
            dominant_objects=objects,
            questions=questions,
            answers=answers,
        )

    def _extract_objects(self, text: str) -> list[str]:
        tokens = re.split(r"[^a-z0-9_]+", text)
        keep = {"person", "face", "street", "building", "sky", "car", "tree", "background", "subject"}
        found: list[str] = []
        for tok in tokens:
            if tok in keep and tok not in found:
                found.append(tok)
        return found[:6]
