from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SceneRelation:
    subject: str
    relation: str
    obj: str


@dataclass
class SceneGraph:
    relations: list[SceneRelation] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "relations": [
                {
                    "subject": rel.subject,
                    "relation": rel.relation,
                    "object": rel.obj,
                }
                for rel in self.relations
            ]
        }


class SceneGraphBuilder:
    """Optional lightweight scene graph derived from transcript text and labels."""

    def build(self, transcript_text: str, available_labels: list[str]) -> SceneGraph:
        text = (transcript_text or "").lower()
        labels = set(available_labels or [])
        relations: list[SceneRelation] = []

        if "person" in text and any(lbl in labels for lbl in ("clothes", "tshirt", "subject_clothing")):
            relations.append(SceneRelation(subject="person", relation="wearing", obj="clothing"))

        if "street" in text:
            relations.append(SceneRelation(subject="person", relation="standing_on", obj="street"))

        if "sky" in text and any(lbl in labels for lbl in ("background", "sky")):
            relations.append(SceneRelation(subject="sky", relation="above", obj="buildings"))

        return SceneGraph(relations=relations)
