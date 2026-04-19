from __future__ import annotations

from image_editor_ai.core.types import GraphSpec, GraphStage, OperationSpec
from image_editor_ai.planner.schema_validation import EditGraphSchemaValidator


def test_schema_validator_accepts_valid_payload() -> None:
    validator = EditGraphSchemaValidator()
    payload = {
        "nodes": [
            {"node_type": "denoise", "target": "global", "params": {}},
            {"node_type": "background_blur", "target": "background", "params": {"kernel": 11}},
        ],
        "execution_graph": ["denoise", {"parallel": ["background_blur"]}],
    }

    valid, err = validator.validate(payload)
    assert valid, err


def test_schema_roundtrip_graph_spec() -> None:
    validator = EditGraphSchemaValidator()
    graph = GraphSpec(
        stages=[
            GraphStage(mode="serial", operations=[OperationSpec(node="denoise", target="global", parameters={})]),
            GraphStage(
                mode="parallel",
                operations=[
                    OperationSpec(node="face_brightness", target="subject_face", parameters={"value": 20}),
                    OperationSpec(node="background_blur", target="background", parameters={"kernel": 21}),
                ],
            ),
        ]
    )

    payload = validator.from_graph_spec(graph)
    valid, err = validator.validate(payload)
    assert valid, err

    rebuilt = validator.to_graph_spec(payload)
    assert len(rebuilt.stages) == 2
    assert rebuilt.stages[0].operations[0].node == "denoise"
    assert rebuilt.stages[1].mode == "parallel"


def test_schema_validator_rejects_invalid_payload() -> None:
    validator = EditGraphSchemaValidator()
    invalid_payload = {
        "nodes": [{"node_type": "denoise"}],
        "execution_graph": "denoise",
    }

    valid, err = validator.validate(invalid_payload)
    assert not valid
    assert err is not None
