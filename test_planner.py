import json
from image_editor_ai.planner.planner import LocalLlamaPlannerAgent, PlannerInput
from image_editor_ai.planner.vision_transcript import VisionTranscriptExtractor
from image_editor_ai.utils.image_utils import load_image

def test_actual_image():
    image_path = "sample.png"
    try:
        img = load_image(image_path)
    except Exception as e:
        print(f"Failed to load image {image_path}: {e}")
        return
        
    print(f"Generating native VLM transcript from {image_path}...")
    extractor = VisionTranscriptExtractor()
    transcript = extractor.generate(img)
    
    prompt = "make it pop, brighten it, and add a vintage feel"
    
    # Intentionally NOT passing available_labels so we don't dry-run filter.
    # The planner will assume any segment request is syntactically valid to return.
    planner_input = PlannerInput(prompt=prompt, transcript=transcript)
    
    print(f"\n{'='*50}")
    print(f"REAL IMAGE SCENARIO: {image_path}")
    print(f"{'='*50}")
    print(f"VLM Context: {transcript.summary_text()}")
    print(f"User Prompt: '{prompt}'\n")
    
    agent = LocalLlamaPlannerAgent(use_llama_cpp=False)
    graph = agent.plan(planner_input)
    
    for i, stage in enumerate(graph.stages):
        print(f"Stage {i+1} [{stage.mode.upper()}]:")
        for op in stage.operations:
            print(f"  - Node: {op.node} | Target: {op.target}")
            print(f"    Params: {op.parameters}")

if __name__ == "__main__":
    test_actual_image()
