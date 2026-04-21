import json
from typing import List, Dict, Any

FEW_SHOT_EXAMPLES = [
    {
        "keywords": ["vintage", "old", "retro", "film", "nostalgic"],
        "prompt": "Make it look like a vintage film photo.",
        "transcript": "A portrait photo of a person outdoors.",
        "plan": {
            "context_of_image": "Outdoor portrait photo. User wants vintage grade. Adjusting exposure and applying heavy vintage wash.",
            "global_edits": [
                {"node_type": "exposure_adjust", "target": "global", "params": {"value": 0.05}},
            ],
            "segment_edits": [],
            "final_touchups": [
                {"node_type": "color_grade", "target": "global", "params": {"style": "vintage", "strength": 0.35, "grain": 0.15, "warmth": 0.1}}
            ]
        }
    },
    {
        "keywords": ["cyberpunk", "neon", "sci-fi", "futuristic", "1982", "synthwave"],
        "prompt": "Make it look like a cyberpunk movie from 1982.",
        "transcript": "A city landscape at night.",
        "plan": {
            "context_of_image": "Night city landscape. Cyberpunk neon aesthetic requested. Pushing blues and pinks and dropping shadows.",
            "global_edits": [
                {"node_type": "exposure_adjust", "target": "global", "params": {"value": -0.15}},
            ],
            "segment_edits": [],
            "final_touchups": [
                {"node_type": "color_grade", "target": "global", "params": {"style": "cyberpunk", "strength": 0.4, "color_shift": [0.15, -0.05, 0.25], "vignette": 0.2}}
            ]
        }
    },
    {
        "keywords": ["remove", "erase", "delete", "clear", "hide"],
        "prompt": "Remove the trash can from the background.",
        "transcript": "A street view with a person and a trash can.",
        "plan": {
            "context_of_image": "Street view. User requests object removal. Deploying generative diffusion on the background.",
            "global_edits": [],
            "segment_edits": [
                {"segment_name": "background", "edit_type": "diffusion", "nodes": [{"node_type": "sdxl_inpaint", "target": "background", "params": {"prompt": "empty clean street, highly detailed matching background", "strength": 0.9, "guidance_scale": 7.5}}]}
            ],
            "final_touchups": []
        }
    },
    {
        "keywords": ["brighten", "face", "dark", "lighten"],
        "prompt": "Brighten up the face it's too dark.",
        "transcript": "A heavily shadowed portrait photo of a person.",
        "plan": {
            "context_of_image": "Shadowed portrait. Focus on lifting face exposure cleanly but keeping global balance.",
            "global_edits": [
                {"node_type": "exposure_adjust", "target": "global", "params": {"value": 0.08}},
            ],
            "segment_edits": [
                {"segment_name": "subject_face", "edit_type": "color_scale", "nodes": [{"node_type": "face_brightness", "target": "subject_face", "params": {"value": 0.2}}]}
            ],
            "final_touchups": []
        }
    },
    {
        "keywords": ["enhance", "upscale", "4k", "high quality", "hd", "sharp", "resolution"],
        "prompt": "Enhance the image and make it 4K HD quality.",
        "transcript": "A low quality photo of a landscape.",
        "plan": {
            "context_of_image": "Low quality landscape. Enhancing global resolution dynamically using real_esrgan.",
            "global_edits": [],
            "segment_edits": [],
            "final_touchups": [
                {"node_type": "real_esrgan", "target": "global", "params": {"scale": 2}}
            ]
        }
    }
]

def retrieve_few_shot_context(prompt: str) -> str:
    """Retrieves standard execution graphs dynamically based on user prompt keywords."""
    prompt_lower = prompt.lower()
    matches: List[Dict[str, Any]] = []
    
    for ex in FEW_SHOT_EXAMPLES:
        if any(kw in prompt_lower for kw in ex["keywords"]):
            matches.append(ex)
            
    if not matches:
        return ""
        
    context = "\n\n=== RAG: HIGH QUALITY EXECUTION EXAMPLES ===\n"
    context += "Use the following verified schemas as inspiration for how to precisely map the layout:\n"
    
    for i, match in enumerate(matches[:2]):  # Limit to top 2 to save context length
        context += f"Example {i+1}: User Prompt: '{match['prompt']}'\n"
        context += f"Ideal Output JSON:\n{json.dumps(match['plan'], indent=2)}\n\n"
        
    context += "=== END EXAMPLES ===\n"
    return context
