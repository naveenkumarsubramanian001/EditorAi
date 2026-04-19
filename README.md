# Image Editor AI

Modular, node-graph AI image editing pipeline.

## Goals
- Replaceable model stages (planner, segmentation, enhancer, discriminator)
- Node-based image editing graph (serial + parallel)
- Hierarchical segmentation tree for targeted edits
- Lightweight local-first stubs for rapid development

## Current Status
This scaffold implements architecture and stubs, not heavy production models.

## Quick Start
1. Create virtual environment and install dependencies:

   pip install -r requirements.txt

2. Run demo pipeline:

   python -m image_editor_ai.api.run_editor \
     --image_path path/to/image.jpg \
     --prompt "make it look vintage, blur background, brighten face"

Output image is saved under outputs/.

## Project Layout
See package folders under image_editor_ai/.
