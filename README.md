
# NeuroEvoBench 

This is a **lightweight, fully runnable reference implementation** of the ideas
described in the *NeuroEvoBench* paper draft. It is designed to be:

- Simple enough to run on a single GPU / CPU.
- Structurally aligned with the paper (genome, token-flow–style builder,
  evolutionary loop, benchmark, training pipeline).
- Easy to extend with real datasets (COCO, Flickr30k, VQAv2) and real
  backbones (CLIP, BLIP, etc.) later.


## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```
