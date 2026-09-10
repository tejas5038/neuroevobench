# NeuroEvoBench

A lightweight, runnable reference implementation for experimenting with **neuroevolution-style search over multimodal model configurations**.

The repository is designed to make the core research ideas easy to inspect and extend without requiring a large compute environment. It includes the main building blocks for representing candidate architectures, constructing token-flow configurations, running an evolutionary loop, and evaluating candidate solutions through a compact benchmark pipeline.

## What this repository demonstrates

- **Genome representation** for candidate model/configuration choices
- **Token-flow-style construction** of candidate multimodal pipelines
- **Evolutionary search loop** for exploring candidate configurations
- **Benchmark and training pipeline** that can run in a lightweight environment
- **Extension points** for real datasets and production model backbones

## Design goals

The implementation intentionally prioritizes clarity and reproducibility:

- runnable on a CPU or a single GPU
- modular enough to replace toy components with real models
- small enough for researchers and developers to understand end to end
- structured to support follow-on experiments and ablations

## Extending the reference implementation

The current implementation can be adapted to use datasets such as COCO, Flickr30k, or VQAv2 and model families such as CLIP or BLIP by replacing the lightweight reference components with task-specific data and model integrations.

## Quick start

```bash
git clone https://github.com/tejas5038/neuroevobench.git
cd neuroevobench

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On Windows:

```powershell
.venv\Scripts\activate
```

## Project status

This repository is a **research reference implementation**, not a packaged production library. Its purpose is to make the experimental architecture and search workflow inspectable, runnable, and easy to extend.

## Author

**Tejas Pravinbhai Patel**  
AI, distributed systems, and cloud engineering  
GitHub: [@tejas5038](https://github.com/tejas5038)
