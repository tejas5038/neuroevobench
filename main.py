
import argparse
import yaml
import torch

from neuroevobench.evolution import EvolutionRunner
from neuroevobench.benchmark.datasets import build_synthetic_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description="Toy NeuroEvoBench Runner")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to YAML config.")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg.get("device", "cpu"))
    print(f"[NeuroEvoBench] Using device: {device}")

    train_loader, val_loader = build_synthetic_dataloaders(cfg)

    runner = EvolutionRunner(cfg, train_loader, val_loader, device)
    best = runner.run()

    print("\n=== Best Genomes (Top-K) ===")
    for i, (fitness, genome) in enumerate(best):
        print(f"Rank {i+1}: fitness={fitness:.4f}, genome={genome}")


if __name__ == "__main__":
    main()
