
from typing import List, Tuple, Dict, Any
import random
import torch

from neuroevobench.genome import Genome, random_genome, mutate_genome, crossover
from neuroevobench.benchmark.evaluation import evaluate_genome


class EvolutionRunner:
    def __init__(self, cfg: Dict[str, Any], train_loader, val_loader, device: torch.device):
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        s = cfg["search"]
        self.population_size = s["population_size"]
        self.num_generations = s["num_generations"]
        self.tournament_size = s["tournament_size"]
        self.num_elites = s["num_elites"]

    def _init_population(self) -> List[Genome]:
        return [random_genome() for _ in range(self.population_size)]

    def _tournament_select(self, population: List[Genome], fitnesses: List[float]) -> Genome:
        indices = random.sample(range(len(population)), self.tournament_size)
        best_idx = max(indices, key=lambda i: fitnesses[i])
        return population[best_idx]

    def run(self) -> List[Tuple[float, Genome]]:
        population = self._init_population()
        fitnesses = [0.0 for _ in population]

        for gen in range(self.num_generations):
            print(f"\n=== Generation {gen+1}/{self.num_generations} ===")
            # Evaluate all genomes
            for i, genome in enumerate(population):
                print(f"Evaluating genome {i+1}/{len(population)}: {genome}")
                fitness, metrics = evaluate_genome(genome, self.cfg, self.train_loader, self.val_loader, self.device)
                fitnesses[i] = fitness
                print(f"  fitness={fitness:.4f}, metrics={metrics}")

            # Elitism
            ranked = sorted(zip(fitnesses, population), key=lambda x: x[0], reverse=True)
            elites = [g for (_, g) in ranked[: self.num_elites]]
            print(f"Top fitness in gen {gen+1}: {ranked[0][0]:.4f}")

            # Create next population
            new_population: List[Genome] = elites.copy()
            while len(new_population) < self.population_size:
                parent_a = self._tournament_select(population, fitnesses)
                parent_b = self._tournament_select(population, fitnesses)
                child = crossover(parent_a, parent_b)
                child = mutate_genome(child, mutation_prob=0.4)
                new_population.append(child)

            population = new_population
            fitnesses = [0.0 for _ in population]

        # Final evaluation of population
        print("\n=== Final Evaluation ===")
        for i, genome in enumerate(population):
            print(f"Final eval genome {i+1}/{len(population)}: {genome}")
            fitness, metrics = evaluate_genome(genome, self.cfg, self.train_loader, self.val_loader, self.device)
            fitnesses[i] = fitness
            print(f"  fitness={fitness:.4f}, metrics={metrics}")

        ranked = sorted(zip(fitnesses, population), key=lambda x: x[0], reverse=True)
        return ranked[: self.num_elites]
