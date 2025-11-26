
import dataclasses
import random
from typing import Dict, Any


@dataclasses.dataclass
class Genome:
    d_v: int      # vision depth
    p_t: str      # projection type
    f_l: str      # fusion layout
    c_a: str      # cross-attn routing
    t_c: float    # token compression ratio
    m_w: str      # modality weighting strategy
    a_r: str      # attention head reallocation strategy
    a_p: str      # adapter placement pattern

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


VISION_DEPTH_CHOICES = [4, 6, 8]
PROJECTION_CHOICES = ["linear", "lowrank", "mlp"]
FUSION_LAYOUT_CHOICES = ["early", "mid", "late", "multi"]
CROSS_ROUTING_CHOICES = ["t2v", "v2t", "bi", "alt"]
COMPRESSION_CHOICES = [1.0, 0.75, 0.5, 0.25]
MODALITY_WEIGHT_CHOICES = ["scalar", "gate", "dynamic"]
ATTN_REALLOC_CHOICES = ["vision-heavy", "balanced", "text-heavy"]
ADAPTER_PLACEMENT_CHOICES = ["shallow", "middle", "deep", "sparse"]


def random_genome() -> Genome:
    return Genome(
        d_v=random.choice(VISION_DEPTH_CHOICES),
        p_t=random.choice(PROJECTION_CHOICES),
        f_l=random.choice(FUSION_LAYOUT_CHOICES),
        c_a=random.choice(CROSS_ROUTING_CHOICES),
        t_c=random.choice(COMPRESSION_CHOICES),
        m_w=random.choice(MODALITY_WEIGHT_CHOICES),
        a_r=random.choice(ATTN_REALLOC_CHOICES),
        a_p=random.choice(ADAPTER_PLACEMENT_CHOICES),
    )


def mutate_genome(genome: Genome, mutation_prob: float = 0.3) -> Genome:
    g = genome.to_dict()
    if random.random() < mutation_prob:
        g["d_v"] = random.choice(VISION_DEPTH_CHOICES)
    if random.random() < mutation_prob:
        g["p_t"] = random.choice(PROJECTION_CHOICES)
    if random.random() < mutation_prob:
        g["f_l"] = random.choice(FUSION_LAYOUT_CHOICES)
    if random.random() < mutation_prob:
        g["c_a"] = random.choice(CROSS_ROUTING_CHOICES)
    if random.random() < mutation_prob:
        g["t_c"] = random.choice(COMPRESSION_CHOICES)
    if random.random() < mutation_prob:
        g["m_w"] = random.choice(MODALITY_WEIGHT_CHOICES)
    if random.random() < mutation_prob:
        g["a_r"] = random.choice(ATTN_REALLOC_CHOICES)
    if random.random() < mutation_prob:
        g["a_p"] = random.choice(ADAPTER_PLACEMENT_CHOICES)
    return Genome(**g)


def crossover(parent_a: Genome, parent_b: Genome) -> Genome:
    data = {}
    for field in dataclasses.fields(Genome):
        name = field.name
        data[name] = getattr(parent_a, name) if random.random() < 0.5 else getattr(parent_b, name)
    return Genome(**data)
