> **Experimental research toolkit.** The [current research status](../docs/RESEARCH_STATUS.md) supersedes older completion and validation language. For the working planning service, see [web/](../web/README.md).

# Hierarchical Dendritic Forest Management (HDFM) Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

**A computational framework for entropy-minimizing corridor network optimization with backwards climate adaptation.**

This repository provides reference implementations of the algorithms and methods described in:

> Hart, J. (2024). "Hierarchical Dendritic Forest Management: A Vision for Technology-Enabled Landscape Conservation." *EcoEvoRxiv*. [Preprint]

## Overview

Forest corridor networks are critical for biodiversity conservation and climate adaptation, yet remain underimplemented due to complexity and cost. HDFM addresses this through:

- **Information-theoretic optimization**: Formulates corridor design as entropy minimization
- **Dendritic network topology**: Proves tree structures minimize landscape entropy
- **Backwards climate optimization**: Designs from 2100 projections to present implementation
- **Technology integration**: Leverages AI, GPS geofencing, and satellite monitoring

This framework enables passive, automated corridor establishment at unprecedented scale and minimal cost.

## ⚙️ Implementation Status

**Current Version:** 0.2.0 (Comprehensive Feature Release)
**Paper Coverage:** ~90-95% of features fully implemented

The framework now ships with the complete entropy toolchain described in the paper, including backwards optimization, allocation-constrained width tuning, species-aware width responses, full island model genetics (Nₑ), and comprehensive robustness analysis with strategic loops. [Corrected 2026-10-30: the manuscript's topology table, Table 3 and the values in Figures 1-4 do not reproduce from this code; see [the erratum](../docs/HDFM_MANUSCRIPT_ERRATUM.md).]

**What Works Now (0.2.0):**
- ✅ Dendritic network (MST) optimization
- ✅ Width-aware entropy framework (`H_mov`, penalties, and φ(w))
- ✅ Dual entropy formulations (`H_total`, `H_rate`)
- ✅ Landscape allocation constraints (20–30% budgets)
- ✅ Width optimization algorithms (see `WidthOptimizer`)
- ✅ Alternative topology comparisons & Monte Carlo validation
- ✅ Backwards climate optimization workflow
- ✅ Species-specific parameter library (Table 2 from paper)
- ✅ Full effective population size (Nₑ) with island model genetics
- ✅ Robustness analysis with looped topologies and redundancy scoring
- ✅ Pareto frontier analysis (entropy vs. robustness tradeoffs)
- ✅ Genetic viability assessment (50/500 rule)

Refer to [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md) for detailed feature status and practical workarounds, and [`PAPER_IMPLEMENTATION_REVIEW.md`](PAPER_IMPLEMENTATION_REVIEW.md) for the paper-to-code crosswalk.

## Key Features

- 🌲 **Landscape entropy calculation** with movement, connectivity, and topology terms
- 🔀 **Dendritic network construction** via minimum spanning trees
- ⏮️ **Backwards optimization algorithm** for climate-adaptive corridor design
- 🧬 **Genetic population dynamics** with full Nₑ tracking using island model
- 🔒 **Robustness analysis** with looped topologies, redundancy scoring, and failure probability
- 📊 **Synthetic landscape validation** reproducing paper results
- 📈 **Comparative topology analysis** (Gabriel graphs, Delaunay, k-NN, etc.)
- 🎨 **Visualization tools** for networks, entropy landscapes, and optimization traces

## Installation

```bash
# Clone repository
git clone https://github.com/jdhart81/hdfm-framework.git
cd hdfm-framework

# Install runtime dependencies
pip install -r requirements.txt

# Optional: install docs/tests/tooling extras
pip install -r requirements-dev.txt

# Install package in editable mode
pip install -e .
```

`requirements.txt` now contains only the runtime dependencies needed to use the framework. Use `requirements-dev.txt` when you want the full testing, documentation, and linting toolchain.

## Quick Start

### Generate and optimize a synthetic landscape

```python
from hdfm import SyntheticLandscape, DendriticOptimizer, calculate_entropy

# Create 15-patch landscape
landscape = SyntheticLandscape(n_patches=15, extent=10000)

# Build dendritic network (MST)
optimizer = DendriticOptimizer(landscape)
network = optimizer.build_dendritic_network()

# Calculate landscape entropy
H_total, H_components = calculate_entropy(landscape, network)
print(f"Total entropy: {H_total:.3f}")
print(f"Movement entropy: {H_components['H_mov']:.3f}")
```

### Run backwards climate optimization

```python
from hdfm import BackwardsOptimizer, ClimateScenario

# Define climate trajectory
scenario = ClimateScenario(
    years=[2025, 2050, 2075, 2100],
    temperature_changes=[0, 1.5, 2.5, 3.5],  # °C
    precipitation_changes=[0, -5, -10, -15]  # %
)

# Optimize backwards from 2100
optimizer = BackwardsOptimizer(landscape, scenario)
corridor_sequence = optimizer.optimize()

# Get present-day implementation plan
current_network = corridor_sequence[0]
```

### Use species-specific parameters

```python
from hdfm import SPECIES_GUILDS, print_guild_summary

# View all available species guilds (Table 2 from paper)
print_guild_summary()

# Get species-specific parameters
small_mammals = SPECIES_GUILDS['small_mammals']
large_carnivores = SPECIES_GUILDS['large_carnivores']

# Calculate movement success at different corridor widths
print(f"Small mammals at 150m: {small_mammals.movement_success(150):.2%}")
print(f"Large carnivores at 350m: {large_carnivores.movement_success(350):.2%}")

# Find required width for target success
width = small_mammals.required_width_for_success(0.85)
print(f"Width for 85% success: {width:.0f}m")

# Available guilds: 'small_mammals', 'medium_mammals',
#                  'large_carnivores', 'long_lived'
```

### Calculate effective population size (Nₑ)

```python
from hdfm import (
    calculate_effective_population_size,
    check_genetic_viability,
    SPECIES_GUILDS
)

# Assign populations to patches
for patch in landscape.patches:
    patch.population = patch.area * 10.0 * patch.quality

# Define corridor widths
corridor_widths = {edge: 150.0 for edge in network.edges}

# Calculate Nₑ using island model
guild = SPECIES_GUILDS['medium_mammals']
Ne, components = calculate_effective_population_size(
    landscape, network.edges, corridor_widths,
    dispersal_scale=8300.0,  # 8.3 km
    alpha=0.12,
    species_guild=guild
)

print(f"Effective population size: Nₑ = {Ne:.1f}")
print(f"Total census population: N = {components['N_total']:.1f}")

# Check genetic viability
viable, threshold, message = check_genetic_viability(Ne, species_guild=guild)
print(f"Genetic viability: {message}")
```

### Analyze network robustness

```python
from hdfm import (
    calculate_robustness_metrics,
    add_strategic_loops,
    pareto_frontier_analysis
)

# Analyze MST robustness
metrics_mst = calculate_robustness_metrics(landscape, network.edges)
print(f"MST - ρ₂: {metrics_mst.two_edge_connectivity:.3f}")
print(f"MST - P_fail: {metrics_mst.failure_probability:.3f}")

# Add strategic loops to improve robustness
edges_robust = add_strategic_loops(
    landscape, network.edges,
    n_loops=5,
    criterion='betweenness'
)

# Analyze improved robustness
metrics_robust = calculate_robustness_metrics(landscape, edges_robust)
print(f"With loops - ρ₂: {metrics_robust.two_edge_connectivity:.3f}")
print(f"With loops - P_fail: {metrics_robust.failure_probability:.3f}")

# Explore entropy-robustness tradeoff
results = pareto_frontier_analysis(landscape, max_loops=10)
print(f"Pareto-optimal configurations: {len(results['pareto_points'])}")
```

### Reproduce paper validation

```python
from examples.synthetic_landscape_validation import run_full_validation

# Runs 100 iterations comparing 5 network topologies
# Outputs: entropy distributions, convergence plots, statistical tests
results = run_full_validation(n_landscapes=100, n_patches=15)
```

## Core Algorithms

### Entropy Minimization

Landscape entropy is formulated as:

```
H(L) = H_mov + λ₁·C(L) + λ₂·F(L) + λ₃·D(L)
```

Where:
- `H_mov`: Movement entropy from cost-based dispersal kernel
- `C(L)`: Connectivity constraint (ensures N_e > 500)
- `F(L)`: Forest topology penalty (favors dendritic structure)
- `D(L)`: Disturbance response time penalty

**Implementation**: `hdfm/entropy.py`

### Dendritic Network Construction

Minimum spanning tree (MST) algorithm finds the minimum-entropy connected network:

```python
def build_dendritic_network(landscape):
    """
    Construct dendritic corridor network via MST.
    
    Invariants:
    - Network is connected (all patches reachable)
    - Network is acyclic (tree structure, no loops)
    - Total corridor length is minimized
    - Entropy H(dendritic) ≤ H(alternative) for any alternative topology
    """
    # Kruskal's algorithm with entropy-weighted edges
    edges = compute_edge_costs(landscape)
    mst = kruskal_mst(edges)
    return DendriticNetwork(mst)
```

**Complexity**: O(n² log n) for n patches

**Implementation**: `hdfm/network.py`

### Backwards Optimization

Works from desired 2100 state to present implementation:

```python
def backwards_optimize(landscape, climate_trajectory):
    """
    Optimize corridor network via backwards iteration.
    
    Invariants:
    - Maintains connectivity at each time step
    - Minimizes entropy at 2100 target state
    - Converges within max_iterations
    - Each corridor appears at optimal establishment time
    """
    # Initialize at 2100 with desired connectivity
    network_2100 = initialize_target_network(landscape, climate_trajectory[-1])
    
    # Work backwards to present
    corridor_schedule = []
    for t in reversed(climate_trajectory):
        network_t = optimize_network_at_time(network_2100, landscape, t)
        corridor_schedule.insert(0, network_t)
    
    return corridor_schedule
```

**Implementation**: `hdfm/optimization.py`

## Validation Results

Synthetic landscapes only; nothing here is field-validated. An earlier version of this section showed a table (MST 2.28 ± 0.04, Gabriel +25.9%, ...) that was copied from the manuscript and was never produced by this code. The table below is what the code gives, regenerated by

```sh
MPLBACKEND=Agg python examples/reproduce_topology_table.py --tree-checks --out-dir results
```

for 100 landscapes of 15 patches in the design the manuscript states (100 km × 100 km, α = 0.1 km⁻¹, seeds 42–141). Local choice entropy is the per-patch Shannon entropy of normalized neighbour weights, averaged over patches (mean ± SE):

| Network | Local choice entropy (nats) | vs. MST | Total length (km) |
|---|---|---|---|
| **Dendritic (MST)** | **0.423 ± 0.004** | — | 261 |
| Relative neighbourhood graph | 0.490 ± 0.007 | +15.9% | 314 |
| Gabriel graph | 0.712 ± 0.009 | +68.3% | 517 |
| k-nearest neighbours (k = 3) | 0.981 ± 0.007 | +131.9% | 706 |
| Delaunay triangulation | 1.023 ± 0.008 | +141.7% | 1,076 |
| MST + 3 loops | 0.443 ± 0.005 | +4.7% | 477 |

All differences from the MST: paired t-test p < 1e-10. The MST scores lower mainly because a tree has the fewest corridors per patch. It is not the minimum-entropy tree: a star scores lower in every landscape, and 99.5% of random spanning trees score lower. Full output, including the composite score, entropy rate and the loop table, is in [results/topology_table.md](results/topology_table.md); what it means for the manuscript is in [the erratum](../docs/HDFM_MANUSCRIPT_ERRATUM.md).

The convergence and climate-resilience figures previously stated here ("converges within 50 iterations", "15-20% higher connectivity under 2100 scenarios") have no script in this repository that produces them and are withdrawn until one does.

The package's composite-score comparison (10 km default landscapes): `python examples/synthetic_landscape_validation.py`; expected output is in [QUICKSTART.md](QUICKSTART.md).

## Repository Structure

```
hdfm-framework/
├── hdfm/                          # Core package
│   ├── landscape.py               # Landscape representation and graph construction
│   ├── species.py                 # Species-specific parameters (NEW in v0.1.0)
│   ├── entropy.py                 # Entropy calculations (H_mov, C, F, D terms)
│   ├── network.py                 # Network topology algorithms (MST, alternatives)
│   ├── optimization.py            # Backwards optimization algorithm
│   ├── validation.py              # Empirical validation tools
│   └── visualization.py           # Plotting and visualization
├── examples/                      # Runnable demonstrations
│   ├── synthetic_landscape_validation.py
│   ├── backwards_optimization_demo.py
│   ├── entropy_comparison.py
│   └── climate_scenarios.py
├── tests/                         # Unit tests with invariant verification
│   ├── test_entropy.py
├── PAPER_IMPLEMENTATION_REVIEW.md # Detailed gap analysis (NEW)
├── KNOWN_LIMITATIONS.md           # Implementation status & roadmap (NEW)
├── README.md                      # This file
├── QUICKSTART.md                  # 5-minute getting started guide
├── CONTRIBUTING.md                # Contribution guidelines
└── requirements.txt               # Python dependencies
│   ├── test_network.py
│   └── test_optimization.py
├── docs/                          # Extended documentation
│   ├── theory_overview.md
│   ├── algorithm_details.md
│   └── implementation_guide.md
└── data/                          # Example datasets
    └── example_landscapes/
```

## Implementation Technologies

The framework is designed for integration with:

- **AI/ML**: Landscape analysis, pattern recognition, corridor identification
- **GPS Geofencing**: Automated exclusion zones on forestry equipment
- **Satellite Monitoring**: Sentinel-2, Landsat, Planet for verification
- **Cloud Computing**: Scalable optimization for large landscapes (100+ patches)

See `docs/implementation_guide.md` for details.

## Requirements

- Python 3.8+
- NumPy >= 1.20
- SciPy >= 1.7
- NetworkX >= 2.6
- Matplotlib >= 3.3
- scikit-learn >= 0.24

See `requirements.txt` for complete dependencies.

## Citation

If you use this framework in your research, please cite:

```bibtex
@article{hart2024hdfm,
  title={Hierarchical Dendritic Forest Management: A Vision for Technology-Enabled Landscape Conservation},
  author={Hart, Justin},
  journal={EcoEvoRxiv},
  year={2024},
  doi={[preprint DOI]}
}
```

## Contributing

Contributions welcome! Areas of particular interest:

- **Empirical validation**: Real-world landscape testing
- **Climate model integration**: Coupling with species distribution models
- **Genetic connectivity**: Integration with landscape genetics simulations
- **Cost-benefit analysis**: Economic modeling of implementation pathways
- **Technology integration**: GPS API, satellite data pipelines

See `CONTRIBUTING.md` for guidelines.

## License

MIT License - see `LICENSE` file for details.

## Contact

**Justin Hart**  
Viridis North LLC  
viridisnorthllc@gmail.com

## Acknowledgments

This framework builds on foundational work in:
- Graph-theoretic landscape connectivity (Urban et al. 2009)
- Circuit theory and least-cost paths (McRae et al. 2008)
- Systematic conservation planning (Margules & Pressey 2000)
- TRIAD forest management (Seymour & Hunter 1999)

## Future Directions

Priority development areas:

1. **Real landscape validation**: Test on actual forest management units
2. **Species-specific parameterization**: Dispersal kernels for focal taxa
3. **Economic optimization**: Joint optimization of production + conservation
4. **Multi-objective frameworks**: Timber, carbon, water, biodiversity
5. **Real-time monitoring**: Automated satellite change detection pipelines

See `docs/roadmap.md` for detailed development plan.

---

**Status**: Research software | **Version**: 0.2.0 | **Last updated**: November 2024
