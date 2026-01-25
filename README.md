# Thesis code - Binary Time Series Analysis Pipeline

A modular Python pipeline for analysing binary time series data through feature selection, clustering, and Automatic Lifestate Identification.

## Overview

This pipeline implements a three-stage analysis workflow for binary time series data:

1. **Feature Selection (SSS)** - Identifies informative features using the segmentation sensitivity score metric
2. **Feature Clustering** - Groups features with similar temporal dynamics using facility location optimisation
3. **Temporal Segmentation (ALI)** - Discovers temporal patterns and changepoints within feature clusters

The pipeline includes a posthoc Markov chain analysis for trajectory exploration and visualisation through lifestate space.

## Key Features

- **Multi-individual support** - Handles concatenated time series from multiple individuals
- **Automatic parameter selection** - Log-gap method for feature selection
- **Model merging** - Post-processing to consolidate similar behavioural states (for simplification in commercial use-cases)
- **Markov analysis** - Standard and multi-length Markov chains with spanning tree visualisation
- **Pattern exploration** - Systematic search and visualisation of behavioural trajectories

## Requirements

```
numpy
pandas
matplotlib
seaborn
ruptures
submodlib
networkx
```

## Quick Start

```python
from pipeline_functions import BinaryTimeSeriesPipeline
import pandas as pd
import numpy as np

# Load data
df = pd.read_csv('data.csv')
data = np.array(df)

# Define person start indices (for multi-individual data)
psi = [0, 1000, 2500]  # Example: 3 individuals

# Create pipeline
pipeline = BinaryTimeSeriesPipeline(data, seed=42, person_start_indices=psi)

# Run full pipeline
results = pipeline.run_full_pipeline(n_clusters=5)
```

## Pipeline Components

### 1. Feature Selection

```python
selected = pipeline.select_features(mode='auto', n_random_segs=50)
```

Options:
- `mode='auto'` - Automatic selection via log-gap method
- `mode='fixed'` - Select top k features

### 2. Feature Clustering

```python
clusters = pipeline.cluster_features(n_clusters=5)
```

Uses facility location optimisation to identify representative features and group similar features.

### 3. Temporal Segmentation

```python
segmentations = pipeline.segment_clusters(
    segments_lower=2,
    segments_upper=12,
    classes_lower=2,
    classes_upper=8,
    min_size=5,
    filter_threshold=1,
    merge_similar_models=True
)
```

Applies ALI (Automatic Lifestate Identification) to discover temporal patterns.

## Markov Chain Analysis

```python
from markov_functions import *

# Run Markov analysis
markov_results = run_cluster_markov_analysis(segmentations, psi)

# Generate spanning trees
all_trees = generate_all_cluster_spanning_trees(
    markov_results_per_cluster=markov_results,
    output_dir='./spanning_trees'
)

# Explore patterns
all_summaries = explore_all_clusters_markov_patterns(
    markov_results_per_cluster=markov_results,
    psi=psi,
    segmentations=segmentations,
    bin_plot_func=bin_plot,
    output_dir='./markov_patterns'
)
```

## Visualisation

```python
from pipeline_functions import plot_all_clusters

# Plot lifestate models
plot_all_clusters(
    segmentations=segmentations,
    output_dir='./plots',
    feature_names_dict=feature_names
)
```

## Output

The pipeline generates:

- **Segmentation results** - Breakpoints, model assignments, and probability distributions
- **Lifestate visualisations** - Bar charts showing feature probabilities per state
- **Markov spanning trees** - Decision trees showing transition probabilities
- **Pattern exemplars** - Individual trajectories matching discovered patterns

## File Structure

```
├── pipeline_functions.py       # Main pipeline implementation
├── helper_funcs.py            # Feature selection and clustering utilities
├── ali_synth2_opt2.py         # ALI segmentation algorithm
├── cpd.py                     # Changepoint detection (modified Ruptures)
├── markov_functions.py        # Markov chain analysis and visualisation
├── pipeline_usage_example.py  # Usage template
└── README.md                  # This file
```

## Citation

If you use this pipeline in your research, please cite:

```
[Citation details to be added]
```

## Authors

[Samuel Smith]

## Contact

For questions or issues, please contact [contact details].
