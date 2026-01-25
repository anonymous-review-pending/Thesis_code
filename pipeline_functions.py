"""
Real-World Pipeline for Binary Time Series Analysis

A clean, modular pipeline for analysing binary time series data with three stages:
1. Feature Selection (SSS)
2. Feature Clustering (Facility Location)
3. Temporal Segmentation (ALI)

Each stage can be run independently or as part of the full pipeline.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple, Set, Union
from CSVR_auto_vs_fixed import *
from aaa_submod_v3 import *
from ali_synth2_opt2 import *


def plot_lifestate_models(rounded_models: np.ndarray,
                          cluster_name: str = "",
                          feature_names: Optional[List[str]] = None,
                          figsize: Optional[tuple] = None,
                          dpi: int = 300,
                          save_path: Optional[str] = None,
                          show_plot: bool = False) -> plt.Figure:
    """
    Plot all lifestate models as vertical bar charts with clean styling.
    
    Args:
        rounded_models: Array of shape (n_models, n_features) with probability values [0, 1]
        cluster_name: Name/identifier for this cluster
        feature_names: Optional list of feature names (will be auto-generated if None)
        figsize: Figure size (width, height). If None, auto-computed based on n_models
        dpi: Resolution for saved figure
        save_path: Optional path to save figure
        show_plot: Whether to display plot interactively
        
    Returns:
        Figure object
    """
    n_models, n_features = rounded_models.shape
    
    # Colour palette - different colour for each model
    colours = [
        '#A8C5CD',  # Light blue-grey
        '#B8726D',  # Terracotta
        '#8FB996',  # Sage green
        '#D4A574',  # Tan
        '#9B8FB9',  # Lavender
        '#C9A7A7',  # Dusty rose
        '#7BA3A3',  # Teal
        '#B8A68F',  # Warm grey
        '#A89BB9',  # Purple-grey
        '#8FA3B8',  # Steel blue
    ]
    
    # Extend colour palette if needed
    if n_models > len(colours):
        colours = colours * ((n_models // len(colours)) + 1)
    
    # Feature labels
    if feature_names is None:
        feature_names = [f"Feature {i+1}" for i in range(n_features)]
    
    # Ensure feature_names matches n_features
    if len(feature_names) != n_features:
        print(f"Warning: feature_names length ({len(feature_names)}) doesn't match n_features ({n_features})")
        # Truncate or extend feature_names to match
        if len(feature_names) > n_features:
            feature_names = feature_names[:n_features]
        else:
            feature_names = feature_names + [f"Feature {i+1}" for i in range(len(feature_names), n_features)]
    
    # Subplot configuration: grid layout for high model cardinality
    if figsize is None:
        fig_width = max(8, n_features * 0.4)
        height_per_subplot = 4.0
        n_cols = 2
        n_rows = int(np.ceil(n_models / n_cols))
        figsize = (fig_width * n_cols, height_per_subplot * n_rows)
    else:
        # If custom figsize provided, default to single column layout
        n_cols = 1
        n_rows = n_models
    
    # Create subplot grid
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, dpi=dpi, squeeze=False)
    axes = axes.flatten()
    
    # Hide surplus axes in grid layout
    for idx in range(n_models, n_rows * n_cols):
        axes[idx].set_visible(False)
    
    # Bar chart specifications
    x = np.arange(n_features)
    bar_width = 0.7
    
    for model_idx in range(n_models):
        ax = axes[model_idx]
        probabilities = rounded_models[model_idx, :]
        
        # Create bars
        bars = ax.bar(x, probabilities, bar_width, 
                     color=colours[model_idx], 
                     edgecolor='black', 
                     linewidth=0.8)
        
        # Styling
        ax.set_ylabel('Probability', fontsize=12, family='serif')
        ax.set_title(f'Lifestate {model_idx}', fontsize=11, family='serif', pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(feature_names, rotation=90, ha='center', 
                          fontsize=7, family='serif')
        ax.set_ylim(0, max(probabilities) * 1.15 if max(probabilities) > 0 else 1.0)
        ax.grid(axis='y', linestyle=':', alpha=0.3, linewidth=0.8)
        ax.set_axisbelow(True)
        
        # Add value labels on bars (only if probability > 0.05 to avoid clutter)
        for bar in bars:
            height = bar.get_height()
            if height > 0.05:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}',
                       ha='center', va='bottom', fontsize=8, family='serif')
    
    # Overall title
    if cluster_name:
        fig.suptitle(cluster_name, fontsize=14, family='serif', fontweight='bold', y=0.995)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"Saved lifestate models to: {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_cluster_results(segmentation_info: Dict,
                        cluster_idx: int = 0,
                        output_dir: str = "./",
                        feature_names: Optional[List[str]] = None,
                        dpi: int = 300,
                        show_plot: bool = False) -> plt.Figure:
    """
    Plot lifestate models for a single cluster.
    
    Args:
        segmentation_info: Segmentation dictionary from pipeline (for one cluster)
        cluster_idx: Index/identifier for this cluster (for labelling)
        output_dir: Directory to save plots
        feature_names: Optional list of feature names (auto-generated from indices if None)
        dpi: Resolution for saved figure
        show_plot: Whether to display plot interactively
        
    Returns:
        Figure object
    """
    # Extract info
    rep_idx = segmentation_info['representative']
    filtered_members = segmentation_info['filtered_members']
    rounded_models = segmentation_info['rounded_models']
    n_models = segmentation_info['n_models']
    all_members = segmentation_info['all_members']

    cluster_name = f"Cluster {cluster_idx} (Representative: {rep_idx})"
    
    # Get actual number of features from rounded_models shape
    n_features_actual = rounded_models.shape[1]
    
    # print("plot_cluster_results before: ", feature_names)

    # Generate feature names if not provided
    if feature_names is None:
        feature_names = [f"Feature {idx}" for idx in all_members]
        # print(f"  Warning: filtered_members length ({len(filtered_members)}) != rounded_models features ({n_features_actual})")

    # print("plot_cluster_results after: ", feature_names)

    print(f"  all_members length: {len(all_members)}")
    print(f"  feature_names length: {len(feature_names) if feature_names else 'None'}")
    print(f"  rounded_models.shape[1]: {rounded_models.shape[1]}")

    print(f"\n{'='*80}")
    print(f"Plotting {cluster_name}")
    print(f"  Features: {n_features_actual}")
    print(f"  Lifestates: {n_models}")
    print(f"{'='*80}")
    
    # Plot lifestate models
    fig = plot_lifestate_models(
        rounded_models=rounded_models,
        cluster_name=cluster_name,
        feature_names=feature_names,
        dpi=dpi,
        save_path=f"{output_dir}/cluster_{cluster_idx}_lifestates.png",
        show_plot=show_plot
    )
    
    return fig


def plot_all_clusters(segmentations: Dict,
                     output_dir: str = "./pipeline_plots",
                     feature_names_dict: Optional[Dict[int, List[str]]] = None,
                     dpi: int = 300,
                     show_plots: bool = False):
    """
    Generate lifestate visualisations for all clusters.
    
    Args:
        segmentations: Complete segmentations dictionary from pipeline
        output_dir: Directory to save all plots
        feature_names_dict: Optional dict mapping cluster rep_idx to list of feature names
        dpi: Resolution for saved figures
        show_plots: Whether to display plots interactively
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    # print("plot_all_clusters before: ", feature_names_dict)
    
    print(f"\n{'='*80}")
    print(f"GENERATING LIFESTATE VISUALISATIONS")
    print(f"{'='*80}")
    print(f"Output directory: {output_dir}")
    print(f"Total clusters: {len(segmentations)}")
    
    for cluster_idx, (rep_idx, seg_info) in enumerate(sorted(segmentations.items())):
        # Get feature names for this cluster if provided
        feature_names = None
        if feature_names_dict is not None: #and rep_idx in feature_names_dict:
            feature_names = feature_names_dict[rep_idx]
        
        # print("plot_all_clusters per cluster: ", feature_names)
        
        plot_cluster_results(
            segmentation_info=seg_info,
            cluster_idx=cluster_idx,
            output_dir=output_dir,
            feature_names=feature_names,
            dpi=dpi,
            show_plot=show_plots
        )
    
    print(f"\n{'='*80}")
    print(f"ALL VISUALISATIONS COMPLETE")
    print(f"{'='*80}")
    print(f"Generated {len(segmentations)} plots in: {output_dir}/")


def merge_similar_models_postprocessing(bkps: List[int],
                                        model_choices: List[int],
                                        rounded_models: np.ndarray,
                                        person_start_indices: Optional[List[int]] = None,
                                        similarity_threshold: float = 0.1) -> Tuple[List[int], List[int], np.ndarray]:
    """
    Merge similar models and remove redundant breakpoints.
    
    This post-processing step:
    1. Identifies models with >80% agreement (each dimension within threshold)
    2. Merges them by keeping the lower model number
    3. Removes breakpoints between adjacent segments with same model
    4. Preserves breakpoints at person_start_indices
    5. Renumbers models consecutively
    
    Args:
        bkps: List of breakpoint indices
        model_choices: List of model assignments for each segment
        rounded_models: Array of model probability vectors (n_models, n_features)
        person_start_indices: Optional list of person start indices to preserve
        similarity_threshold: Maximum Euclidean distance per dimension for similarity
        
    Returns:
        Tuple of (new_bkps, new_model_choices, new_rounded_models)
    """
    n_models = len(rounded_models)
    
    if n_models <= 1:
        return bkps, model_choices, rounded_models
    
    # Step 1: Find similar model pairs and build merge mapping
    merge_map = {}
    
    for i in range(n_models):
        if i in merge_map:
            continue
        merge_map[i] = i
        
        for j in range(i + 1, n_models):
            if j in merge_map:
                continue
            
            # Check if models are similar (all dimensions within threshold)
            differences = np.abs(np.array(rounded_models[i]) - np.array(rounded_models[j]))
            
            # if np.all(differences <= similarity_threshold):
            #     merge_map[j] = i
            # Check if 80% or more of dimensions are within threshold
            within_threshold = differences <= similarity_threshold
            if np.mean(within_threshold) >= 0.8:
                merge_map[j] = i
    
    # Step 2: Apply merge mapping to model_choices
    merged_model_choices = [merge_map[m] for m in model_choices]
    
    # Step 3: Remove adjacent duplicates and corresponding breakpoints
    protected_bkps = set()
    if person_start_indices is not None:
        protected_bkps = set(person_start_indices)
    
    new_bkps = []
    new_model_choices = [merged_model_choices[0]]
    
    for i in range(len(merged_model_choices) - 1):
        bkp = bkps[i]
        next_model = merged_model_choices[i + 1]
        current_model = new_model_choices[-1]
        
        # Keep breakpoint if:
        # 1. It's a protected breakpoint (person start), OR
        # 2. The models on either side are different
        if bkp in protected_bkps or next_model != current_model:
            new_bkps.append(bkp)
            new_model_choices.append(next_model)
    
    # Step 4: Renumber models consecutively
    unique_models = sorted(set(new_model_choices))
    renumber_map = {old: new for new, old in enumerate(unique_models)}
    
    final_model_choices = [renumber_map[m] for m in new_model_choices]
    
    # Step 5: Extract the new rounded_models (keep first instance of each unique model)
    final_rounded_models = np.array([rounded_models[old_idx] for old_idx in unique_models])
    
    return new_bkps, final_model_choices, final_rounded_models


class BinaryTimeSeriesPipeline:
    """
    Pipeline for analysing binary time series data.
    
    Usage:
        # Full pipeline
        pipeline = BinaryTimeSeriesPipeline(data)
        results = pipeline.run_full_pipeline(n_clusters=5)
        
        # Individual stages
        selected_features = pipeline.select_features(k=100)
        clusters = pipeline.cluster_features(selected_features, n_clusters=5)
        segmentation = pipeline.segment_clusters(clusters)
    """
    
    def __init__(self, data: np.ndarray, seed: int = 42, person_start_indices: Optional[List[int]] = None):
        """
        Initialise the pipeline.
        
        Args:
            data: Binary array of shape (time_points, features)
                  For multi-individual data, this should be concatenated series
            seed: Random seed for reproducibility
            person_start_indices: Optional list of start indices for each individual's series
                                 e.g., [0, 1000, 2500] means person 1: 0-999, person 2: 1000-2499, etc.
                                 If None, treats data as single series
        """
        if data.ndim != 2:
            raise ValueError("Data must be a 2D array (time_points, features)")
        
        self.data = data
        self.n_timepoints, self.n_features = data.shape
        self.seed = seed
        self.person_start_indices = person_start_indices
        
        # Validate and process person indices
        if person_start_indices is not None:
            if not isinstance(person_start_indices, list):
                raise ValueError("person_start_indices must be a list")
            if len(person_start_indices) == 0:
                raise ValueError("person_start_indices cannot be empty")
            if person_start_indices[0] != 0:
                raise ValueError("person_start_indices must start with 0")
            if not all(person_start_indices[i] < person_start_indices[i+1] 
                      for i in range(len(person_start_indices)-1)):
                raise ValueError("person_start_indices must be strictly increasing")
            if person_start_indices[-1] >= self.n_timepoints:
                raise ValueError("person_start_indices cannot exceed data length")
            
            self.n_individuals = len(person_start_indices)
            self.is_multi_individual = True
        else:
            self.n_individuals = 1
            self.is_multi_individual = False
        
        # Storage for intermediate results
        self.profiles = None
        self.collection = None
        self.selected_features = None
        self.clusters = None
        self.segmentations = None
        
        if self.is_multi_individual:
            print(f"Pipeline initialised: {self.n_individuals} individuals, "
                  f"{self.n_timepoints} total time points, {self.n_features} features")
        else:
            print(f"Pipeline initialised: {self.n_timepoints} time points, {self.n_features} features")
    
    
    def select_features(self, 
                       mode: str = 'auto',
                       k: Optional[int] = None,
                       variance_threshold: Optional[float] = None,
                       n_random_segs: int = 100,
                       show_diagnostics: bool = True) -> Set[int]:
        """
        Stage 1: Feature selection using SSS (Sum of Squared Scores).
        
        Args:
            mode: Selection mode
                - 'auto': Automatic selection using log-gap method
                - 'fixed': Select top k features
                - 'threshold': Select features above variance threshold
            k: Number of features to select (required if mode='fixed')
            variance_threshold: Threshold for variance (required if mode='threshold')
            n_random_segs: Number of random segmentations for likelihood profiling
            show_diagnostics: Whether to print diagnostic information
            
        Returns:
            Set of selected feature indices
        """
        print("\n" + "="*80)
        print("STAGE 1: FEATURE SELECTION (SSS)")
        print("="*80)
        
        # Compute likelihood profiles
        if self.is_multi_individual:
            print(f"Computing likelihood profiles for {self.n_individuals} individuals "
                  f"({n_random_segs} random segmentations each)...")
            
            # Compute profiles per individual and average variances
            individual_variances = []
            individual_splits = self._get_individual_data_splits()
            
            for idx, (start, end) in enumerate(individual_splits):
                individual_data = self.data[start:end, :]
                profiles_i, _ = compute_likelihood_profiles(
                    individual_data, n_random_segs=n_random_segs, seed=self.seed + idx
                )
                variances_i = np.var(profiles_i, axis=1)
                individual_variances.append(variances_i)
                
                # print(f"  Individual {idx+1}/{self.n_individuals}: {end-start} time points processed")
            
            # Average variances across individuals
            variances = np.mean(individual_variances, axis=0)
            
            # Store the profiles from the full concatenated data for later use
            # (needed for clustering stage)
            print("Computing full concatenated profiles for clustering...")
            self.profiles, self.collection = compute_likelihood_profiles(
                self.data, n_random_segs=n_random_segs, seed=self.seed
            )
            
        else:
            print(f"Computing likelihood profiles ({n_random_segs} random segmentations)...")
            self.profiles, self.collection = compute_likelihood_profiles(
                self.data, n_random_segs=n_random_segs, seed=self.seed
            )
            variances = np.var(self.profiles, axis=1)
        
        sorted_indices = np.argsort(variances)[::-1]
        sorted_variances = variances[sorted_indices]
        
        # Select features based on mode
        if mode == 'auto':
            print("Using automatic log-gap method...")
            k_selected = self._auto_select_k(sorted_variances, show_diagnostics)
            self.selected_features = set(sorted_indices[:k_selected].tolist())
            
        elif mode == 'fixed':
            if k is None:
                raise ValueError("Must specify k when mode='fixed'")
            k_selected = min(k, self.n_features)
            self.selected_features = set(sorted_indices[:k_selected].tolist())
            print(f"Selected top {k_selected} features")
            
        elif mode == 'threshold':
            if variance_threshold is None:
                raise ValueError("Must specify variance_threshold when mode='threshold'")
            self.selected_features = set(np.where(variances >= variance_threshold)[0].tolist())
            print(f"Selected {len(self.selected_features)} features with variance >= {variance_threshold:.4f}")
            
        else:
            raise ValueError(f"Invalid mode: {mode}. Must be 'auto', 'fixed', or 'threshold'")
        
        # Print summary
        print(f"\n✓ Selected {len(self.selected_features)} features (out of {self.n_features})")
        
        if show_diagnostics:
            selected_list = sorted(list(self.selected_features))
            min_var = variances[selected_list].min()
            max_var = variances[selected_list].max()
            mean_var = variances[selected_list].mean()
            print(f"  Variance range: [{min_var:.4f}, {max_var:.4f}], mean: {mean_var:.4f}")
        
        return self.selected_features
    
    
    def _get_individual_data_splits(self) -> List[Tuple[int, int]]:
        """
        Get (start, end) indices for each individual's data.
        
        Returns:
            List of (start, end) tuples for slicing
        """
        if not self.is_multi_individual:
            return [(0, self.n_timepoints)]
        
        splits = []
        for i in range(len(self.person_start_indices)):
            start = self.person_start_indices[i]
            end = self.person_start_indices[i+1] if i+1 < len(self.person_start_indices) else self.n_timepoints
            splits.append((start, end))
        return splits
    
    
    def _auto_select_k(self, sorted_variances: np.ndarray, show_diagnostics: bool) -> int:
        """
        Automatically select number of features using log-gap method.
        
        Args:
            sorted_variances: Variances sorted in descending order
            show_diagnostics: Whether to print diagnostic information
            
        Returns:
            Optimal k value
        """
        log_variances = np.log(sorted_variances + 1e-10)
        log_gaps = np.diff(log_variances)
        
        # Consider middle 80% (exclude top and bottom 10%)
        start_idx = max(1, int(len(sorted_variances) * 0.1))
        end_idx = int(len(sorted_variances) * 0.9)
        end_idx = min(end_idx, len(log_gaps))
        
        # Find largest gap
        log_gaps_considered = log_gaps[start_idx:end_idx]
        largest_gap_idx = np.argmin(log_gaps_considered)
        k_selected = start_idx + largest_gap_idx + 1
        
        if show_diagnostics:
            gap_value = log_gaps_considered[largest_gap_idx]
            print(f"  Largest log-gap at position {k_selected}: {gap_value:.4f}")
            print(f"  Auto-selected k = {k_selected}")
        
        return k_selected
    
    
    def cluster_features(self,
                        features: Optional[Set[int]] = None,
                        n_clusters: int = 5,
                        show_diagnostics: bool = True) -> Dict[int, List[int]]:
        """
        Stage 2: Cluster features using facility location.
        
        Args:
            features: Set of feature indices to cluster (if None, uses previously selected features)
            n_clusters: Number of clusters to find
            show_diagnostics: Whether to print diagnostic information
            
        Returns:
            Dictionary mapping representative feature index to list of member feature indices
        """
        print("\n" + "="*80)
        print("STAGE 2: FEATURE CLUSTERING")
        print("="*80)
        
        # Use provided features or previously selected features
        if features is None:
            if self.selected_features is None:
                raise ValueError("No features provided and no features previously selected. "
                               "Run select_features() first or provide features argument.")
            features = self.selected_features
        
        # Ensure profiles exist
        if self.profiles is None:
            if self.is_multi_individual:
                print("Computing likelihood profiles for concatenated data...")
                self.profiles, self.collection = compute_likelihood_profiles(
                    self.data, n_random_segs=100, seed=self.seed
                )
            else:
                print("Computing likelihood profiles...")
                self.profiles, self.collection = compute_likelihood_profiles(
                    self.data, n_random_segs=100, seed=self.seed
                )
        
        # Extract profiles for selected features
        feature_list = sorted(list(features))
        
        print(f"Clustering {len(features)} features into {n_clusters} clusters...")
        
        # Compute similarity matrix
        if self.is_multi_individual:
            print(f"Computing similarity matrices for {self.n_individuals} individuals...")
            
            # Compute similarity per individual and average
            individual_similarities = []
            individual_splits = self._get_individual_data_splits()
            
            for idx, (start, end) in enumerate(individual_splits):
                individual_data = self.data[start:end, :]
                # Compute profiles for this individual's selected features
                profiles_i, _ = compute_likelihood_profiles(
                    individual_data[:, feature_list], n_random_segs=100, seed=self.seed + idx
                )
                similarity_i = compute_correlation_similarity(profiles_i)
                individual_similarities.append(similarity_i)
                # print(f"  Individual {idx+1}/{self.n_individuals}: similarity matrix computed")
            
            # Average similarity matrices
            similarity = np.mean(individual_similarities, axis=0)
            print(f"Averaged similarity matrix computed")
            
        else:
            reduced_profiles = self.profiles[feature_list, :]
            similarity = compute_correlation_similarity(reduced_profiles)
        facilities, cluster_assignments = submodlib_facility_location_clustering(
            similarity, num_clusters=n_clusters
        )
        
        # Map back to original feature indices
        facilities_original = {feature_list[fac_idx] for fac_idx in facilities}
        
        # Group features by representative
        self.clusters = {}
        for facility_idx in facilities_original:
            members = []
            for reduced_idx, rep_reduced_idx in cluster_assignments.items():
                rep_original_idx = feature_list[rep_reduced_idx]
                if rep_original_idx == facility_idx:
                    members.append(feature_list[reduced_idx])
            self.clusters[facility_idx] = sorted(members)
        
        # Print summary
        print(f"\nFound {len(self.clusters)} clusters")
        
        if show_diagnostics:
            cluster_sizes = [len(members) for members in self.clusters.values()]
            print(f"  Cluster sizes: min={min(cluster_sizes)}, max={max(cluster_sizes)}, "
                  f"mean={np.mean(cluster_sizes):.1f}")
            print("\n  Cluster representatives and sizes:")
            for rep_idx, members in sorted(self.clusters.items(), key=lambda x: len(x[1]), reverse=True):
                print(f"    Representative {rep_idx:4d}: {len(members):3d} members")
        
        return self.clusters
    
    
    def segment_clusters(self,
                        clusters: Optional[Dict[int, List[int]]] = None,
                        filter_threshold: float = 0.8,
                        segments_lower: int = 2,
                        segments_upper: int = 12,
                        classes_lower: int = 2,
                        classes_upper: int = 8,
                        min_size: int = 1,
                        merge_similar_models: bool = True,
                        model_similarity_threshold: float = 0.15,
                        show_plots: bool = True,
                        file_path: Optional[str] = None,
                        show_diagnostics: bool = True) -> Dict[int, Dict]:
        """
        Stage 3: Segment each cluster using ALI.
        
        Args:
            clusters: Dictionary of clusters (if None, uses previously computed clusters)
            filter_threshold: Keep only top X% most similar features (0-1)
            segments_lower: Minimum number of segments to consider
            segments_upper: Maximum number of segments to consider
            classes_lower: Minimum number of classes to consider
            classes_upper: Maximum number of classes to consider
            min_size: Minimum segment size
            merge_similar_models: Whether to merge similar models post-ALI
            model_similarity_threshold: Maximum Euclidean distance per dimension for model similarity
            show_plots: Whether to show binary plots of segmentations
            show_diagnostics: Whether to print diagnostic information
            
        Returns:
            Dictionary mapping representative index to segmentation results
        """
        print("\n" + "="*80)
        print("STAGE 3: TEMPORAL SEGMENTATION (ALI)")
        print("="*80)
        
        # Use provided clusters or previously computed clusters
        if clusters is None:
            if self.clusters is None:
                raise ValueError("No clusters provided and no clusters previously computed. "
                               "Run cluster_features() first or provide clusters argument.")
            clusters = self.clusters
        
        # Ensure profiles exist
        if self.profiles is None:
            print("Computing likelihood profiles...")
            self.profiles, self.collection = compute_likelihood_profiles(
                self.data, n_random_segs=100, seed=self.seed
            )
        
        self.segmentations = {}
        
        for cluster_idx, (rep_idx, members) in enumerate(clusters.items()):
            print(f"\n--- Cluster {cluster_idx + 1}/{len(clusters)} (Representative: {rep_idx}) ---")
            print(f"    {len(members)} total members")
            
            # Filter to most similar features
            # For multi-individual, we need to compute similarity on concatenated data
            if self.is_multi_individual:
                # Compute profiles for this cluster's features on concatenated data
                cluster_profiles, _ = compute_likelihood_profiles(
                    self.data[:, members], n_random_segs=20, seed=self.seed
                )
                
                # Find which index is the representative in this subset
                rep_idx_in_subset = members.index(rep_idx)
                
                # Compute similarities to representative
                similarities = []
                for i in range(len(members)):
                    sim = np.corrcoef(cluster_profiles[i, :], cluster_profiles[rep_idx_in_subset, :])[0, 1]
                    similarities.append((members[i], sim))
                
                # Sort by similarity and select top k%
                similarities.sort(key=lambda x: x[1], reverse=True)
                k_select = max(1, int(len(similarities) * filter_threshold))
                filtered_members_unsorted = [feat_idx for feat_idx, _ in similarities[:k_select]]
                filtered_members = sorted(filtered_members_unsorted)

            else:
                filtered_members_unsorted, similarities = select_top_k_similar_features(
                    self.profiles, rep_idx, members, k_percent=filter_threshold
                )
                filtered_members = sorted(filtered_members_unsorted)
            
            print(f"    {len(filtered_members)} members after filtering (top {filter_threshold*100:.0f}%)")
            
            # Extract cluster data
            cluster_data = self.data[:, filtered_members]
            cluster_df = pd.DataFrame(cluster_data)
            
            # Run ALI
            print(f"    Running ALI...")
            
            # Prepare psi parameter for multi-individual data
            # if self.is_multi_individual:
            #     psi = self.person_start_indices
            #     bkps, model_choices, test_scores, cluster_labels, rounded_models = ALI(
            #         cluster_df,
            #         segments_lower=segments_lower*2,
            #         segments_upper=segments_upper*2,
            #         classes_lower=classes_lower*2,
            #         classes_upper=classes_upper*2,
            #         min_size=10,
            #         person_start_idxs=psi
            #     )
            if self.is_multi_individual:
                psi = self.person_start_indices
                bkps, model_choices, test_scores, cluster_labels, rounded_models = ALI(
                    cluster_df,
                    segments_lower=segments_lower,
                    segments_upper=segments_upper,
                    classes_lower=classes_lower,
                    classes_upper=classes_upper,
                    min_size=min_size,
                    person_start_idxs=psi
                )
            else:
                psi = None
                bkps, model_choices, test_scores, cluster_labels, rounded_models = ALI(
                    cluster_df,
                    segments_lower=segments_lower,
                    segments_upper=segments_upper,
                    classes_lower=classes_lower,
                    classes_upper=classes_upper,
                    min_size=min_size
                )
            
            n_segments_before = len(bkps) + 1
            n_models_before = len(set(model_choices))
            
            # Post-processing: merge similar models if requested
            if merge_similar_models:
                bkps, model_choices, rounded_models = merge_similar_models_postprocessing(
                    bkps=bkps,
                    model_choices=model_choices,
                    rounded_models=rounded_models,
                    person_start_indices=psi,
                    similarity_threshold=model_similarity_threshold
                )

            # Ensure bkps includes the final timepoint
            if bkps[-1] != self.n_timepoints:
                bkps.append(self.n_timepoints)

            n_segments_after = len(model_choices)
            n_models_after = len(set(model_choices))

            # Recompute models for ALL features in cluster using the identified segmentation
            full_bkps = [0] + bkps
            n_models = len(set(model_choices))
            n_features_all = len(members)
            rounded_models_all = np.zeros((n_models, n_features_all))

            for model_id in range(n_models):
                # Find all segments assigned to this model
                segment_indices = [i for i, m in enumerate(model_choices) if m == model_id]
                
                # Pool data from all segments with this model assignment
                pooled_data = []
                for seg_idx in segment_indices:
                    start = full_bkps[seg_idx]
                    end = full_bkps[seg_idx + 1]
                    pooled_data.append(self.data[start:end, members])
                
                # Concatenate and compute mean across pooled segments
                pooled_array = np.vstack(pooled_data)
                rounded_models_all[model_id, :] = np.mean(pooled_array, axis=0)

            # Replace rounded_models with the full version
            rounded_models = rounded_models_all
            
            if merge_similar_models==True and show_diagnostics and (n_segments_after < n_segments_before or n_models_after < n_models_before):
                print(f"    Model merging: {n_models_before} → {n_models_after} models, "
                        f"{n_segments_before} → {n_segments_after} segments")
            
            if show_diagnostics:
                print(f"    Found {len(bkps)} breakpoints, {len(set(model_choices))} distinct models")
            
            # Store results
            self.segmentations[rep_idx] = {
                'representative': rep_idx,
                'all_members': members,
                'filtered_members': filtered_members,
                'n_members_total': len(members),
                'n_members_filtered': len(filtered_members),
                'breakpoints': bkps,
                'model_assignments': model_choices,
                'n_segments': len(bkps) + 1,
                'n_models': len(set(model_choices)),
                'rounded_models': rounded_models,
                'cluster_data': cluster_data,
                'cluster_df': cluster_df
            }
            
            # Show plot
            if show_plots:
                full_bkps = [0] + bkps
                if self.is_multi_individual:
                    bin_plot(self.data[:, members], bkps=full_bkps, psis=psi, models=model_choices, fp=f"aaa_{cluster_idx}")
                else:
                    bin_plot(self.data[:, members], bkps=full_bkps, models=model_choices, fp=file_path + str(rep_idx))
        
        print(f"\nSegmentation complete for {len(self.segmentations)} clusters")
        
        return self.segmentations
    
    
    def run_full_pipeline(self,
                         n_clusters: int = 5,
                         selection_mode: str = 'auto',
                         k_features: Optional[int] = None,
                         filter_threshold: float = 0.8,
                         show_plots: bool = True,
                         show_diagnostics: bool = True) -> Dict:
        """
        Run the complete pipeline: feature selection → clustering → segmentation.
        
        Args:
            n_clusters: Number of clusters to find
            selection_mode: Feature selection mode ('auto', 'fixed', or 'threshold')
            k_features: Number of features to select (only used if selection_mode='fixed')
            filter_threshold: Proportion of most similar features to keep per cluster
            show_plots: Whether to show binary plots
            show_diagnostics: Whether to print diagnostic information
            
        Returns:
            Dictionary containing all results:
                - 'selected_features': Set of selected feature indices
                - 'clusters': Dictionary of clusters
                - 'segmentations': Dictionary of segmentation results
                - 'filtered_data': Filtered dataset (time_points, selected_features)
                - 'cluster_dataframes': Dictionary of cluster DataFrames
        """
        print("\n" + "="*80)
        print("RUNNING FULL PIPELINE")
        print("="*80)
        print(f"Input: {self.n_timepoints} time points × {self.n_features} features")
        print(f"Target: {n_clusters} clusters")
        
        # Stage 1: Feature selection
        selected_features = self.select_features(
            mode=selection_mode,
            k=k_features,
            show_diagnostics=show_diagnostics
        )
        
        # Stage 2: Clustering
        clusters = self.cluster_features(
            features=selected_features,
            n_clusters=n_clusters,
            show_diagnostics=show_diagnostics
        )
        
        # Stage 3: Segmentation
        segmentations = self.segment_clusters(
            clusters=clusters,
            filter_threshold=filter_threshold,
            show_plots=show_plots,
            show_diagnostics=show_diagnostics
        )
        
        # Prepare filtered dataset
        selected_list = sorted(list(selected_features))
        filtered_data = self.data[:, selected_list]
        
        # Prepare cluster dataframes
        cluster_dataframes = {}
        for rep_idx, seg_info in segmentations.items():
            cluster_dataframes[rep_idx] = seg_info['cluster_df']
        
        # Compile results
        results = {
            'selected_features': selected_features,
            'n_selected': len(selected_features),
            'clusters': clusters,
            'n_clusters': len(clusters),
            'segmentations': segmentations,
            'filtered_data': filtered_data,
            'cluster_dataframes': cluster_dataframes,
            'feature_list': selected_list
        }
        
        # Print final summary
        print("\n" + "="*80)
        print("PIPELINE COMPLETE - SUMMARY")
        print("="*80)
        print(f"Features: {self.n_features} → {len(selected_features)} selected")
        print(f"Clusters: {len(clusters)} found")
        print(f"Segmentations: {len(segmentations)} completed")
        print("\nCluster details:")
        for rep_idx in sorted(segmentations.keys()):
            seg = segmentations[rep_idx]
            print(f"  Cluster {rep_idx}: {seg['n_members_filtered']} features, "
                  f"{seg['n_segments']} segments, {seg['n_models']} models")
        
        return results
    
    
    def export_results(self, results: Dict, output_dir: str = './pipeline_output'):
        """
        Export pipeline results to files.
        
        Args:
            results: Results dictionary from run_full_pipeline()
            output_dir: Directory to save results
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nExporting results to {output_dir}/")
        
        # 1. Selected features
        selected_df = pd.DataFrame({
            'feature_index': sorted(list(results['selected_features']))
        })
        selected_df.to_csv(f"{output_dir}/selected_features.csv", index=False)
        print(f"  selected_features.csv")
        
        # 2. Cluster assignments
        cluster_assignments = []
        for rep_idx, members in results['clusters'].items():
            for member in members:
                cluster_assignments.append({
                    'feature_index': member,
                    'cluster_representative': rep_idx
                })
        cluster_df = pd.DataFrame(cluster_assignments)
        cluster_df.to_csv(f"{output_dir}/cluster_assignments.csv", index=False)
        print(f"  cluster_assignments.csv")
        
        # 3. Segmentation summaries
        seg_summaries = []
        for rep_idx, seg_info in results['segmentations'].items():
            seg_summaries.append({
                'cluster_representative': rep_idx,
                'n_members_total': seg_info['n_members_total'],
                'n_members_filtered': seg_info['n_members_filtered'],
                'n_segments': seg_info['n_segments'],
                'n_models': seg_info['n_models'],
                'breakpoints': str(seg_info['breakpoints']),
                'model_assignments': str(seg_info['model_assignments'])
            })
        seg_df = pd.DataFrame(seg_summaries)
        seg_df.to_csv(f"{output_dir}/segmentation_summary.csv", index=False)
        print(f"  segmentation_summary.csv")
        
        # 4. Filtered data
        filtered_data_df = pd.DataFrame(
            results['filtered_data'],
            columns=[f"feature_{i}" for i in results['feature_list']]
        )
        filtered_data_df.to_csv(f"{output_dir}/filtered_data.csv", index=False)
        print(f"  filtered_data.csv")
        
        # 5. Individual cluster data
        for rep_idx, cluster_df in results['cluster_dataframes'].items():
            cluster_df.to_csv(f"{output_dir}/cluster_{rep_idx}_data.csv", index=False)
        print(f"  cluster_*_data.csv ({len(results['cluster_dataframes'])} files)")
        
        print(f"\nExport complete")


# Convenience functions for quick usage
def quick_pipeline(data: np.ndarray, 
                  n_clusters: int = 5,
                  seed: int = 42,
                  show_plots: bool = True,
                  person_start_indices: Optional[List[int]] = None) -> Dict:
    """
    Run the full pipeline with default settings.
    
    Args:
        data: Binary array of shape (time_points, features)
              For multi-individual: concatenated series
        n_clusters: Number of clusters to find
        seed: Random seed
        show_plots: Whether to show plots
        person_start_indices: Optional list of start indices for each individual
        
    Returns:
        Results dictionary
    """
    pipeline = BinaryTimeSeriesPipeline(data, seed=seed, person_start_indices=person_start_indices)
    return pipeline.run_full_pipeline(
        n_clusters=n_clusters,
        show_plots=show_plots
    )


def quick_feature_selection(data: np.ndarray,
                           mode: str = 'auto',
                           k: Optional[int] = None,
                           seed: int = 42,
                           person_start_indices: Optional[List[int]] = None) -> Set[int]:
    """
    Run only feature selection.
    
    Args:
        data: Binary array of shape (time_points, features)
        mode: Selection mode ('auto', 'fixed', or 'threshold')
        k: Number of features (only for mode='fixed')
        seed: Random seed
        person_start_indices: Optional list of start indices for each individual
        
    Returns:
        Set of selected feature indices
    """
    pipeline = BinaryTimeSeriesPipeline(data, seed=seed, person_start_indices=person_start_indices)
    return pipeline.select_features(mode=mode, k=k)


def quick_clustering(data: np.ndarray,
                    features: Set[int],
                    n_clusters: int = 5,
                    seed: int = 42,
                    person_start_indices: Optional[List[int]] = None) -> Dict[int, List[int]]:
    """
    Run only feature clustering.
    
    Args:
        data: Binary array of shape (time_points, features)
        features: Set of feature indices to cluster
        n_clusters: Number of clusters
        seed: Random seed
        person_start_indices: Optional list of start indices for each individual
        
    Returns:
        Dictionary mapping representative to member list
    """
    pipeline = BinaryTimeSeriesPipeline(data, seed=seed, person_start_indices=person_start_indices)
    return pipeline.cluster_features(features=features, n_clusters=n_clusters)


# Example usage
if __name__ == "__main__":
    print("Example usage of BinaryTimeSeriesPipeline\n")
    print("="*80)
    
    # Generate example data
    print("Generating example data...")
    from ali_synth2 import generate_binary_matrix_with_clusters_and_noise
    
    example_data, _, _, _ = generate_binary_matrix_with_clusters_and_noise(
        num_time_points=1000,
        num_variables=100,
        num_change_points=5,
        num_clusters=3,
        seed=42
    )
    
    print(f"Example data shape: {example_data.shape}\n")
    
    # Example 1: Full pipeline with default settings
    print("EXAMPLE 1: Full pipeline with automatic feature selection")
    print("-"*80)
    pipeline = BinaryTimeSeriesPipeline(example_data, seed=42)
    results = pipeline.run_full_pipeline(n_clusters=3, show_plots=False)
    
    # Example 2: Individual stages
    print("\n\nEXAMPLE 2: Running individual stages")
    print("-"*80)
    pipeline2 = BinaryTimeSeriesPipeline(example_data, seed=42)
    
    # Stage 1
    selected = pipeline2.select_features(mode='fixed', k=50)
    
    # Stage 2
    clusters = pipeline2.cluster_features(n_clusters=3)
    
    # Stage 3
    segmentations = pipeline2.segment_clusters(show_plots=False)
    
    # Example 3: Quick convenience function
    print("\n\nEXAMPLE 3: Quick pipeline function")
    print("-"*80)
    quick_results = quick_pipeline(example_data, n_clusters=3, show_plots=False)
    
    print("\n" + "="*80)
    print("Examples complete!")
