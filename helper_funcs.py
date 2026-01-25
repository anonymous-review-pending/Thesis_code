"""
Helper Functions for Binary Time Series Pipeline

This module contains essential utility functions for the pipeline:
1. compute_likelihood_profiles() - For SSS feature selection
2. compute_correlation_similarity() - For clustering similarity computation
3. submodlib_facility_location_clustering() - For facility location optimization

Dependencies:
    - numpy
    - submodlib
"""

import numpy as np
from typing import Tuple, List, Dict, Set
from submodlib import FacilityLocationFunction


# ============================================================================
# LIKELIHOOD PROFILE COMPUTATION
# ============================================================================

def compute_likelihood_profiles(data: np.ndarray, 
                                n_random_segs: int = 100, 
                                seed: int = 42) -> Tuple[np.ndarray, List[Dict]]:
    """
    Compute cross-segmentation likelihood profiles for all features.
    
    This function constructs a random collection of segmentations and evaluates
    each feature's log-likelihood under each segmentation in the collection.
    
    Args:
        data: (T, d) binary time series matrix
        n_random_segs: Number of random segmentations to generate
        seed: Random seed for reproducibility
        
    Returns:
        likelihood_profiles: (d, n_random_segs) matrix where entry [j, i] = L(f_j | S_i)
        collection: List of segmentation dicts with 'bkps' and 'model_assignments'
    """
    np.random.seed(seed)
    num_features = data.shape[1]
    time_points = data.shape[0]
    
    # Build random segmentation collection
    random_segmentations = []
    
    # Add trivial (1,1)-segmentation as baseline
    random_segmentations.append({
        'bkps': [],
        'model_assignments': [0]
    })
    
    for _ in range(n_random_segs - 1):
        num_segments = np.random.randint(1, 16)
        num_models = np.random.randint(1, min(num_segments + 1, 16))
        
        if num_segments == 1:
            breakpoints = []
        else:
            possible_breaks = list(range(2, time_points - 2, 4))
            breakpoints = sorted(np.random.choice(
                possible_breaks,
                size=num_segments - 1,
                replace=False
            ).tolist())
        
        model_assignments = [np.random.randint(0, num_models)
                           for _ in range(num_segments)]
        
        random_segmentations.append({
            'bkps': breakpoints,
            'model_assignments': model_assignments
        })
    
    # Compute likelihood profiles
    likelihood_profiles = np.zeros((num_features, n_random_segs))
    
    for feat_idx in range(num_features):
        feat_data = data[:, feat_idx]
        
        for seg_idx, seg_params in enumerate(random_segmentations):
            breakpoints = seg_params['bkps']
            model_assignments = seg_params['model_assignments']
            
            full_breakpoints = [0] + breakpoints + [time_points]
            num_segments = len(model_assignments)
            num_models = max(model_assignments) + 1
            
            model_data = {m: [] for m in range(num_models)}
            
            for seg_idx_inner in range(num_segments):
                start = full_breakpoints[seg_idx_inner]
                end = full_breakpoints[seg_idx_inner + 1]
                model = model_assignments[seg_idx_inner]
                segment_data = feat_data[start:end]
                model_data[model].extend(segment_data.tolist())
            
            total_ll = 0.0
            for model in range(num_models):
                if len(model_data[model]) == 0:
                    continue
                pooled = np.array(model_data[model])
                p = np.mean(pooled)
                p = np.clip(p, 1e-10, 1 - 1e-10)
                num_ones = np.sum(pooled)
                num_zeros = len(pooled) - num_ones
                ll = num_ones * np.log(p) + num_zeros * np.log(1 - p)
                total_ll += ll
            
            likelihood_profiles[feat_idx, seg_idx] = total_ll
    
    return likelihood_profiles, random_segmentations


# ============================================================================
# CORRELATION SIMILARITY
# ============================================================================

def compute_correlation_similarity(likelihood_profiles: np.ndarray) -> np.ndarray:
    """
    Compute similarity matrix based on correlation of likelihood profiles.
    
    Args:
        likelihood_profiles: (d, |C|) matrix where entry [j, i] = L(f_j | S_i)
        
    Returns:
        Symmetric similarity matrix of shape (d, d) with values in [0, 1]
    """
    correlation_matrix = np.corrcoef(likelihood_profiles)
    similarity_matrix = (correlation_matrix + 1) / 2
    np.fill_diagonal(similarity_matrix, 1.0)
    return similarity_matrix


# ============================================================================
# FACILITY LOCATION CLUSTERING
# ============================================================================

def submodlib_facility_location_clustering(similarity_matrix: np.ndarray, 
                                         num_clusters: int) -> Tuple[Set[int], Dict[int, int]]:
    """
    Use SubModLib facility location for clustering with cardinality constraint.
    
    Args:
        similarity_matrix: Symmetric similarity matrix (n_features, n_features)
        num_clusters: Number of clusters (cardinality constraint)
        
    Returns:
        Tuple of (selected_facilities, cluster_assignments)
            - selected_facilities: Set of representative feature indices
            - cluster_assignments: Dict mapping feature_idx -> facility_idx
    """
    n_features = similarity_matrix.shape[0]
    
    print(f"Running SubModLib facility location with {num_clusters} clusters...")
    
    # Create facility location function
    fl_func = FacilityLocationFunction(n=n_features, 
                                     mode="dense", 
                                     sijs=similarity_matrix,
                                     separate_rep=False)
    
    # Greedy maximisation with cardinality constraint
    selected_facilities = fl_func.maximize(budget=num_clusters, 
                                         optimizer='LazyGreedy',
                                         stopIfZeroGain=False,
                                         stopIfNegativeGain=False)
    
    # Extract facility indices from optimization result
    facilities_set = set([facility_idx for facility_idx, _ in selected_facilities])
    
    # Assign each feature to its closest facility
    cluster_assignments = {}
    for feature_idx in range(n_features):
        if feature_idx in facilities_set:
            # Facility assigns to itself
            cluster_assignments[feature_idx] = feature_idx
        else:
            # Find closest facility (highest similarity)
            best_facility = None
            best_similarity = float('-inf')
            
            for facility in facilities_set:
                sim = similarity_matrix[feature_idx, facility]
                if sim > best_similarity:
                    best_similarity = sim
                    best_facility = facility
            
            cluster_assignments[feature_idx] = best_facility
    
    return facilities_set, cluster_assignments


# ============================================================================
# ADDITIONAL HELPER FUNCTIONS
# ============================================================================

def select_top_k_similar_features(profiles: np.ndarray, 
                                  facility_idx: int, 
                                  feature_indices: List[int], 
                                  k_percent: float = 0.8) -> Tuple[List[int], Dict[int, float]]:
    """
    Select the most similar features to the facility centre.
    
    This function is used in the pipeline's segment_clusters() method to filter
    cluster members before running ALI segmentation.
    
    Args:
        profiles: Likelihood profiles (features × random_segs)
        facility_idx: Index of the facility (representative feature)
        feature_indices: All feature indices in this cluster
        k_percent: Percentage of features to keep (0 to 1)
    
    Returns:
        selected_indices: Top k most similar feature indices
        similarities: Dict mapping feature_idx -> similarity score
    """
    # Get facility profile
    facility_profile = profiles[facility_idx, :]
    
    # Compute similarity of each feature to facility using correlation
    similarities = {}
    for feat_idx in feature_indices:
        feat_profile = profiles[feat_idx, :]
        # Correlation coefficient as similarity measure
        correlation = np.corrcoef(facility_profile, feat_profile)[0, 1]
        similarities[feat_idx] = correlation
    
    # Sort by similarity and take top k%
    sorted_features = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
    k = max(1, int(len(feature_indices) * k_percent))
    selected_indices = [feat for feat, sim in sorted_features[:k]]
    
    return selected_indices, similarities


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def print_profile_statistics(likelihood_profiles: np.ndarray, 
                            feature_names: List[str] = None):
    """
    Print summary statistics about likelihood profiles.
    
    Useful for debugging and understanding feature informativeness.
    
    Args:
        likelihood_profiles: (d, |C|) matrix of likelihood profiles
        feature_names: Optional list of feature names
    """
    num_features = likelihood_profiles.shape[0]
    
    # Compute SSS scores (variance)
    variances = np.var(likelihood_profiles, axis=1)
    
    # Sort by variance
    sorted_indices = np.argsort(variances)[::-1]
    
    print(f"\nLikelihood Profile Statistics:")
    print(f"{'='*60}")
    print(f"Number of features: {num_features}")
    print(f"Number of segmentations: {likelihood_profiles.shape[1]}")
    print(f"\nTop 10 features by SSS (variance):")
    
    for rank, idx in enumerate(sorted_indices[:10], 1):
        name = feature_names[idx] if feature_names else f"Feature {idx}"
        print(f"  {rank:2d}. {name:30s}: variance = {variances[idx]:.4f}")
    
    print(f"\nVariance statistics:")
    print(f"  Min:  {variances.min():.4f}")
    print(f"  Max:  {variances.max():.4f}")
    print(f"  Mean: {variances.mean():.4f}")
    print(f"  Std:  {variances.std():.4f}")


def validate_similarity_matrix(similarity_matrix: np.ndarray, 
                              tolerance: float = 1e-6) -> bool:
    """
    Validate that a similarity matrix has required properties.
    
    Args:
        similarity_matrix: Matrix to validate
        tolerance: Numerical tolerance for checks
        
    Returns:
        True if valid, raises ValueError otherwise
    """
    n = similarity_matrix.shape[0]
    
    # Check square
    if similarity_matrix.shape != (n, n):
        raise ValueError(f"Matrix not square: {similarity_matrix.shape}")
    
    # Check symmetric
    if not np.allclose(similarity_matrix, similarity_matrix.T, atol=tolerance):
        raise ValueError("Matrix not symmetric")
    
    # Check diagonal is 1.0
    if not np.allclose(np.diag(similarity_matrix), 1.0, atol=tolerance):
        raise ValueError("Diagonal not all 1.0")
    
    # Check values in [0, 1]
    if np.any(similarity_matrix < -tolerance) or np.any(similarity_matrix > 1 + tolerance):
        raise ValueError("Values outside [0, 1] range")
    
    print(f"Similarity matrix is valid ({n}×{n})")
    return True

