from ali_synth2 import *

"""
Feature Selection: Variance Approach and Baseline Methods
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Set, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

try:
    import ruptures as rpt
except ImportError:
    print("Installing ruptures package...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ruptures"])
    import ruptures as rpt

def random_selection(data: np.ndarray, k: int, seed: int = 42) -> Set[int]:
    np.random.seed(seed)
    k = min(k, data.shape[1])
    result = set(np.random.choice(data.shape[1], size=k, replace=False))
    return result

def temporal_variance_selection(data: np.ndarray, k: int) -> Set[int]:
    variances = np.var(data, axis=0)
    k = min(k, data.shape[1])
    result = set(np.argsort(variances)[-k:])
    return result

def pelt_breakpoint_selection(data: np.ndarray, k: int, penalty: float = 2) -> Set[int]:
    breakpoint_counts = []

    for feat_idx in range(data.shape[1]):
        signal = data[:, feat_idx].astype(float)
        try:
            if np.var(signal) > 1e-10:
                model = "l2"
                algo = rpt.Pelt(model=model, min_size=23, jump=4).fit(signal)
                bkps = algo.predict(pen=penalty)
                breakpoint_counts.append(len(bkps) - 1)
            else:
                breakpoint_counts.append(0)
        except Exception as e:
            breakpoint_counts.append(0)

    breakpoint_counts = np.array(breakpoint_counts)
    if k >= len(breakpoint_counts):
        return set(range(len(breakpoint_counts)))

    sorted_counts = np.sort(breakpoint_counts)
    threshold = sorted_counts[-k]

    candidates = np.where(breakpoint_counts >= threshold)[0]

    if len(candidates) <= k:
        return set(candidates)

    result = set(np.random.choice(candidates, size=k, replace=False))

    return result

def random_segmentation_variance_selection(data: np.ndarray, k: int = None,
                                          n_random_segs: int = 25,
                                          seed: int = 42,
                                          auto_select: bool = False,
                                          return_variances: bool = False,
                                          fixed_complexity: tuple = None):
    """
    Variance approach using randomly sampled segmentations rather than
    feature-derived segmentations. Evaluates each feature's likelihood
    variance under an ensemble of random temporal structures.

    If auto_select=True, automatically determines k using largest gap method.
    If return_variances=True, returns (selected_features, variance_dict).
    """
    np.random.seed(seed)
    num_features = data.shape[1]
    time_points = data.shape[0]

    random_segmentations = []

    # Add trivial (1,1)-segmentation as baseline
    random_segmentations.append({
        'bkps': [],  # No breakpoints
        'model_assignments': [0]  # Single segment, single model
    })

    for _ in range(n_random_segs):
        if fixed_complexity is not None:
            num_segments = fixed_complexity[0]
            num_models = fixed_complexity[1]
        else:
            num_segments = np.random.randint(1, 16)
            if num_segments == 1:
                num_models = 1  # Single segment requires only one model
            else:
                # Multiple segments require at least 2 models to satisfy adjacency constraint
                num_models = np.random.randint(2, min(num_segments + 1, 16))
            # num_models = np.random.randint(1, min(num_segments + 1, 16))

        if num_segments == 1:
            breakpoints = []
        else:
            possible_breaks = list(range(30, time_points - 30, 10))
            breakpoints = sorted(np.random.choice(
                possible_breaks,
                size=num_segments - 1,
                replace=False
            ).tolist())

        model_assignments = []
        for seg_idx in range(num_segments):
            if seg_idx == 0:
                # First segment: any model is valid
                model_assignments.append(np.random.randint(0, num_models))
            else:
                # Subsequent segments: must differ from previous
                prev_model = model_assignments[seg_idx - 1]
                
                # Sample from all models except the previous one
                available_models = [m for m in range(num_models) if m != prev_model]
                next_model = np.random.choice(available_models)
                model_assignments.append(next_model)

        random_segmentations.append({
            'bkps': breakpoints,
            'model_assignments': model_assignments
        })

    variance_dict = {}

    for feat_idx in range(num_features):
        feat_data = data[:, feat_idx]
        log_lik_list = []

        for seg_params in random_segmentations:
            breakpoints = seg_params['bkps']
            model_assignments = seg_params['model_assignments']

            full_breakpoints = [0] + breakpoints + [time_points]
            num_segments = len(model_assignments)
            num_models = max(model_assignments) + 1

            model_data = {m: [] for m in range(num_models)}

            for seg_idx in range(num_segments):
                start = full_breakpoints[seg_idx]
                end = full_breakpoints[seg_idx + 1]
                model = model_assignments[seg_idx]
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

            log_lik_list.append(total_ll)

        variance_dict[feat_idx] = np.var(log_lik_list)

    # Sort features by variance (descending)
    sorted_features = sorted(variance_dict.items(),
                           key=lambda x: x[1], reverse=True)
    sorted_variances = np.array([var for _, var in sorted_features])
    sorted_indices = np.array([idx for idx, _ in sorted_features])

    # # Determine k based on method
    # if auto_select:
    #     # Find largest gap in top 90% of features
    #     n_consider = max(2, int(num_features * 0.1))
    #     top_variances = sorted_variances[int(num_features * 0.9):n_consider]
    #     gaps = np.diff(top_variances)
    #     largest_gap_idx = np.argmin(gaps)
    #     k_selected = largest_gap_idx + 1
    # else:
    #     if k is None:
    #         raise ValueError("Must specify k or set auto_select=True")
    #     k_selected = min(k, num_features)

    # top_k_features = set(sorted_indices[:k_selected])

    # if return_variances:
    #     return top_k_features, variance_dict

    # return top_k_features

    # Determine k based on method
    if auto_select:
        # Find largest gap in middle 80% of features
        start_idx = int(num_features * 0.2)  # Start at 10th percentile
        end_idx = int(num_features * 0.8)     # End at 90th percentile
        
        middle_variances = sorted_variances[start_idx:end_idx]
        gaps = np.diff(middle_variances)
        largest_gap_idx = np.argmin(gaps)  # Gap in variance, so minimum difference
        k_selected = start_idx + largest_gap_idx + 1
    else:
        if k is None:
            raise ValueError("Must specify k or set auto_select=True")
        k_selected = min(k, num_features)

    top_k_features = set(sorted_indices[:k_selected])

    if return_variances:
        return top_k_features, variance_dict
    return top_k_features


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
            # possible_breaks = list(range(30, time_points - 30, 10))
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


def select_top_k_by_variance(likelihood_profiles: np.ndarray, 
                             k: int) -> Set[int]:
    """
    Select top-k features by variance of likelihood profiles (SSS criterion).
    
    Args:
        likelihood_profiles: (d, |C|) matrix where entry [j, i] = L(f_j | S_i)
        k: Number of features to select
        
    Returns:
        Set of k feature indices with highest segmentation sensitivity scores
    """
    num_features = likelihood_profiles.shape[0]
    
    # Compute variance for each feature
    variance_dict = {}
    for feat_idx in range(num_features):
        variance_dict[feat_idx] = np.var(likelihood_profiles[feat_idx, :])
    
    # Sort by variance (descending) and select top-k
    sorted_features = sorted(variance_dict.items(), 
                            key=lambda x: x[1], reverse=True)
    
    k_selected = min(k, num_features)
    top_k_features = set([idx for idx, _ in sorted_features[:k_selected]])
    
    return top_k_features

def compute_correlation_similarity(likelihood_profiles: np.ndarray) -> np.ndarray:
    """
    Compute similarity matrix based on correlation of likelihood profiles.
    """
    correlation_matrix = np.corrcoef(likelihood_profiles)
    similarity_matrix = (correlation_matrix + 1) / 2
    np.fill_diagonal(similarity_matrix, 1.0)
    return similarity_matrix



def variance_approach_selection(data: np.ndarray, k: int) -> Set[int]:
    """
    Variance approach: For each feature, run ALI to find its best segmentation.
    Then calculate variance of log-likelihoods when that feature is evaluated
    under all other features' segmentations.
    Select top-k features with highest variance.
    """

    num_features = data.shape[1]

    segmentation_params = {}

    for feat_idx in range(num_features):
        feat_data = data[:, feat_idx].reshape(-1, 1)

        segments_lower, segments_upper = 1, 7
        classes_lower, classes_upper = 1, 7
        min_size = 30

        bkps_plot, model_choices_plot, test_scores, cluster_labels, rounded_models = ALI(
            feat_data, segments_lower, segments_upper, classes_lower, classes_upper, min_size=min_size, verbose=False
        )

        segmentation_params[feat_idx] = {
            'bkps': bkps_plot,
            'model_assignments': model_choices_plot
        }

    variance_dict = {}

    for feat_idx in range(num_features):
        feat_data = data[:, feat_idx]
        log_lik_list = []

        for other_feat_idx in range(num_features):
            seg_params = segmentation_params[other_feat_idx]
            breakpoints = seg_params['bkps']
            model_assignments = seg_params['model_assignments']

            time_points = len(feat_data)
            full_breakpoints = [0] + breakpoints + [time_points]
            num_segments = len(model_assignments)
            num_models = max(model_assignments) + 1

            model_data = {m: [] for m in range(num_models)}

            for seg_idx in range(num_segments):
                start = full_breakpoints[seg_idx]
                end = full_breakpoints[seg_idx + 1]
                model = model_assignments[seg_idx]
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

            log_lik_list.append(total_ll)

        variance_dict[feat_idx] = np.var(log_lik_list)

    k = min(k, num_features)
    sorted_features = sorted(variance_dict.items(), key=lambda x: x[1], reverse=True)
    top_k_features = set([feat_idx for feat_idx, var in sorted_features[:k]])

    return top_k_features

def generate_simple_cluster_data(
    time_points: int,
    features_per_cluster: int,
    breakpoints: List[int],
    model_assignments: List[int],
    seed: int = None,
    prob_separation: float = 0.5,
    ensure_distinct: bool = True
) -> np.ndarray:
    if seed is not None:
        np.random.seed(seed)

    full_breakpoints = [0] + breakpoints + [time_points]
    num_segments = len(model_assignments)
    num_models = max(model_assignments) + 1

    matrix = np.zeros((time_points, features_per_cluster), dtype=int)

    if ensure_distinct:
        feature_model_probs = np.zeros((features_per_cluster, num_models))

        for f in range(features_per_cluster):
            if num_models == 2:
                base_probs = [
                    np.random.uniform(0.05, 0.25),
                    np.random.uniform(0.75, 0.95)
                ]
            elif num_models == 3:
                base_probs = [
                    np.random.uniform(0.05, 0.20),
                    np.random.uniform(0.45, 0.55),
                    np.random.uniform(0.80, 0.95)
                ]
            else:
                step = 0.9 / num_models
                base_probs = []
                for m in range(num_models):
                    centre = 0.05 + (m + 0.5) * step
                    width = step * 0.3
                    low = max(0.01, centre - width)
                    high = min(0.99, centre + width)
                    base_probs.append(np.random.uniform(low, high))

            if f > 0 and np.random.random() > 0.5:
                np.random.shuffle(base_probs)

            for m in range(num_models):
                feature_model_probs[f, m] = base_probs[m]
    else:
        feature_model_probs = np.zeros((features_per_cluster, num_models))

        for f in range(features_per_cluster):
            base_probs = []
            prob_lower = np.random.uniform(0.05, 0.15)
            for m in range(num_models):
                base_probs.append(np.random.uniform(prob_lower, prob_lower + 0.7))
                np.random.shuffle(base_probs)

            for m in range(num_models):
                feature_model_probs[f, m] = base_probs[m]

    for seg_idx in range(num_segments):
        start_idx = full_breakpoints[seg_idx]
        end_idx = full_breakpoints[seg_idx + 1]
        segment_length = end_idx - start_idx

        model_idx = model_assignments[seg_idx]

        for feature_idx in range(features_per_cluster):
            prob = feature_model_probs[feature_idx, model_idx]
            values = np.random.choice([0, 1], size=segment_length, p=[1-prob, prob])
            matrix[start_idx:end_idx, feature_idx] = values

    return matrix

class ExperimentRunner:
    def __init__(self):
        self.temporal_patterns = [
            {'breakpoints': [200], 'model_assignments': [0, 1], 'name': 'two_segments_1'},
            {'breakpoints': [500], 'model_assignments': [1, 0], 'name': 'two_segments_2'},
            {'breakpoints': [800], 'model_assignments': [1, 0], 'name': 'two_segments_3'},
            {'breakpoints': [100, 300, 450], 'model_assignments': [0, 1, 0, 2], 'name': 'four_segments_1'},
            {'breakpoints': [200, 700, 880], 'model_assignments': [0, 1, 2, 3], 'name': 'four_segments_2'},
            {'breakpoints': [300, 500, 800], 'model_assignments': [1, 0, 1, 0], 'name': 'four_segments_3'},
            {'breakpoints': [150, 300, 450, 600, 750, 900], 'model_assignments': [0, 1, 2, 1, 0, 1, 3], 'name': 'seven_segments_!'},
            {'breakpoints': [50, 150, 450, 700, 770, 900], 'model_assignments': [1, 0, 1, 0, 1, 0, 1], 'name': 'seven_segments_2'},
            {'breakpoints': [60, 320, 470, 600, 800, 950], 'model_assignments': [0, 1, 2, 3, 0, 4, 3], 'name': 'seven_segments_3'},
            {'breakpoints': [60, 320, 470, 600, 800, 950], 'model_assignments': [4, 1, 5, 3, 0, 2, 6], 'name': 'seven_segments_4'},
            {'breakpoints': [50, 320, 470, 666, 820, 950], 'model_assignments': [0, 1, 2, 0, 1, 2, 0], 'name': 'seven_segments_5'},
            {'breakpoints': [100, 200, 450, 550, 700, 900], 'model_assignments': [5, 1, 5, 2, 3, 4, 0], 'name': 'seven_segments_6'},
            {'breakpoints': [90, 140, 222, 340, 401, 500, 643, 733, 845, 940], 'model_assignments': [3, 0, 3, 2, 3, 4, 1, 4, 5, 0, 2], 'name': 'many_segs_1'},
            {'breakpoints': [50, 80, 180, 340, 443, 540, 643, 788, 889, 950], 'model_assignments': [0, 1, 0, 2, 0, 2, 1, 3, 1, 0, 2], 'name': 'many_segs_2'}, 
            {'breakpoints': [79, 180, 222, 320, 421, 560, 646, 753, 845, 900], 'model_assignments': [5, 4, 5, 0, 2, 0, 1, 0, 2, 3, 4], 'name': 'many_segs_3'}
        ]
        num_seeds = 20
        self.seeds = list(range(num_seeds))

    def create_dataset(self, signal_features: int, noise_features: int,
                      signal_pattern: Dict, seed: int) -> Tuple[np.ndarray, Set[int]]:
        signal_data = generate_simple_cluster_data(
            time_points=1000,
            features_per_cluster=signal_features,
            breakpoints=signal_pattern['breakpoints'],
            model_assignments=signal_pattern['model_assignments'],
            seed=seed,
            prob_separation=0.5,
            ensure_distinct=True
        )

        noise_datasets = []
        for i in range(noise_features):
            signal_num_segments = len(signal_pattern['model_assignments'])

            np.random.seed(seed)
            num_noise_segments = np.random.randint(3, signal_num_segments + 3)

            if num_noise_segments == 1:
                noise_breakpoints = []
                noise_assignments = [0]
            else:
                possible_bps = list(range(50, 1000, 50))
                noise_breakpoints = sorted(np.random.choice(
                    possible_bps,
                    size=num_noise_segments - 1,
                    replace=False
                ).tolist())

                max_models = min(10, num_noise_segments)
                noise_assignments = [0]

                for _ in range(num_noise_segments - 1):
                    available_models = [m for m in range(max_models) if m != noise_assignments[-1]]
                    next_model = np.random.choice(available_models)
                    noise_assignments.append(next_model)

            noise_data = generate_simple_cluster_data(
                time_points=1000,
                features_per_cluster=1,
                breakpoints=noise_breakpoints,
                model_assignments=noise_assignments,
                seed=seed + (i + 1) * 100,
                prob_separation=0.5,
                ensure_distinct=False
            )
            noise_datasets.append(noise_data)

        if noise_datasets:
            combined_data = np.hstack([signal_data] + noise_datasets)
        else:
            combined_data = signal_data

        ground_truth_signal = set(range(0, signal_features))

        return combined_data, ground_truth_signal

    def run_single_test(self, method_name: str, data: np.ndarray,
                ground_truth: Set[int], k_select: int, **kwargs) -> Dict:
        if method_name == 'variance_approach':
            selected_features = variance_approach_selection(data, k_select)
            gains = []

        elif method_name == 'random':
            seed = kwargs.get('seed', 42)
            selected_features = random_selection(data, k_select, seed)
            gains = []

        elif method_name == 'temporal_variance':
            selected_features = temporal_variance_selection(data, k_select)
            gains = []

        elif method_name == 'pelt':
            penalty = kwargs.get('penalty', 2)
            selected_features = pelt_breakpoint_selection(data, k_select, penalty=penalty)
            gains = []

        else:
            raise ValueError(f"Unknown method: {method_name}")

        overlap = len(selected_features & ground_truth)
        recall = overlap / len(ground_truth) if len(ground_truth) > 0 else 0
        precision = overlap / len(selected_features) if len(selected_features) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return {
            'method': method_name,
            'selected_features': list(selected_features),
            'overlap': overlap,
            'recall': recall,
            'precision': precision,
            'f1_score': f1_score,
            'total_mutual_information': sum(gains) if gains else 0
        }


def experiment_1_noise_increase():
    print("=" * 80)
    print("EXPERIMENT 1: NOISE INCREASE")
    print("=" * 80)

    runner = ExperimentRunner()
    signal_features = 20
    noise_ranges = [20, 25, 30, 50, 100] #, 200, 500, 1000]

    pelt_penalties = [1, 2, 3, 5, 10, 15, 20]

    # methods = ['variance_approach', 'random', 'temporal_variance'] + [f'pelt_pen{p}' for p in pelt_penalties]
    methods = []

    test_counter = 1
    total_tests = len(noise_ranges) * len(runner.temporal_patterns) * len(runner.seeds)
    results = []

    for noise_count in noise_ranges:
        print(f"\nTesting with {noise_count} noise features...")

        pattern_f1_scores = {method: [] for method in methods}
        pattern_f1_scores['random_seg_variance'] = []
        pattern_f1_scores['random_seg_variance_auto'] = []

        for pattern in runner.temporal_patterns:
            for seed in runner.seeds:
                print(f"Running config {test_counter} of {total_tests}")
                test_counter += 1
                data, ground_truth = runner.create_dataset(
                    signal_features=signal_features,
                    noise_features=noise_count,
                    signal_pattern=pattern,
                    seed=seed
                )

                # bin_plot(data)

                k_select = signal_features

                # Run random seg variance ONCE and get both results
                selected_manual, variance_dict = random_segmentation_variance_selection(
                    data, k_select, n_random_segs=100, seed=seed,
                    auto_select=False, return_variances=True
                )

                # Manual k result
                overlap_manual = len(selected_manual & ground_truth)
                recall_manual = overlap_manual / len(ground_truth) if len(ground_truth) > 0 else 0
                precision_manual = overlap_manual / len(selected_manual) if len(selected_manual) > 0 else 0
                f1_manual = 2 * (precision_manual * recall_manual) / (precision_manual + recall_manual) if (precision_manual + recall_manual) > 0 else 0
                pattern_f1_scores['random_seg_variance'].append(f1_manual)

                # Auto k result using same variances
                sorted_features = sorted(variance_dict.items(),
                                        key=lambda x: x[1], reverse=True)
                sorted_variances = np.array([var for _, var in sorted_features])
                sorted_indices = np.array([idx for idx, _ in sorted_features])

                # Log-scale gap method to find transition from noise to signal
                # Add small constant to handle zero variances
                # Log-scale gap method to find transition from noise to signal
                log_variances = np.log(sorted_variances + 1e-10)
                log_gaps = np.diff(log_variances)

                # Consider middle 80% (exclude top and bottom 10%)
                start_idx = max(1, int(data.shape[1] * 0.1))
                end_idx = int(data.shape[1] * 0.9)

                # Ensure end_idx doesn't exceed array bounds
                end_idx = min(end_idx, len(log_gaps))

                # Only consider gaps in middle 80%
                log_gaps_considered = log_gaps[start_idx:end_idx]
                largest_log_gap_idx = np.argmin(log_gaps_considered)
                k_auto = start_idx + largest_log_gap_idx + 1

                selected_auto = set(sorted_indices[:k_auto])

                overlap_auto = len(selected_auto & ground_truth)
                recall_auto = overlap_auto / len(ground_truth) if len(ground_truth) > 0 else 0
                precision_auto = overlap_auto / len(selected_auto) if len(selected_auto) > 0 else 0
                f1_auto = 2 * (precision_auto * recall_auto) / (precision_auto + recall_auto) if (precision_auto + recall_auto) > 0 else 0
                pattern_f1_scores['random_seg_variance_auto'].append(f1_auto)
                # print(f"Recall for auto_k: {recall_auto}")
                # print(f"Precision for auto_k: {precision_auto}")

                # # Plot Variances
                # plt.figure(figsize=(12, 6))
                # feature_indices = [idx for idx, _ in sorted_features]
                # variances = [var for _, var in sorted_features]
                # colors = ['red' if idx in ground_truth else 'blue' for idx in feature_indices]
                # plt.scatter(range(len(feature_indices)), variances, c=colors, alpha=0.6)
                # plt.axvline(x=k_select, color='green', linestyle='--', linewidth=2, label=f'Manual k={k_select}')
                # plt.axvline(x=k_auto, color='orange', linestyle='--', linewidth=2, label=f'Auto k={k_auto}')
                # plt.xlabel('Feature Rank (sorted by variance)')
                # plt.ylabel('Variance')
                # plt.title(f'Feature Variance Rankings\nNoise={noise_count}, Pattern={pattern["name"]}, Seed={seed}')
                # plt.legend(['Signal features', 'Noise features']) #, f'Manual k={k_select}', f'Auto k={k_auto}'])
                # plt.grid(True, alpha=0.3)
                # plt.tight_layout()
                # plt.show()

                # Run other methods
                for method in methods:
                    if method.startswith('pelt_pen'):
                        penalty = int(method.split('pen')[1])
                        result = runner.run_single_test(
                            'pelt', data, ground_truth, k_select,
                            signal_pattern=pattern, seed=seed, penalty=penalty
                        )
                        result['method'] = method
                    else:
                        result = runner.run_single_test(
                            method, data, ground_truth, k_select,
                            signal_pattern=pattern, seed=seed
                        )
                    pattern_f1_scores[method].append(result['f1_score'])
                    

        # Aggregate results for all methods
        for method in methods + ['random_seg_variance', 'random_seg_variance_auto']:
        # for method in methods + ['random_seg_variance']:
            results.append({
                'noise_features': noise_count,
                'method': method,
                'mean_f1': np.mean(pattern_f1_scores[method]),
                'std_f1': np.std(pattern_f1_scores[method])
            })

    return pd.DataFrame(results)


def experiment_2_signal_diversity():
    print("=" * 80)
    print("EXPERIMENT 2: SIGNAL PATTERN DIVERSITY")
    print("=" * 80)

    runner = ExperimentRunner()

    total_signal_features = 300
    total_noise_features = 300

    signal_cluster_counts = [1, 2, 3, 5, 6, 10, 15]

    pelt_penalties = [1, 2, 3, 5, 10, 15, 20]

    # methods = ['variance_approach', 'random', 'temporal_variance'] + [f'pelt_pen{p}' for p in pelt_penalties]
    methods = []

    results = []

    for num_clusters in signal_cluster_counts:
        print(f"\nTesting with {num_clusters} distinct signal clusters... (out of {len(signal_cluster_counts)})")

        if total_signal_features % num_clusters != 0:
            print(f"  Skipping {num_clusters} clusters (doesn't divide {total_signal_features} evenly)")
            continue

        features_per_cluster = total_signal_features // num_clusters

        cluster_f1_scores = {method: [] for method in methods}
        cluster_f1_scores['random_seg_variance'] = []
        cluster_f1_scores['random_seg_variance_auto'] = []

        for seed in runner.seeds:

            np.random.seed(seed)

            if num_clusters <= len(runner.temporal_patterns):
                # Randomly sample num_clusters patterns without replacement
                selected_patterns = np.random.choice(
                    len(runner.temporal_patterns),
                    size=num_clusters,
                    replace=False
                )
            else:
                # If we need more clusters than available patterns, sample with replacement
                selected_patterns = np.random.choice(
                    len(runner.temporal_patterns),
                    size=num_clusters,
                    replace=True
                )

            signal_datasets = []

            for cluster_idx in range(num_clusters):
                pattern_idx = cluster_idx % len(runner.temporal_patterns)
                pattern = runner.temporal_patterns[pattern_idx]

                signal_data = generate_simple_cluster_data(
                    time_points=1000,
                    features_per_cluster=features_per_cluster,
                    breakpoints=pattern['breakpoints'],
                    model_assignments=pattern['model_assignments'],
                    seed=seed + cluster_idx * 100,
                    prob_separation=0.5,
                    ensure_distinct=True
                )
                signal_datasets.append(signal_data)

            noise_datasets = []
            for i in range(total_noise_features):
                signal_num_segments = len(runner.temporal_patterns[0]['model_assignments'])

                np.random.seed(seed)
                num_noise_segments = np.random.randint(3, signal_num_segments + 3)

                if num_noise_segments == 1:
                    noise_breakpoints = []
                    noise_assignments = [0]
                else:
                    possible_bps = list(range(50, 1000, 50))
                    noise_breakpoints = sorted(np.random.choice(
                        possible_bps,
                        size=num_noise_segments - 1,
                        replace=False
                    ).tolist())

                    max_models = min(10, num_noise_segments)
                    noise_assignments = [0]

                    for _ in range(num_noise_segments - 1):
                        available_models = [m for m in range(max_models) if m != noise_assignments[-1]]
                        next_model = np.random.choice(available_models)
                        noise_assignments.append(next_model)

                noise_data = generate_simple_cluster_data(
                    time_points=1000,
                    features_per_cluster=1,
                    breakpoints=noise_breakpoints,
                    model_assignments=noise_assignments,
                    seed=seed + i + 1000,
                    prob_separation=0.5,
                    ensure_distinct=False
                )
                noise_datasets.append(noise_data)

            combined_data = np.hstack(signal_datasets + noise_datasets)
            ground_truth = set(range(0, total_signal_features))

            # bin_plot(combined_data)

            k_select = total_signal_features

            # Run random seg variance ONCE
            selected_manual, variance_dict = random_segmentation_variance_selection(
                combined_data, k_select, n_random_segs=100, seed=seed,
                auto_select=False, return_variances=True
            )

            # Manual k result
            overlap_manual = len(selected_manual & ground_truth)
            recall_manual = overlap_manual / len(ground_truth) if len(ground_truth) > 0 else 0
            precision_manual = overlap_manual / len(selected_manual) if len(selected_manual) > 0 else 0
            f1_manual = 2 * (precision_manual * recall_manual) / (precision_manual + recall_manual) if (precision_manual + recall_manual) > 0 else 0
            cluster_f1_scores['random_seg_variance'].append(f1_manual)

            # Auto k result
            sorted_features = sorted(variance_dict.items(),
                                    key=lambda x: x[1], reverse=True)
            sorted_variances = np.array([var for _, var in sorted_features])
            sorted_indices = np.array([idx for idx, _ in sorted_features])

            # Log-scale gap method to find transition from noise to signal
            # Add small constant to handle zero variances
            # Log-scale gap method to find transition from noise to signal
            log_variances = np.log(sorted_variances + 1e-10)
            log_gaps = np.diff(log_variances)

            # Consider middle 80% (exclude top and bottom 10%)
            start_idx = max(1, int(combined_data.shape[1] * 0.1))
            end_idx = int(combined_data.shape[1] * 0.9)

            # Ensure end_idx doesn't exceed array bounds
            end_idx = min(end_idx, len(log_gaps))

            # Only consider gaps in middle 80%
            log_gaps_considered = log_gaps[start_idx:end_idx]
            largest_log_gap_idx = np.argmin(log_gaps_considered)
            k_auto = start_idx + largest_log_gap_idx + 1

            selected_auto = set(sorted_indices[:k_auto])

            overlap_auto = len(selected_auto & ground_truth)
            recall_auto = overlap_auto / len(ground_truth) if len(ground_truth) > 0 else 0
            precision_auto = overlap_auto / len(selected_auto) if len(selected_auto) > 0 else 0
            f1_auto = 2 * (precision_auto * recall_auto) / (precision_auto + recall_auto) if (precision_auto + recall_auto) > 0 else 0
            cluster_f1_scores['random_seg_variance_auto'].append(f1_auto)
            print(f"Recall for auto_k: {recall_auto}")
            print(f"Precision for auto_k: {precision_auto}")


            # # Plot Variances
            # plt.figure(figsize=(12, 6))
            # feature_indices = [idx for idx, _ in sorted_features]
            # variances = [var for _, var in sorted_features]
            # colors = ['red' if idx in ground_truth else 'blue' for idx in feature_indices]
            # plt.scatter(range(len(feature_indices)), variances, c=colors, alpha=0.6)
            # plt.axvline(x=k_select, color='green', linestyle='--', linewidth=2, label=f'Manual k={k_select}')
            # plt.axvline(x=k_auto, color='orange', linestyle='--', linewidth=2, label=f'Auto k={k_auto}')
            # plt.xlabel('Feature Rank (sorted by variance)')
            # plt.ylabel('Variance')
            # plt.title(f'Feature Variance Rankings\nNoise={total_noise_features}, Pattern={pattern["name"]}, Seed={seed}')
            # plt.legend(['Signal features', 'Noise features']) #, f'Manual k={k_select}', f'Auto k={k_auto}'])
            # plt.grid(True, alpha=0.3)
            # plt.tight_layout()
            # plt.show()

            # Other methods
            for method in methods:
                if method.startswith('pelt_pen'):
                    penalty = int(method.split('pen')[1])
                    result = runner.run_single_test(
                        'pelt', combined_data, ground_truth, k_select,
                        signal_pattern=runner.temporal_patterns[0], seed=seed, penalty=penalty
                    )
                    result['method'] = method
                else:
                    result = runner.run_single_test(
                        method, combined_data, ground_truth, k_select,
                        signal_pattern=runner.temporal_patterns[0], seed=seed
                    )

                cluster_f1_scores[method].append(result['f1_score'])

        for method in methods + ['random_seg_variance', 'random_seg_variance_auto']:
        # for method in methods + ['random_seg_variance']:
            results.append({
                'num_signal_clusters': num_clusters,
                'features_per_cluster': features_per_cluster,
                'method': method,
                'mean_f1': np.mean(cluster_f1_scores[method]),
                'std_f1': np.std(cluster_f1_scores[method])
            })

    return pd.DataFrame(results)


def experiment_3_random_seg_sensitivity():
    """
    Test sensitivity of random segmentation variance approach to:
    (a) Number of random segmentations sampled (unrestricted complexity)
    (b) Number of random segmentations with fixed k=2, h=2 complexity
    """
    runner = ExperimentRunner()
    signal_features = 50
    noise_features = 50
    n_random_values = list(range(2, 101))
    
    results_unrestricted = []
    results_fixed_complexity = []
    
    for n_random in n_random_values:
        print(f"\nTesting with {n_random} random segmentations...")
        
        pattern_f1_unrestricted = []
        pattern_f1_fixed = []
        
        for pattern in runner.temporal_patterns:
            for seed in runner.seeds:
                data, ground_truth = runner.create_dataset(
                    signal_features=signal_features,
                    noise_features=noise_features,
                    signal_pattern=pattern,
                    seed=seed
                )
                
                # (a) Unrestricted complexity sampling
                selected_unrestricted = random_segmentation_variance_selection(
                    data, k=signal_features, n_random_segs=n_random,
                    seed=seed * 1000 + n_random, auto_select=False,
                    fixed_complexity=None
                )
                
                overlap_unr = len(selected_unrestricted & ground_truth)
                recall_unr = overlap_unr / len(ground_truth) if len(ground_truth) > 0 else 0
                precision_unr = overlap_unr / len(selected_unrestricted) if len(selected_unrestricted) > 0 else 0
                f1_unr = 2 * (precision_unr * recall_unr) / (precision_unr + recall_unr) if (precision_unr + recall_unr) > 0 else 0
                pattern_f1_unrestricted.append(f1_unr)
                
                # (b) Fixed k=2, h=2 complexity
                selected_fixed = random_segmentation_variance_selection(
                    data, k=signal_features, n_random_segs=n_random,
                    seed=seed * 1000 + n_random, auto_select=False,
                    fixed_complexity=(2, 2)
                )
                
                overlap_fix = len(selected_fixed & ground_truth)
                recall_fix = overlap_fix / len(ground_truth) if len(ground_truth) > 0 else 0
                precision_fix = overlap_fix / len(selected_fixed) if len(selected_fixed) > 0 else 0
                f1_fix = 2 * (precision_fix * recall_fix) / (precision_fix + recall_fix) if (precision_fix + recall_fix) > 0 else 0
                pattern_f1_fixed.append(f1_fix)
        
        results_unrestricted.append({
            'n_random_segs': n_random,
            'condition': 'unrestricted',
            'mean_f1': np.mean(pattern_f1_unrestricted),
            'std_f1': np.std(pattern_f1_unrestricted)
        })
        
        results_fixed_complexity.append({
            'n_random_segs': n_random,
            'condition': 'fixed_k2_h2',
            'mean_f1': np.mean(pattern_f1_fixed),
            'std_f1': np.std(pattern_f1_fixed)
        })
    
    # Combine results with condition indicator
    df_unrestricted = pd.DataFrame(results_unrestricted)
    df_fixed = pd.DataFrame(results_fixed_complexity)
    combined_results = pd.concat([df_unrestricted, df_fixed], ignore_index=True)
    
    return combined_results

def plot_experiments(noise_results, signal_results, sensitivity_results):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Define colour scheme
    method_colours = {
        'variance_approach': '#1f77b4',
        'random_seg_variance': '#ff7f0e',
        'random_seg_variance_auto': '#ff4500',
        'random': '#2ca02c',
        'temporal_variance': '#d62728',
        'pelt_pen1': '#9467bd',
        'pelt_pen2': '#8c564b',
        'pelt_pen3': '#e377c2',
        'pelt_pen5': '#7f7f7f',
        'pelt_pen10': '#bcbd22',
        'pelt_pen15': '#17becf',
        'pelt_pen20': '#e7969c'
    }
    
    method_labels = {
        'variance_approach': 'Variance Approach',
        'random_seg_variance': 'Random Seg Variance (fixed k)',
        'random_seg_variance_auto': 'Random Seg Variance (auto k)',
        'random': 'Random',
        'temporal_variance': 'Temporal Variance',
        'pelt_pen1': 'PELT (pen=1)',
        'pelt_pen2': 'PELT (pen=2)',
        'pelt_pen3': 'PELT (pen=3)',
        'pelt_pen5': 'PELT (pen=5)',
        'pelt_pen10': 'PELT (pen=10)',
        'pelt_pen15': 'PELT (pen=15)',
        'pelt_pen20': 'PELT (pen=20)'
    }
    
    # Plot 1: Noise Robustness
    ax1 = axes[0]
    methods = noise_results['method'].unique()
    for method in methods:
        method_data = noise_results[noise_results['method'] == method]
        colour = method_colours.get(method, '#000000')
        label = method_labels.get(method, method)
        marker = 'o' if not method.startswith('pelt_pen') else 's'
        linestyle = '--' if method == 'random_seg_variance_auto' else '-'
        ax1.plot(method_data['noise_features'], method_data['mean_f1'],
                marker=marker, linewidth=2, label=label, markersize=6,
                color=colour, linestyle=linestyle)
    
    ax1.set_xlabel('Number of Noise Features')
    ax1.set_ylabel('Mean F1 Score')
    ax1.set_title('Performance vs Noise Level')
    ax1.legend(fontsize=8, loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Signal Diversity
    ax2 = axes[1]
    for method in methods:
        method_data = signal_results[signal_results['method'] == method]
        colour = method_colours.get(method, '#000000')
        label = method_labels.get(method, method)
        marker = 'o' if not method.startswith('pelt_pen') else 's'
        linestyle = '--' if method == 'random_seg_variance_auto' else '-'
        ax2.plot(method_data['num_signal_clusters'], method_data['mean_f1'],
                marker=marker, linewidth=2, label=label, markersize=6,
                color=colour, linestyle=linestyle)
    
    ax2.set_xlabel('Number of Signal Clusters')
    ax2.set_ylabel('Mean F1 Score')
    ax2.set_title('Performance vs Signal Diversity')
    ax2.legend(fontsize=8, loc='best')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Collection Size Sensitivity (Unrestricted vs Fixed Complexity)
    ax3 = axes[2]
    
    # Check if sensitivity_results contains condition column (new format)
    if 'condition' in sensitivity_results.columns:
        # New format with two conditions
        unrestricted = sensitivity_results[sensitivity_results['condition'] == 'unrestricted']
        fixed = sensitivity_results[sensitivity_results['condition'] == 'fixed_k2_h2']
        
        ax3.plot(unrestricted['n_random_segs'], unrestricted['mean_f1'],
                marker='o', linewidth=2, color='#ff7f0e', markersize=6,
                label='Unrestricted Complexity')
        
        ax3.plot(fixed['n_random_segs'], fixed['mean_f1'],
                marker='s', linewidth=2, color='#2ca02c', markersize=6,
                label='Fixed k=2, h=2')
        
        ax3.set_title('Collection Size Sensitivity')
    else:
        # Old format with single condition
        ax3.plot(sensitivity_results['n_random_segs'], sensitivity_results['mean_f1'],
                marker='D', linewidth=2, color='darkred', markersize=6,
                label='Random Seg Variance')
        
        ax3.set_title('Sensitivity to Sample Size')
    
    ax3.set_xlabel('Number of Random Segmentations')
    ax3.set_ylabel('Mean F1 Score')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def create_results_table(noise_results, signal_results, sensitivity_results):
    print("\n" + "="*80)
    print("MAIN RESULTS TABLE")
    print("="*80)

    method_labels = {
        'variance_approach': 'Variance Approach',
        'random_seg_variance': 'Random Seg Variance (fixed k)',
        'random_seg_variance_auto': 'Random Seg Variance (auto k)',
        'random': 'Random Selection',
        'temporal_variance': 'Temporal Variance',
        'entropy_rate_order1': 'Entropy Rate (order 1)',
        'entropy_rate_order2': 'Entropy Rate (order 2)',
        'sample_entropy': 'Sample Entropy',
        'pelt_pen1': 'PELT (penalty=1)',
        'pelt_pen2': 'PELT (penalty=2)',
        'pelt_pen3': 'PELT (penalty=3)',
        'pelt_pen5': 'PELT (penalty=5)',
        'pelt_pen10': 'PELT (penalty=10)',
        'pelt_pen15': 'PELT (penalty=15)',
        'pelt_pen20': 'PELT (penalty=20)'
    }

    print("\n1. NOISE INCREASE EXPERIMENT")
    print("-" * 40)

    available_noise_levels = sorted(noise_results['noise_features'].unique())
    key_noise_levels = available_noise_levels

    for noise_level in key_noise_levels:
        print(f"\nNoise Features: {noise_level}")
        subset = noise_results[noise_results['noise_features'] == noise_level]
        subset_sorted = subset.sort_values('mean_f1', ascending=False)
        for _, row in subset_sorted.iterrows():
            method_name = method_labels.get(row['method'], row['method'])
            print(f"  {method_name:40}: {row['mean_f1']:.3f} ± {row['std_f1']:.3f}")

    print("\n2. SIGNAL DIVERSITY EXPERIMENT")
    print("-" * 40)

    available_cluster_counts = sorted(signal_results['num_signal_clusters'].unique())
    key_cluster_counts = available_cluster_counts

    for cluster_count in key_cluster_counts:
        print(f"\nSignal Clusters: {cluster_count}")
        subset = signal_results[signal_results['num_signal_clusters'] == cluster_count]
        subset_sorted = subset.sort_values('mean_f1', ascending=False)
        for _, row in subset_sorted.iterrows():
            method_name = method_labels.get(row['method'], row['method'])
            print(f"  {method_name:40}: {row['mean_f1']:.3f} ± {row['std_f1']:.3f}")

    print("\n3. COLLECTION SIZE SENSITIVITY ANALYSIS")
    print("-" * 40)
    
    # Check if new format with conditions
    if 'condition' in sensitivity_results.columns:
        unrestricted = sensitivity_results[sensitivity_results['condition'] == 'unrestricted']
        fixed = sensitivity_results[sensitivity_results['condition'] == 'fixed_k2_h2']
        
        print("\n(a) Unrestricted Complexity Sampling:")
        print(f"{'n_random':>10} {'Mean F1':>10} {'Std F1':>10}")
        print("-" * 32)
        for _, row in unrestricted.iterrows():
            print(f"{row['n_random_segs']:>10} {row['mean_f1']:>10.3f} {row['std_f1']:>10.3f}")
        
        print("\n(b) Fixed k=2, h=2 Complexity:")
        print(f"{'n_random':>10} {'Mean F1':>10} {'Std F1':>10}")
        print("-" * 32)
        for _, row in fixed.iterrows():
            print(f"{row['n_random_segs']:>10} {row['mean_f1']:>10.3f} {row['std_f1']:>10.3f}")
        
        # Saturation analysis for both conditions
        print("\nSaturation Analysis:")
        
        # Unrestricted saturation
        f1_unr = unrestricted['mean_f1'].values
        n_unr = unrestricted['n_random_segs'].values
        if len(f1_unr) > 1:
            improvements_unr = np.diff(f1_unr)
            marginal_gains_unr = improvements_unr / np.diff(n_unr)
            saturation_indices_unr = np.where(np.abs(marginal_gains_unr) < 0.0001)[0]
            if len(saturation_indices_unr) > 0:
                saturation_n_unr = n_unr[saturation_indices_unr[0] + 1]
                print(f"  Unrestricted: Saturation at n_random ≈ {saturation_n_unr}")
            else:
                print(f"  Unrestricted: No saturation observed")
        
        # Fixed complexity saturation
        f1_fix = fixed['mean_f1'].values
        n_fix = fixed['n_random_segs'].values
        if len(f1_fix) > 1:
            improvements_fix = np.diff(f1_fix)
            marginal_gains_fix = improvements_fix / np.diff(n_fix)
            saturation_indices_fix = np.where(np.abs(marginal_gains_fix) < 0.0001)[0]
            if len(saturation_indices_fix) > 0:
                saturation_n_fix = n_fix[saturation_indices_fix[0] + 1]
                print(f"  Fixed k=2, h=2: Saturation at n_random ≈ {saturation_n_fix}")
            else:
                print(f"  Fixed k=2, h=2: No saturation observed")
        
        # Performance comparison at n=50
        if 50 in n_unr and 50 in n_fix:
            f1_unr_50 = unrestricted[unrestricted['n_random_segs'] == 50]['mean_f1'].values[0]
            f1_fix_50 = fixed[fixed['n_random_segs'] == 50]['mean_f1'].values[0]
            diff = f1_unr_50 - f1_fix_50
            print(f"\nPerformance at n=50:")
            print(f"  Unrestricted: {f1_unr_50:.3f}")
            print(f"  Fixed k=2, h=2: {f1_fix_50:.3f}")
            print(f"  Difference: {diff:+.3f}")
            
            if abs(diff) < 0.05:
                print("  → Comparable performance suggests discrimination arises from breakpoint diversity")
            elif f1_unr_50 > f1_fix_50:
                print("  → Superior unrestricted performance indicates value of exploring varied structural complexities")
            else:
                print("  → Unexpected result warrants further investigation")
    
    else:
        # Old format (backward compatibility)
        print("\nPerformance across sampling intensities:")
        for _, row in sensitivity_results.iterrows():
            print(f"  n_random = {row['n_random_segs']:4}: "
                  f"{row['mean_f1']:.3f} ± {row['std_f1']:.3f}")
        
        f1_values = sensitivity_results['mean_f1'].values
        n_values = sensitivity_results['n_random_segs'].values
        
        if len(f1_values) > 1:
            improvements = np.diff(f1_values)
            marginal_gains = improvements / np.diff(n_values)
            
            saturation_indices = np.where(np.abs(marginal_gains) < 0.0001)[0]
            if len(saturation_indices) > 0:
                saturation_n = n_values[saturation_indices[0] + 1]
                print(f"\nSuggested saturation point: n_random ≈ {saturation_n}")
            else:
                print(f"\nNo saturation observed. Consider testing larger n_random values.")

    print("\n4. AGGREGATE PERFORMANCE SUMMARY")
    print("-" * 40)
    print("\nMethod ranking (averaged across Experiments 1 and 2):")

    all_methods = noise_results['method'].unique()
    method_averages = {}

    for method in all_methods:
        noise_avg = noise_results[noise_results['method'] == method]['mean_f1'].mean()
        signal_avg = signal_results[signal_results['method'] == method]['mean_f1'].mean()
        method_averages[method] = (noise_avg + signal_avg) / 2

    sorted_methods = sorted(method_averages.items(), key=lambda x: x[1], reverse=True)

    print(f"\n{'Method':<40} {'Mean F1':>10}")
    print("-" * 52)
    for method, avg_f1 in sorted_methods:
        method_name = method_labels.get(method, method)
        print(f"{method_name:<40} {avg_f1:>10.3f}")

def run_all_experiments():
    print("FEATURE SELECTION: EVALUATION")
    print("\n" + "="*80)

    np.random.seed(42)

    try:
        print("Starting experiments...")

        noise_results = experiment_1_noise_increase()
        signal_results = experiment_2_signal_diversity()
        sensitivity_results = experiment_3_random_seg_sensitivity()

        print("\n" + "="*80)
        print("ALL EXPERIMENTS COMPLETED")
        print("="*80)

        create_results_table(noise_results, signal_results, sensitivity_results)

        print("\nGenerating plots...")
        try:
            fig = plot_experiments(noise_results, signal_results, sensitivity_results)
            plt.savefig("CSVR_auto_vs_fixed_results9.png")
        except Exception as e:
            print(f"Warning: Could not generate plots: {e}")
            fig = None

        return {
            'noise_results': noise_results,
            'signal_results': signal_results,
            'sensitivity_results': sensitivity_results,
            'figure': fig
        }

    except Exception as e:
        print(f"\nERROR DURING EXPERIMENTS: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    results = run_all_experiments()

    if results:
        print("\nEXPERIMENTS COMPLETED SUCCESSFULLY")
        print("\nResults saved in 'results' dictionary")
        print("Access via: results['noise_results'], results['signal_results'], etc.")
    else:
        print("Experiments failed. Check error messages above.")
