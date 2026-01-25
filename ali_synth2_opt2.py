import subprocess
import math
import numpy as np
import pandas as pd
import ruptures as rpt
from ruptures.base import BaseCost
from matplotlib.ticker import Formatter
import random
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import seaborn as sns
import time
from collections import Counter
from cpd import BottomUpPerson


def holdout_creator(data, holdout_percent, psi=None, seed=42):
    """
    Creates a holdout set from the given binary data. It randomly selects a specified percentage of rows to be in the holdout set.

    Parameters:
        data (DataFrame or NumPy array): The input data.
        holdout_percent (float): The proportion of data points to include in the holdout set (e.g., 0.15 for 15%).
        psi (optional): Person starts to not holdout.
        seed (int, optional): An integer seed for reproducibility of random selections.

    Returns:
        majority_array (DataFrame or NumPy array): The majority class from the original data.
        holdout_mask_df (DataFrame): Indicating which rows are in the holdout set.
        minority_array (DataFrame or NumPy array): The minority class from the original data.
    """
    if isinstance(data, pd.DataFrame):
        data_array = data.values
        orig_indices = data.index.values if data.index.name == 'Orig_place' else np.arange(len(data))
    else:
        data_array = np.asarray(data)
        orig_indices = np.arange(len(data_array))
    
    n_samples = data_array.shape[0]
    n_holdout = int(n_samples * holdout_percent)
    
    if psi is not None:
        psi_set = set(psi)
        eligible_indices = np.array([i for i in range(n_samples) if i not in psi_set])
    else:
        eligible_indices = np.arange(n_samples)
    
    np.random.seed(seed)
    holdout_positions = np.random.choice(len(eligible_indices), size=n_holdout, replace=False)
    holdout_indices = eligible_indices[holdout_positions]
    
    holdout_mask = np.zeros(n_samples, dtype=bool)
    holdout_mask[holdout_indices] = True
    
    # Build DataFrames with Orig_place column to maintain compatibility
    binary_array = pd.DataFrame(data_array)
    binary_array.insert(0, 'Orig_place', orig_indices)
    
    majority_array = binary_array[~holdout_mask].reset_index(drop=True)
    minority_array = binary_array[holdout_mask].reset_index(drop=True)
    holdout_mask_df = pd.DataFrame(holdout_mask)
    
    return majority_array, holdout_mask_df, minority_array


def model_calculator1(binary_data, model_ranges):
    """
    Calculates the frequency of each variable being 1 within specified segments.

    Parameters:
        binary_data (NumPy array or DataFrame): The input data.
        model_ranges (dict): A dictionary where keys are model names and values are lists of index pairs indicating segments for each model.

    Returns:
        result (dict): Mapping each model to a list of frequencies representing the proportion of 1s in each variable for that model.
    """
    if isinstance(binary_data, np.ndarray):
        binary_array = binary_data
    elif isinstance(binary_data, pd.DataFrame):
        binary_array = binary_data.values
    elif isinstance(binary_data, list):
        binary_array = np.array(binary_data)
    else:
        raise ValueError("Unsupported input type. Input must be either a NumPy array, a Pandas DataFrame, or a list of lists.")

    result = {}
    num_var = binary_array.shape[1]

    for model, indices_list in model_ranges.items():
        # Create boolean mask for all time points belonging to this model
        mask = np.zeros(binary_array.shape[0], dtype=bool)
        for start, end in indices_list:
            mask[start:end+1] = True
        
        # Vectorised computation: sum over selected time points
        model_data = binary_array[mask]
        if len(model_data) > 0:
            frequencies = model_data.sum(axis=0) / len(model_data)
        else:
            frequencies = np.zeros(num_var)
        
        result[model] = frequencies.tolist()
    
    return result


def safe_log(x):
    """
    Computes the natural logarithm of a value safely, avoiding issues with zero or negative inputs.

    Parameters:
        x (float): The numerical value to compute the log of. If `x` is less than or equal to 0, it uses a small constant instead.

    Returns:
        float: The natural logarithm of `x`, or a very small constant if `x` is non-positive.
    """
    if x <= 0:
        return np.log(1e-10)
    else:
        return np.log(x)


def generate_rand_dict(length, num_segments, num_models):
    """
    Generates a random dictionary assigning segments of data to models.

    Parameters:
        length (int): The total length of the data.
        num_segments (int): The number of segments to create.
        num_models (int): The number of models to assign segments to.

    Returns:
        dict: Mapping model names ('model_0', 'model_1', etc.) to lists of index pairs indicating segments assigned to each model.
    """
    random.seed(42)
    points = sorted(random.sample(range(1, length), num_segments - 1))
    points.append(-1)
    points.append(length)
    points = sorted(points)
    segments = [[points[i]+1, points[i+1]] for i in range(len(points)-1)]

    model_assignments = {f'model_{i}': [] for i in range(num_models)}
    prev_model = -1

    models_to_fill = list(range(num_models))
    random.shuffle(models_to_fill)

    for i in range(num_models):
        model = models_to_fill[i]
        model_assignments[f'model_{model}'].append(segments[i])
        prev_model = model

    for segment in segments[num_models:]:
        available_models = list(range(num_models))
        if prev_model in available_models:
            available_models.remove(prev_model)

        model = random.choice(available_models)
        model_assignments[f'model_{model}'].append(segment)
        prev_model = model

    return model_assignments


def process(lst_scores):
    """
    Processes a list of scores and calculates a winner based on the cumulative total.

    Parameters:
        lst_scores (list): A list of tuples containing (log_scores, likelihood_scores).

    Returns:
        tuple: (winner_log_likelihood, winner_likelihood) - The minimum total score and corresponding likelihood.
    """
    if len(lst_scores) == 1:
        winner_log = np.min(lst_scores[0][0])
        winner_likelihood = np.max(lst_scores[0][1])
        return winner_log, winner_likelihood
    
    # Convert to numpy arrays for vectorised operations
    log_scores = np.array([s[0] for s in lst_scores])
    lik_scores = np.array([s[1] for s in lst_scores])
    
    n = len(lst_scores)
    
    # Precompute cumulative sums from left (column 0) and right (column 1)
    cumsum_log_left = np.cumsum(log_scores[:, 0])
    cumsum_log_right = np.cumsum(log_scores[::-1, 1])[::-1]
    cumsum_lik_left = np.cumsum(lik_scores[:, 0])
    cumsum_lik_right = np.cumsum(lik_scores[::-1, 1])[::-1]
    
    totals_log = np.zeros(n + 1)
    totals_lik = np.zeros(n + 1)
    
    # i=0: all from right column
    totals_log[0] = cumsum_log_right[0]
    totals_lik[0] = cumsum_lik_right[0]
    
    # i=n: all from left column
    totals_log[n] = cumsum_log_left[n - 1]
    totals_lik[n] = cumsum_lik_left[n - 1]
    
    # Mixed cases
    for i in range(1, n):
        totals_log[i] = cumsum_log_left[i - 1] + cumsum_log_right[i]
        totals_lik[i] = cumsum_lik_left[i - 1] + cumsum_lik_right[i]
    
    best_idx = np.argmin(totals_log)
    winner_log = totals_log[best_idx]
    winner_likelihood = totals_lik[best_idx]
    
    return winner_log, winner_likelihood


def log_likelihood_score_calculator(heldout_data, model_ranges, model_frequencies):
    """
    Calculates log-likelihood scores and likelihood sums for segments in the heldout data based on model frequencies.

    Parameters:
        heldout_data (DataFrame or NumPy array): The heldout data.
        model_ranges (dict): A dictionary mapping models to their assigned segments.
        model_frequencies (dict): A dictionary mapping models to their frequency distributions.

    Returns:
        log_likelihood_scores (list): List of tuples containing timepoints, model names, and log-likelihood scores.
        total_score (float): Total log-likelihood score for all segments in the heldout data.
        total_likelihood_sum (float): Total likelihood sum for all segments in the heldout data.
    """
    # Pre-convert model_frequencies to numpy arrays
    model_freq_arrays = {k: np.asarray(v) for k, v in model_frequencies.items()}
    
    # Build segment lookup structure: list of (start, end, model_name)
    segments_list = []
    for model_name, indices_list in model_ranges.items():
        for indices in indices_list:
            segments_list.append((indices[0], indices[1], model_name))
    segments_list.sort(key=lambda x: x[0])
    
    segment_starts = np.array([s[0] for s in segments_list])
    segment_ends = np.array([s[1] for s in segments_list])
    segment_models = [s[2] for s in segments_list]
    
    log_likelihood_scores = []
    total_score = 0
    total_likelihood_sum = 0
    temp_lst = []
    temp_lst_scores = []
    temp_lst_likelihoods = []
    missing = 0
    
    if isinstance(heldout_data, pd.DataFrame):
        if 'Orig_place' in heldout_data.columns:
            heldout_data = heldout_data.copy()
            heldout_data.index = heldout_data['Orig_place']
            heldout_data = heldout_data.drop(columns=['Orig_place'])
        heldout_array = heldout_data.values
        heldout_indices = heldout_data.index.values
    else:
        heldout_array = np.asarray(heldout_data)
        heldout_indices = np.arange(len(heldout_array))
    
    count = 0
    for idx, timepoint in enumerate(heldout_indices):
        orig_place = timepoint
        row = heldout_array[idx]
        model = None
        closest_models = [None, None]
        min_dist_to_start = 9999999999
        min_dist_to_end = 999999999

        if (len(temp_lst) > 0) and (timepoint - temp_lst[-1] != 1):
            missing += len(temp_lst)
            seg_score, seg_likelihood = process(list(zip(temp_lst_scores, temp_lst_likelihoods)))
            count += len(temp_lst)
            total_score += seg_score
            total_likelihood_sum += seg_likelihood

            temp_lst = []
            temp_lst_scores = []
            temp_lst_likelihoods = []
        else:
            count += 1

        # Use binary search to find potential segment
        seg_idx = np.searchsorted(segment_starts, orig_place, side='right') - 1
        
        # Check if point is within a segment
        if seg_idx >= 0 and seg_idx < len(segments_list):
            if segment_starts[seg_idx] <= orig_place <= segment_ends[seg_idx]:
                model = segment_models[seg_idx]
        
        # If not found, search for closest models
        if model is None:
            for i, (start, end, model_name) in enumerate(segments_list):
                if start <= orig_place <= end:
                    model = model_name
                    break
                else:
                    distance_to_start = orig_place - start
                    if distance_to_start < 0:
                        distance_to_start = 9999999
                    distance_to_end = end - orig_place
                    if distance_to_end < 0:
                        distance_to_end = 9999999
                    if 0 <= distance_to_start < min_dist_to_start or closest_models[0] is None:
                        min_dist_to_start = distance_to_start
                        closest_models[0] = model_name
                    if 0 <= distance_to_end < min_dist_to_end or closest_models[1] is None:
                        min_dist_to_end = distance_to_end
                        closest_models[1] = model_name

        if not model:
            temp_lst.append(timepoint)
            pair_log = []
            pair_likelihood = []

            for model_name in closest_models:
                frequencies = model_freq_arrays[model_name]
                # Vectorised log-likelihood computation
                log_likelihood = -np.sum(
                    row * np.log(frequencies + 1e-20) + 
                    (1 - row) * np.log(1 - frequencies + 1e-20)
                )
                likelihood = np.sum(row * frequencies + (1 - row) * (1 - frequencies))
                pair_log.append(log_likelihood)
                pair_likelihood.append(likelihood)
            temp_lst_scores.append(pair_log)
            temp_lst_likelihoods.append(pair_likelihood)

        if model:
            frequencies = model_freq_arrays[model]
            # Vectorised log-likelihood computation
            log_likelihood = -np.sum(
                row * np.log(frequencies + 1e-20) + 
                (1 - row) * np.log(1 - frequencies + 1e-20)
            )
            likelihood = np.sum(row * frequencies + (1 - row) * (1 - frequencies))
            log_likelihood_scores.append((timepoint, model, log_likelihood))
            total_score += log_likelihood
            total_likelihood_sum += likelihood

        else:
            continue

    if len(temp_lst) > 0:
        missing += len(temp_lst)
        seg_score, seg_likelihood = process(list(zip(temp_lst_scores, temp_lst_likelihoods)))
        count += len(temp_lst)
        total_score += seg_score
        total_likelihood_sum += seg_likelihood

    return log_likelihood_scores, total_score, total_likelihood_sum


def find_mask(bkp_lst, models_indexes):
    """
    Finds a mask based on breakpoints and model indexes.

    Parameters:
        bkp_lst (list): List of breakpoints.
        models_indexes (list): List of model indexes corresponding to each breakpoint.

    Returns:
        r (NumPy array): Mask indicating the model assignment for each index.
    """
    n = bkp_lst[-1]
    # Create segment boundaries array (prepend 0 for the first segment)
    bkps_array = np.array([0] + list(bkp_lst[:-1]))
    # Use searchsorted to find segment index for each time point
    segment_indices = np.searchsorted(bkps_array, np.arange(n), side='right') - 1
    segment_indices = np.clip(segment_indices, 0, len(models_indexes) - 1)
    # Map segment indices to model assignments
    return np.array(models_indexes)[segment_indices].astype(float)


class LS_cost(BaseCost):
    """
    Custom cost class for segmentation using the ALI method (using the ruptures library).
    Optimised with pre-computed log probabilities and vectorised operations.
    """

    model = ""
    min_size = 2

    def __init__(self, model_lst, person_start_idxs) -> None:
        super().__init__()
        self.model_lst = model_lst
        self.person_start_idxs = person_start_idxs
        self.person_start_idxs_set = set(person_start_idxs) if person_start_idxs else set()
        
        # Pre-compute model parameters as numpy array
        self.model_params = np.array(model_lst, dtype=np.float64)  # Shape (h, d)
        # Pre-compute log probabilities
        self.log_model_params = np.log(self.model_params + 1e-20)
        self.log_one_minus_params = np.log(1 - self.model_params + 1e-20)

    def fit(self, signal):
        """
        Fits the model to the input signal.

        Parameters:
            signal (NumPy array): The input signal (binary data).

        Returns:
            self: The fitted model.
        """
        self.signal = np.asarray(signal, dtype=np.float32)
        return self

    def gcheckold(self, model_rep, sub):
        """
        Computes a check value for the given model representation and substitution.

        Parameters:
            model_rep (NumPy array): Model representation.
            sub (int): Substitution value.

        Returns:
            float: Check value.
        """
        return (model_rep ** sub * (1-model_rep) ** (1-sub)) + 1e-20

    def my_error(self, start, end):
        """
        Computes error scores for a given segment.

        Parameters:
            start (int): Start index of the segment.
            end (int): End index of the segment.

        Returns:
            tuple: Error scores, model winner, best score, best likelihood, model winner index, and model likelihoods.
        """
        segment = self.signal[start:end]  # Shape (L, d)
        
        # Boundary penalty
        boundary_penalty = 0
        if start in self.person_start_idxs_set:
            boundary_penalty -= 99999999999
        if end in self.person_start_idxs_set:
            boundary_penalty -= 99999999999
        
        # Vectorised computation across all models using pre-computed log probabilities
        # segment: (L, d), log_model_params: (h, d)
        # Compute log P(segment | model) for each model
        # log_lik[m] = sum over t,d of [x[t,d] * log(theta[m,d]) + (1-x[t,d]) * log(1-theta[m,d])]
        
        # Using broadcasting: segment[:, None, :] is (L, 1, d), log_model_params[None, :, :] is (1, h, d)
        log_likelihoods = (
            np.dot(segment.sum(axis=0), self.log_model_params.T) +
            np.dot((1 - segment).sum(axis=0), self.log_one_minus_params.T)
        )  # Shape (h,)
        
        model_scores = -log_likelihoods + boundary_penalty
        
        best_idx = np.argmin(model_scores)
        best_score = model_scores[best_idx]
        
        model_winner = self.model_lst[best_idx]
        model_likelihoods = None
        best_likelihood = None
        
        return model_scores, model_winner, best_score, best_likelihood, int(best_idx), model_likelihoods

    def error(self, start, end):
        """
        Returns the minimum error score for Ruptures.

        Parameters:
            start (int): Start index of the segment.
            end (int): End index of the segment.

        Returns:
            float: Minimum error score.
        """
        error_scores, _, _, _, _, _ = self.my_error(start, end)
        return np.min(error_scores)


def generate_list_of_lists(num_variables, num_models):
    """
    Generates a list of lists with random values.

    Parameters:
        num_variables (int): The number of variables in each sublist.
        num_models (int): The number of sublists to generate.

    Returns:
        models (list of lists): A list of lists, where each sublist contains random values.
    """
    models = []
    for _ in range(num_models):
        model = [random.random() for _ in range(num_variables)]
        models.append(model)
    return models


def generate_random_list(num_segs, num_models):
    """
    Generates a random list of indices.

    Parameters:
        num_segs (int): The number of segments.
        num_models (int): The number of models to assign segments to.

    Returns:
        all_integers (list of int): A list of indices representing model assignments for each segment.
    """
    all_integers = list(range(num_models))
    np.random.seed(42)
    np.random.shuffle(all_integers)
    all_integers = all_integers*num_segs
    return all_integers[:num_segs]


def bkps_config(data_, models, k, person_start_idxs, min_size=1):
    """
    Configures breakpoints using the custom cost function.

    Parameters:
        data_ (DataFrame): The input data.
        models (list of lists): A list of model parameters.
        k (int): The desired number of segments.
        person_start_idxs (list of int): Indices where new person segments start.
        min_size (int, optional): Minimum segment size.

    Returns:
        mask (NumPy array): An array indicating the model assignment for each segment.
        total_cost (float): The total cost of segmentation.
        bkps (list of int): The breakpoints (segment boundaries).
        total_winner_likelihood (float): The total likelihood of the best model.
        total_model_likelihoods (float): The total likelihood of all models.
        model_choices (list of int): An array indicating the chosen model for each segment.
    """
    c = LS_cost(models, person_start_idxs)
    algo = BottomUpPerson(custom_cost=c, min_size=min_size, psi=person_start_idxs, jump=1).fit(data_)
    bkps = algo.predict(n_bkps=k-1)
    total_winner_likelihood = 0
    total_cost = 0
    total_model_likelihoods = 0

    model_choices = np.zeros(len(bkps), dtype=int)
    temp_bkps = bkps.copy()
    temp_bkps.insert(0, int(0))
    for i in range(len(bkps)):
        scores, model_winners, segment_cost, best_likelihood, segment_model_winner_index, segment_model_likelihoods = c.my_error(
            temp_bkps[i], temp_bkps[i+1])
        model_choices[i] = segment_model_winner_index
        total_cost += segment_cost

    mask = find_mask(bkps, model_choices)

    return mask, total_cost, total_winner_likelihood, bkps, total_model_likelihoods, model_choices


def em_model_calculator(data, mask):
    """
    Calculates the model parameters based on a given segmentation.

    Parameters:
        data (NumPy array): The input data.
        mask (NumPy array): An array indicating the model assignment for each segment.

    Returns:
        model_lst (list of lists): A list of calculated models, where each model is represented as an array of mean values.
    """
    data = np.asarray(data)
    mask = np.asarray(mask)
    model_lst = []
    
    unique_models = np.unique(mask)
    
    for m in unique_models:
        # Vectorised: select all rows where mask equals m
        model_mask = (mask == m)
        if np.any(model_mask):
            model_data = data[model_mask]
            model_mean = model_data.mean(axis=0)
            model_lst.append(model_mean.tolist())
    
    return model_lst


def em(data, num_segs, num_models, min_size=1, person_start_idxs=None, true_models=None, max_iter=10):
    """
    Performs Expectation-Maximization (EM) algorithm with adaptive convergence detection.

    Parameters:
        data (NumPy array): The input data.
        num_segs (int): The number of segments.
        num_models (int): The number of models to assign segments to.
        min_size (int, optional): Minimum segment size.
        person_start_idxs (list of int, optional): Indices where new segments start.
        true_models (list of lists, optional): True model parameters for comparison.
        max_iter (int, optional): Maximum number of iterations.

    Returns:
        model_choices (NumPy array): An array indicating the chosen model for each segment.
        bkps (list of int): The breakpoints (segment boundaries).
        models (list of lists): A list of calculated models.
        neg_log_like (float): Total negative log-likelihood score.
    """
    np.random.seed(42)
    psi_for_init = person_start_idxs if person_start_idxs else []
    mod_idx = generate_random_list(num_segs + len(psi_for_init), num_models)
    algo_init = BottomUpPerson(min_size=min_size, psi=person_start_idxs, jump=1)
    algo_fitted = algo_init.fit(data)
    bkps = algo_fitted.predict(n_bkps=num_segs-1)

    mask = find_mask(bkps, mod_idx)

    models = em_model_calculator(data, mask)
    if true_models is not None:
        models = true_models

    prev_models = models
    prev_bkps = bkps
    prev_model_choices = mod_idx
    prev_neg_log_like = 9999999999999
    
    tolerance = 1e-4
    no_improvement_count = 0

    for i in range(max_iter):
        mask, neg_log_like, _, bkps, _, model_choices = bkps_config(data, models, num_segs, person_start_idxs, min_size)
        
        # Check for likelihood increase (numerical instability)
        if neg_log_like > prev_neg_log_like + 1e-6:
            neg_log_like = prev_neg_log_like
            bkps = prev_bkps
            model_choices = prev_model_choices
            break
        
        # Compute relative improvement
        relative_improvement = (prev_neg_log_like - neg_log_like) / (abs(prev_neg_log_like) + 1e-10)
        
        if relative_improvement < tolerance:
            no_improvement_count += 1
            if no_improvement_count >= 2:
                break
        else:
            no_improvement_count = 0
        
        # Update models
        new_models = em_model_calculator(data, mask)
        
        # Check parameter convergence using array comparison
        try:
            models_array = np.array(new_models)
            prev_models_array = np.array(prev_models)
            if models_array.shape == prev_models_array.shape:
                param_change = np.linalg.norm(models_array - prev_models_array)
                if param_change < tolerance * (np.linalg.norm(models_array) + 1e-10):
                    break
        except (ValueError, TypeError):
            # Fall back to list comparison if shapes don't match
            if new_models == prev_models:
                break
        
        prev_models = models
        prev_bkps = bkps
        prev_model_choices = model_choices
        prev_neg_log_like = neg_log_like
        models = new_models

    return model_choices, bkps, models, neg_log_like


def holdout1_with_seed(arr, s=None):
    """
    Creates a holdout set with a specified seed.

    Parameters:
        arr (DataFrame or NumPy array): The input data.
        s (int, optional): An integer seed for reproducibility of random selections.

    Returns:
        majority_array (DataFrame or NumPy array): The majority class from the original data.
        maj_array_orig_as_index (DataFrame or NumPy array): The majority class with 'Orig_place' as index.
        majority_array_new_idx (DataFrame or NumPy array): The majority class without 'Orig_place'.
        minority_array (DataFrame or NumPy array): The minority class from the original data.
        holdout_mask_df (DataFrame): Indicating which rows are in the holdout set.
    """
    majority_array, holdout_mask_df, minority_array = holdout_creator(arr, 0.15, seed=s)

    maj_arr = majority_array.copy()
    maj_arr.drop(maj_arr.columns[[0]], axis=1, inplace=True)
    min_array_orig_as_index = minority_array.copy()
    min_array_orig_as_index.index = min_array_orig_as_index['Orig_place']
    min_array_orig_as_index = min_array_orig_as_index.drop(columns='Orig_place')

    maj_array_orig_as_index = majority_array.copy()
    majority_array_new_idx = maj_array_orig_as_index.drop(columns='Orig_place').reset_index(drop=True)
    maj_array_orig_as_index.index = maj_array_orig_as_index['Orig_place']
    maj_array_orig_as_index = maj_array_orig_as_index.drop(columns='Orig_place')
    return majority_array, maj_array_orig_as_index, majority_array_new_idx, minority_array, holdout_mask_df


def holdout1(arr, psi=None):
    """
    Creates a holdout set without specifying a seed.

    Parameters:
        arr (DataFrame or NumPy array): The input data.

    Returns:
        majority_array (DataFrame or NumPy array): The majority class from the original data.
        maj_array_orig_as_index (DataFrame or NumPy array): The majority class with 'Orig_place' as index.
        majority_array_new_idx (DataFrame or NumPy array): The majority class without 'Orig_place'.
        minority_array (DataFrame or NumPy array): The minority class from the original data.
        holdout_mask_df (DataFrame): Indicating which rows are in the holdout set.
    """
    majority_array, holdout_mask_df, minority_array = holdout_creator(arr, 0.25, psi=psi)

    maj_arr = majority_array.copy()
    maj_arr.drop(maj_arr.columns[[0]], axis=1, inplace=True)
    min_array_orig_as_index = minority_array.copy()
    min_array_orig_as_index.index = min_array_orig_as_index['Orig_place']
    min_array_orig_as_index = min_array_orig_as_index.drop(columns='Orig_place')

    maj_array_orig_as_index = majority_array.copy()
    majority_array_new_idx = maj_array_orig_as_index.drop(columns='Orig_place').reset_index(drop=True)
    maj_array_orig_as_index.index = maj_array_orig_as_index['Orig_place']
    maj_array_orig_as_index = maj_array_orig_as_index.drop(columns='Orig_place')
    return majority_array, maj_array_orig_as_index, majority_array_new_idx, minority_array, holdout_mask_df


def holdout2(arr2, psi=None):
    """
    Creates a second holdout set without specifying a seed.

    Parameters:
        arr2 (DataFrame or NumPy array): The input data.

    Returns:
        majority_array2 (DataFrame or NumPy array): The majority class from the original data.
        maj_array_orig_as_index2 (DataFrame or NumPy array): The majority class with 'Orig_place' as index.
        majority_array_new_idx2 (DataFrame or NumPy array): The majority class without 'Orig_place'.
        minority_array2 (DataFrame or NumPy array): The minority class from the original data.
        holdout_mask_df2 (DataFrame): Indicating which rows are in the holdout set.
    """
    majority_array2, holdout_mask_df2, minority_array2 = holdout_creator(arr2, 0.25, psi=psi)

    min_array_orig_as_index2 = minority_array2.copy()
    min_array_orig_as_index2.index = min_array_orig_as_index2['Orig_place']
    min_array_orig_as_index2 = min_array_orig_as_index2.drop(columns='Orig_place')

    maj_array_orig_as_index2 = majority_array2.copy()
    majority_array_new_idx2 = maj_array_orig_as_index2.drop(columns='Orig_place').reset_index(drop=True)
    maj_array_orig_as_index2.index = maj_array_orig_as_index2['Orig_place']
    maj_array_orig_as_index2 = maj_array_orig_as_index2.drop(columns='Orig_place')
    return majority_array2, maj_array_orig_as_index2, majority_array_new_idx2, minority_array2, holdout_mask_df2


def psi_converter(person_start_idxs, ar):
    """
    Converts person start indices.

    Parameters:
        person_start_idxs (list of int): Indices where new person segments start.
        ar (DataFrame): The input data.

    Returns:
        new_psi (list of int): New psi values based on 'Orig_place'.
    """
    # Extract Orig_place column as array and create lookup dictionary
    orig_place_values = ar['Orig_place'].values
    orig_place_to_idx = {val: idx for idx, val in enumerate(orig_place_values)}
    
    new_psi = []
    for orig_index in person_start_idxs:
        if orig_index in orig_place_to_idx:
            new_psi.append(orig_place_to_idx[orig_index])
    
    return new_psi


def floats_to_two_decimals(data):
    """
    Rounds floats to two decimal places.

    Parameters:
        data (list of lists): The input data.

    Returns:
        rounded_data (list of lists): Rounded data with floats limited to two decimal places.
    """
    rounded_data = []

    for sublist in data:
        rounded_sublist = [round(x, 2) if isinstance(x, float) else x for x in sublist]
        rounded_data.append(rounded_sublist)

    return rounded_data


def ALI(data, segments_lower, segments_upper, classes_lower, classes_upper, min_size=1, person_start_idxs = [], ground_truth_assignments=None, ground_truth_bkps=None, ground_truth_models=None):
    """
    Performs ALI segmentation.

    Parameters:
        data (DataFrame): The input data.
        segments_lower (int): Lower bound for the number of segments.
        segments_upper (int): Upper bound for the number of segments.
        classes_lower (int): Lower bound for the number of classes.
        classes_upper (int): Upper bound for the number of classes.
        min_size (int, optional): Minimum segment size.
        person_start_idxs (list of int, optional): Indices where new person segments start.
        ground_truth_assignments (list, optional): Ground truth assignments for comparison.
        ground_truth_bkps (list, optional): Ground truth breakpoints for comparison.
        ground_truth_models (dict, optional): Ground truth models for comparison.

    Returns:
        bkps (list of int): The breakpoints (segment boundaries).
        model_choices_no_repeats (list of int): Model choices without consecutive repeats.
        test_scores (tuple): Test scores including ground truth length, ALI score, baseline unit score, baseline random score, and likelihood sum.
        cluster_labels (array-like): model labels for the segmented data.
    """
    np.random.seed(42)

    majority_array, maj_array_orig_as_index, majority_array_new_idx, minority_array, holdout_mask_df = holdout1(data, psi=person_start_idxs)
    majority_array2, maj_array_orig_as_index2, majority_array_new_idx2, minority_array2, holdout_mask_df2 = holdout2(maj_array_orig_as_index, psi=person_start_idxs)
    
    # Pre-extract Orig_place lookup arrays for faster indexing
    orig_place_lookup2 = majority_array2['Orig_place'].values
    orig_place_lookup1 = majority_array['Orig_place'].values
    
    if person_start_idxs != None:
        new_psi2 = psi_converter(person_start_idxs, majority_array2)

    winning_seg_model_score = [0, 0, 999999999999999999]
    for i in range(segments_lower, segments_upper):
        for j in range(classes_lower, classes_upper):
            if i >= j:
                seg_dict = {}
                orig_place_seg_dict = {}
                temp_array = majority_array_new_idx2
                if person_start_idxs != None:
                    model_choices, bkps, models, neg_log_like = em(temp_array, i, j, min_size=min_size, person_start_idxs=new_psi2 )
                else:
                    model_choices, bkps, models, neg_log_like = em(temp_array, i, j, min_size=min_size)
                bkps_ = bkps.copy()
                bkps_[-1] = bkps_[-1] -1
                orig_place_bkps = [orig_place_lookup2[index] for index in bkps_]
                orig_place_bkps.append(int(-1))
                temp_orig_place_bkps = sorted(orig_place_bkps)
                bkps.append(int(-1))
                temp_bkps = sorted(bkps)
                temp_bkps[-1] = temp_bkps[-1] -1

                for idx, k in enumerate(model_choices):
                    k = str(k)
                    if k in seg_dict.keys():
                        seg_dict[k].append([temp_bkps[idx]+1, temp_bkps[idx+1]])
                        orig_place_seg_dict[k].append([temp_orig_place_bkps[idx]+1, temp_orig_place_bkps[idx+1]])
                    else:
                        seg_dict[k] = [[temp_bkps[idx]+1, temp_bkps[idx+1]]]
                        orig_place_seg_dict[k] = [[temp_orig_place_bkps[idx]+1, temp_orig_place_bkps[idx+1]]]

                model_frequencies = model_calculator1(temp_array, seg_dict)
                scores, total_score, _ = log_likelihood_score_calculator(minority_array2, orig_place_seg_dict, model_frequencies)

                if total_score < winning_seg_model_score[2]:
                    winning_seg_model_score = [i, j, total_score]
            else:
                continue

    if person_start_idxs != None:
        new_psi1 = psi_converter(person_start_idxs, majority_array)
        model_choices, bkps, models, neg_log_like = em(majority_array_new_idx, winning_seg_model_score[0], winning_seg_model_score[1], min_size=min_size, person_start_idxs=new_psi1)
    else:
        model_choices, bkps, models, neg_log_like = em(majority_array_new_idx, winning_seg_model_score[0], winning_seg_model_score[1], min_size=min_size,)

    seg_dict = {}
    orig_place_seg_dict = {}
    temp_array = majority_array_new_idx
    bkps_ = bkps.copy()
    bkps_[-1] = bkps_[-1] -1
    orig_place_bkps = [orig_place_lookup1[index] for index in bkps_]
    orig_place_bkps.append(int(-1))
    temp_orig_place_bkps = sorted(orig_place_bkps)
    bkps.append(int(-1))
    temp_bkps = sorted(bkps)
    temp_bkps[-1] = temp_bkps[-1] -1
    temp_orig_place_bkps[-1] = temp_orig_place_bkps[-1]+1
    
    for idx, k in enumerate(model_choices):
        k = str(k)
        if k in seg_dict.keys():
            seg_dict[k].append([temp_bkps[idx]+1, temp_bkps[idx+1]])
            orig_place_seg_dict[k].append([temp_orig_place_bkps[idx]+1, temp_orig_place_bkps[idx+1]])
        else:
            seg_dict[k] = [[temp_bkps[idx]+1, temp_bkps[idx+1]]]
            orig_place_seg_dict[k] = [[temp_orig_place_bkps[idx]+1, temp_orig_place_bkps[idx+1]]]

    model_frequencies = model_calculator1(maj_array_orig_as_index, seg_dict)
    scores, total_score, ali_likelihood_sum = log_likelihood_score_calculator(minority_array, orig_place_seg_dict, model_frequencies)

    base_rand_dict = generate_rand_dict(data.shape[0], winning_seg_model_score[0], winning_seg_model_score[1])
    base_rand_freq = model_calculator1(temp_array, base_rand_dict)
    base_rand_scores, baseline_rand, baseline_rand_likelihood_sum = log_likelihood_score_calculator(minority_array, base_rand_dict, base_rand_freq)
    base_unit_dict = {'model_0': [[0,data.shape[0]]]}
    base_unit_freq = model_calculator1(temp_array, base_unit_dict)
    base_unit_scores, baseline_unit, baseline_unit_likelihood_sum = log_likelihood_score_calculator(minority_array, base_unit_dict, base_unit_freq)

    if ground_truth_assignments != None:
        ground_truth = [ground_truth_assignments, ground_truth_bkps]
        ground_truth_dict = {}

        temp_bkps = sorted(ground_truth[1])
        temp_bkps[0] = -1
        temp_bkps[-1] = temp_bkps[-1]-1

        for idx, k in enumerate(ground_truth[0]):
            k = str(k)
            if k in ground_truth_dict.keys():
                ground_truth_dict[k].append([temp_bkps[idx]+1, temp_bkps[idx+1]])
            else:
                ground_truth_dict[k] = [[temp_bkps[idx]+1, temp_bkps[idx+1]]]

        model_freq ={}
        for key, val in ground_truth_models.items():
            model_freq[f'{key}'] = val.tolist()

        scores_ground_truth, total_score_ground_truth, ground_truth_likelihood_sum = log_likelihood_score_calculator(minority_array, ground_truth_dict, model_freq)

        if len(scores_ground_truth) == len(base_unit_scores) == len(base_rand_scores) ==len(scores_ground_truth):
            pass
        else:
            print('error in holdout calculation')
            print(len(scores))
            print(len(base_unit_scores))
            print(len(base_rand_scores))
            print(len(scores_ground_truth))

    if person_start_idxs != None:
        psi_orig = person_start_idxs
        model_choices, bkps, models, neg_log_like = em(data, winning_seg_model_score[0], winning_seg_model_score[1], min_size=min_size, person_start_idxs=psi_orig)
    else:
        model_choices, bkps, models, neg_log_like = em(data, winning_seg_model_score[0], winning_seg_model_score[1], min_size=min_size)

    # Calculate final likelihood sum on complete data
    final_seg_dict = {}
    final_bkps = bkps.copy()
    final_bkps.append(data.shape[0])
    final_bkps = sorted(final_bkps)
    if final_bkps[0] != 0:
        final_bkps.insert(0, 0)
    
    for idx, k in enumerate(model_choices):
        k = str(k)
        if k in final_seg_dict.keys():
            final_seg_dict[k].append([final_bkps[idx], final_bkps[idx+1]-1])
        else:
            final_seg_dict[k] = [[final_bkps[idx], final_bkps[idx+1]-1]]
    
    final_model_frequencies = model_calculator1(data, final_seg_dict)
    
    # Vectorised final likelihood computation
    data_array = data.values if isinstance(data, pd.DataFrame) else np.asarray(data)
    final_likelihood_sum = 0
    
    # Build segment assignment array
    segment_assignments = np.empty(len(data_array), dtype=object)
    for model_name, indices_list in final_seg_dict.items():
        for start, end in indices_list:
            segment_assignments[start:end+1] = model_name
    
    # Compute likelihood for each unique model assignment
    for model_name in final_seg_dict.keys():
        mask = (segment_assignments == model_name)
        if np.any(mask):
            model_data = data_array[mask]
            frequencies = np.array(final_model_frequencies[model_name])
            # Vectorised: sum of x*freq + (1-x)*(1-freq) over all elements
            likelihood_contrib = np.sum(
                model_data * frequencies + (1 - model_data) * (1 - frequencies)
            )
            final_likelihood_sum += likelihood_contrib

    rounded_models = floats_to_two_decimals(models)

    model_choices_no_repeats = [model_choices[i] for i in range(len(model_choices)-1) if (model_choices[i] != model_choices[i+1]) or (i == (len(model_choices)-1)) or (bkps[i] in person_start_idxs)] +[model_choices[-1]]
    bkps = sorted([bkps[i] for i in range(len(model_choices)-1) if (model_choices[i] != model_choices[i+1]) or (i == (len(model_choices)-1)) or (bkps[i] in person_start_idxs)] + [bkps[-1]])
    
    if ground_truth_assignments is not None:
        test_scores = (total_score/(minority_array.shape[0]*minority_array.shape[1]), total_score, final_likelihood_sum, final_likelihood_sum/(minority_array.shape[0]*minority_array.shape[1]))
    else:
        test_scores = (total_score/(minority_array.shape[0]*minority_array.shape[1]), total_score, final_likelihood_sum/(minority_array.shape[0]*minority_array.shape[1]), final_likelihood_sum)
    return bkps, model_choices_no_repeats, test_scores, model_choices, rounded_models


def bin_plot(array_, bkps=[], psis=[], models=[], fp=None):

    """
    Creates a binary plot.

    Parameters:
        array_ (NumPy array): The input data.
        bkps (list of int, optional): Breakpoints for segmentation.
        psis (list of int, optional): Indices where new person segments start.
        models (list of int, optional): Model assignments for each segment.
        fp (file-like object, optional): File pointer to save the plot.

    Returns:
        None
    """
    if (len(bkps)>0) and (bkps[0] != 0):
        np.insert(bkps,0,0)
    if (len(psis)>0) and (psis[0] != 0):
        psis.insert(0,0)
    colors = ['w', 'black', 'y']
    cmap = plt.cm.colors.ListedColormap(colors[:-1])

    fig, ax = plt.subplots(figsize=(20, 4))
    im = ax.imshow(array_.T, cmap=cmap, aspect="auto", extent=[
                0, array_.shape[0], 0, array_.shape[1]])

    ax.set_xlabel("Timestep")
    ax.set_ylabel("Variable")

    ax.set_xlim(0, array_.shape[0])
    ax.set_ylim(0, array_.shape[1])

    ax.set_title("Binary Array")

    for bk in bkps[:-1]:
        ax.axvline(bk, linestyle='-', color='black')
        ax.text(bk, -2.5, f"{bk}", fontsize=10, color=colors[-1],
                rotation=0, horizontalalignment='center')

    for psi in psis[1:]:
        ax.axvline(psi, linestyle='-', color='yellow')
        ax.text(bk, -2.5, f"{psi}", fontsize=10, color=colors[-1],
                rotation=0, horizontalalignment='center')

    cmap2 = plt.get_cmap('tab10', len(set(models))*2)

    if len(models) > 0:
        label_map = {}
        next_label = 0
        normalized_list = []
        for label in models:
            if label not in label_map:
                label_map[label] = next_label
                next_label += 1
            normalized_list.append(label_map[label])
        
        print('norm list is ', normalized_list)
        print('bkps are ', bkps)
        
        n_unique = len(set(models))
        
        if n_unique == 1:
            colours_list = ['lightblue']
        elif n_unique == 2:
            colours_list = ['lightblue', 'lightcoral']
        else:
            cmap2 = plt.get_cmap('tab10', n_unique)
            colours_list = [cmap2(i) for i in range(n_unique)]
        
        for i, bp in enumerate(bkps[:-1]):
            color = colours_list[normalized_list[i]]
            ax.axvspan(bkps[i], bkps[i+1], color=color, alpha=0.7, lw=0)

    class MyFormatter(Formatter):
        def __call__(self, x, pos=None):
            return f"{int(x):d}" if x % 1 == 0 else ""

    ax.yaxis.set_major_formatter(MyFormatter())
    if fp:
        plt.savefig(fp)
    plt.show()  
    plt.close(fig)


def generate_change_points(num_time_points, num_change_points):
    """
    Generates change points.

    Parameters:
        num_time_points (int): The number of time points.
        num_change_points (int): The number of change points.

    Returns:
        change_points (list of int): List of change points.
    """
    change_points = [1]

    for _ in range(1, num_change_points):
        possible_next_points = np.arange(change_points[-1] + 31, min(num_time_points - len(change_points) * 30, num_time_points))

        if len(possible_next_points) == 0:
            break

        next_point = np.random.choice(possible_next_points)
        change_points.append(next_point)

    change_points.append(num_time_points)

    return np.sort(change_points)


def generate_binary_matrix_with_clusters_and_noise(num_time_points, num_variables, num_change_points, num_clusters, psi=[], noise_level=0.1, seed=None):
    """
    Generates a binary matrix with clusters and noise.

    Parameters:
        num_time_points (int): The number of time points.
        num_variables (int): The number of variables.
        num_change_points (int): The number of change points.
        num_clusters (int): The number of clusters.
        psi (list of int, optional): List of person segment starts.
        noise_level (float, optional): Noise level.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        matrix (NumPy array): Generated binary matrix.
        cluster_assignments (list of int): Cluster assignments for each time point.
        change_points (list of int): Change points in the generated data.
        cluster_probs (dict): Dictionary mapping clusters to their probability distributions.
    """
    np.random.seed(seed)

    if num_change_points >= num_time_points:
        raise ValueError("Too many change points for the given number of time points")

    if num_clusters > (num_change_points + 1):
        raise ValueError("Too many clusters for the number of segments")

    matrix = np.zeros((num_time_points, num_variables), dtype=int)

    change_points = np.sort(np.random.choice([p for p in list(range(1, num_time_points)) if p not in psi], num_change_points, replace=False))
    change_points = np.concatenate(([0], change_points, [num_time_points]))
    num_segments = num_change_points + 1
    arr = np.arange(num_clusters)
    cluster_assignments = np.array(list(range(num_clusters))*num_segments)[:num_segments]
    np.random.shuffle(cluster_assignments)

    flag = True
    count = 0
    while flag==True:
        for i in range(1, len(cluster_assignments)):

            if (num_clusters > 1) and (cluster_assignments[i] == cluster_assignments[i-1]):
                np.random.seed(count)
                np.random.shuffle(cluster_assignments)
                count += 1
                break
        else:
            flag = False

    np.random.seed(seed)

    cluster_probs = {}

    for cluster in range(num_clusters):
        cluster_probs[cluster] = np.random.rand(num_variables)

    for segment_idx in range(num_segments):
        start_idx = change_points[segment_idx]
        end_idx = change_points[segment_idx + 1]

        cluster = cluster_assignments[segment_idx]

        if cluster not in cluster_probs:
            raise ValueError(f"Cluster {cluster} not found in cluster_probs")

        # Vectorised binomial sampling for all variables simultaneously
        segment_length = end_idx - start_idx
        matrix[start_idx:end_idx, :] = np.random.binomial(
            1, cluster_probs[cluster], size=(segment_length, num_variables)
        )

    return matrix, cluster_assignments, change_points, cluster_probs


def plot_lifestate_distributions(models):
    """
    Plots lifestate distributions.

    Parameters:
        models (list of list of float): Distribution data for each category.

    Returns:
        None
    """
    num_plots = len(models)

    fig, axes = plt.subplots(num_plots, figsize=(6, num_plots * 6))

    palette = sns.color_palette("deep")

    for i in range(num_plots):
        ax = axes[i] if num_plots > 1 else axes

        ax.bar(range(len(models[i])), models[i], color=palette)

        ax.set_title(f'Lifestate {i}')
        ax.set_xlabel('Categories')
        ax.set_ylabel('P(1)')

    plt.tight_layout()

    plt.show()
