
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
from collections import defaultdict, deque, Counter
import matplotlib.patches as mpatches
from itertools import groupby


def run_cluster_markov_analysis(segmentations, psi, verbose=True):
    """
    Run comprehensive Markov chain analysis for each cluster from pipeline output.
    
    Args:
        segmentations: Dictionary from pipeline.segment_clusters() containing:
                      - 'breakpoints': List of breakpoint indices
                      - 'model_assignments': List of model labels for each segment
                      - 'n_models': Number of unique models
        psi: List of person start indices
        verbose: Whether to print detailed progress information
    
    Returns:
        Dictionary mapping cluster representative index to markov analysis results:
        - 'trajectories': List of individual trajectories
        - 'markov_models': Standard Markov models (orders 1, 2, 3)
        - 'mlmc_model': Multi-Length Markov Chain model
        - 'common_trajectories': Most common complete trajectories
        - 'tree_structure': Trajectory tree structure
    """
    if verbose:
        print("\n" + "="*80)
        print("RUNNING MARKOV CHAIN ANALYSIS FOR EACH CLUSTER")
        print("="*80)
    
    markov_results_per_cluster = {}
    errors = []
    
    for cluster_idx, (rep_idx, seg_info) in enumerate(sorted(segmentations.items())):
        if verbose:
            print(f"\n{'='*80}")
            print(f"CLUSTER {cluster_idx}: Representative {rep_idx}")
            print(f"{'='*80}")
        
        # Extract the necessary components for this cluster
        bkps = seg_info['breakpoints']
        model_assignments = seg_info['model_assignments']
        
        # Construct full breakpoint list (must include 0 and final timepoint)
        full_bkps = []
        if bkps[0] != 0:
            full_bkps.append(0)
        full_bkps.extend(bkps)
        
        # Verify we have the correct number of segments
        n_segments = len(full_bkps) - 1
        
        if verbose:
            print(f"Number of segments: {n_segments}")
            print(f"Number of model assignments: {len(model_assignments)}")
            print(f"Number of unique models: {seg_info['n_models']}")
        
        if n_segments != len(model_assignments):
            error_msg = (f"Cluster {cluster_idx}: Mismatch between segments ({n_segments}) "
                        f"and model assignments ({len(model_assignments)})")
            errors.append(error_msg)
            if verbose:
                print(f"WARNING: {error_msg}")
                print(f"  Full breakpoints: {full_bkps[:10]}...")
                print(f"  Original breakpoints: {bkps[:10]}...")
            continue
        
        if verbose:
            print(f"Breakpoints (first 10): {full_bkps[:10]}{'...' if len(full_bkps) > 10 else ''}")
            print(f"Model assignments (first 20): {model_assignments[:20]}{'...' if len(model_assignments) > 20 else ''}")
            
            # Verify psi values are in full_bkps
            psi_in_bkps = all(p in full_bkps for p in psi)
            print(f"All psi values in breakpoints: {psi_in_bkps}")
            if not psi_in_bkps:
                missing = [p for p in psi if p not in full_bkps]
                print(f"  WARNING: Missing psi values: {missing[:5]}...")
        
        # Run markov analysis
        try:
            markov_results = run_comprehensive_analysis(psi, full_bkps, model_assignments)
            markov_results_per_cluster[rep_idx] = markov_results
            
            if verbose:
                print(f"\n✓ Markov analysis complete for cluster {cluster_idx}")
                print(f"  Total trajectories: {len(markov_results['trajectories'])}")
                print(f"  Unique states: {len(set(model_assignments))}")
            
        except Exception as e:
            error_msg = f"Cluster {cluster_idx} (rep {rep_idx}): {str(e)}"
            errors.append(error_msg)
            if verbose:
                print(f"\n✗ Error in markov analysis: {e}")
                import traceback
                traceback.print_exc()
    
    if verbose:
        print("\n" + "="*80)
        print("MARKOV ANALYSIS COMPLETE FOR ALL CLUSTERS")
        print("="*80)
        print(f"Successfully analysed {len(markov_results_per_cluster)}/{len(segmentations)} clusters")
        
        if errors:
            print(f"\nErrors encountered: {len(errors)}")
            for error in errors:
                print(f"  - {error}")
    
    return markov_results_per_cluster


def print_cluster_markov_summary(markov_results_per_cluster):
    """
    Print summary statistics for markov analysis results.
    
    Args:
        markov_results_per_cluster: Dictionary from run_cluster_markov_analysis()
    """
    print("\n" + "="*80)
    print("SUMMARY STATISTICS PER CLUSTER")
    print("="*80)
    
    for rep_idx, results in markov_results_per_cluster.items():
        trajectories = results['trajectories']
        common_traj = results['common_trajectories']
        
        print(f"\nCluster {rep_idx}:")
        print(f"  Total people: {len(trajectories)}")
        
        traj_lengths = [len(traj['states']) for traj in trajectories]
        print(f"  Avg trajectory length: {np.mean(traj_lengths):.2f}")
        print(f"  Trajectory length range: [{min(traj_lengths)}, {max(traj_lengths)}]")
        
        print(f"  Most common trajectories:")
        for i, (traj, count) in enumerate(common_traj[:3], 1):
            percentage = (count / len(trajectories)) * 100
            traj_str = ' → '.join(map(str, traj))
            print(f"    {i}. {traj_str}: {count} people ({percentage:.1f}%)")


def save_cluster_markov_results(markov_results_per_cluster, output_path):
    """
    Save markov results to pickle file.
    
    Args:
        markov_results_per_cluster: Dictionary from run_cluster_markov_analysis()
        output_path: Path to save pickle file
    """
    import pickle
    import os
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pickle.dump(markov_results_per_cluster, f)
    
    print(f"\n✓ Saved markov results to: {output_path}")


def parse_person_trajectories(psi, bkps, models):
    """
    Parse the time series data into individual person trajectories.
    Merges adjacent identical states by combining their time segments.
    
    Args:
        psi: List of person start indexes
        bkps: List of all breakpoints (includes person starts)
        models: List of model states corresponding to segments
    
    Returns:
        List of trajectories, each being a list of states for one person
    """
    trajectories = []
    
    for i, person_start in enumerate(psi):
        if i + 1 < len(psi):
            person_end = psi[i + 1]
        else:
            person_end = bkps[-1] if bkps else len(models)
        
        # Find breakpoints within this person's timeline
        person_bkps = [bp for bp in bkps if person_start <= bp < person_end]
        if person_end not in person_bkps:
            person_bkps.append(person_end)
        
        # Extract states and their durations for this person
        person_states = []
        person_durations = []
        
        for j, bp in enumerate(person_bkps[:-1]):
            segment_idx = bkps.index(bp)
            if segment_idx < len(models):
                duration = person_bkps[j + 1] - bp
                person_states.append(models[segment_idx])
                person_durations.append(duration)
        
        # Merge adjacent identical states
        merged_states = []
        merged_durations = []
        
        if person_states:
            current_state = person_states[0]
            current_duration = person_durations[0]
            
            for j in range(1, len(person_states)):
                if person_states[j] == current_state:
                    # Merge with previous state
                    current_duration += person_durations[j]
                else:
                    # Save current state and start new one
                    merged_states.append(current_state)
                    merged_durations.append(current_duration)
                    current_state = person_states[j]
                    current_duration = person_durations[j]
            
            # Don't forget the last state
            merged_states.append(current_state)
            merged_durations.append(current_duration)
        
        if merged_states:
            trajectories.append({
                'states': merged_states,
                'durations': merged_durations,
                'person_id': i
            })
    
    return trajectories

def build_standard_markov_chains(trajectories, order=1):
    """Build standard nth-order Markov chains."""
    transitions = defaultdict(int)
    state_counts = defaultdict(int)
    
    for traj in trajectories:
        states = traj['states']
        if len(states) <= order:
            continue
            
        for i in range(len(states) - order):
            if order == 1:
                current_state = states[i]
                next_state = states[i + 1]
            else:
                current_state = tuple(states[i:i+order])
                next_state = states[i + order]
            
            transitions[(current_state, next_state)] += 1
            state_counts[current_state] += 1
    
    # Calculate probabilities
    transition_probs = {}
    for (from_state, to_state), count in transitions.items():
        prob = count / state_counts[from_state] if state_counts[from_state] > 0 else 0
        transition_probs[(from_state, to_state)] = prob
    
    return {
        'transitions': dict(transitions),
        'probabilities': transition_probs,
        'state_counts': dict(state_counts),
        'order': order
    }

def build_mlmc_model(trajectories, max_order=4, min_support=2):
    """
    Build Multi-Length Markov Chain (MLMC) model.
    Uses variable-length contexts based on statistical significance.
    """
    # Count all possible contexts of different lengths
    context_counts = defaultdict(int)
    context_next_states = defaultdict(lambda: defaultdict(int))
    
    for traj in trajectories:
        states = traj['states']
        
        for i in range(len(states)):
            # For each position, consider contexts of increasing length
            for order in range(1, min(max_order + 1, i + 2)):
                if i + 1 < len(states):  # Make sure we have a next state
                    context = tuple(states[max(0, i - order + 1):i + 1])
                    next_state = states[i + 1]
                    
                    context_counts[context] += 1
                    context_next_states[context][next_state] += 1
    
    # Build MLMC model by selecting optimal context length for each state
    mlmc_model = {}
    
    for context, next_states in context_next_states.items():
        if context_counts[context] >= min_support:
            # Calculate transition probabilities
            total = sum(next_states.values())
            probs = {state: count / total for state, count in next_states.items()}
            
            mlmc_model[context] = {
                'probabilities': probs,
                'support': context_counts[context],
                'order': len(context)
            }
    
    return mlmc_model

def find_common_trajectories(trajectories, top_k=5):
    """Find the most common complete trajectories."""
    trajectory_counter = Counter()
    
    for traj in trajectories:
        trajectory_tuple = tuple(traj['states'])
        trajectory_counter[trajectory_tuple] += 1
    
    return trajectory_counter.most_common(top_k)

def build_trajectory_tree(trajectories, max_depth=4, min_frequency=2):
    """
    Build a trajectory tree showing the most common paths and branching probabilities.
    """
    position_transitions = defaultdict(lambda: defaultdict(int))
    position_counts = defaultdict(int)
    
    for traj in trajectories:
        states = traj['states']
        
        for pos in range(min(len(states), max_depth)):
            if pos == 0:
                current_context = "START"
                next_state = states[0]
            else:
                current_context = tuple(states[:pos])
                next_state = states[pos]
            
            position_transitions[current_context][next_state] += 1
            position_counts[current_context] += 1
    
    tree = {}
    
    for context, next_states in position_transitions.items():
        total_count = position_counts[context]
        
        if total_count >= min_frequency:
            probs = {}
            for state, count in next_states.items():
                if count >= min_frequency:
                    probs[state] = {
                        'probability': count / total_count,
                        'count': count,
                        'total': total_count
                    }
            
            if probs:
                tree[context] = probs
    
    return tree

def create_spanning_tree_visualization(tree, trajectories, max_branches=3):
    """Create a spanning tree visualization showing trajectory probabilities."""
    import networkx as nx
    import matplotlib.patches as mpatches
    
    fig, ax = plt.subplots(figsize=(16, 12))
    
    G = nx.DiGraph()
    node_positions = {}
    node_labels = {}
    node_colors = {}
    edge_labels = {}
    
    colors = plt.cm.Set3(np.linspace(0, 1, 10))
    level_width = 3.0
    level_height = 2.0
    
    start_node = "START"
    G.add_node(start_node)
    node_positions[start_node] = (0, 0)
    node_labels[start_node] = f"START\n({len(trajectories)} people)"
    node_colors[start_node] = colors[0]
    
    level_nodes = defaultdict(list)
    level_nodes[0] = [start_node]
    
    for level in range(6):
        current_level_nodes = level_nodes[level].copy()
        
        for parent_node in current_level_nodes:
            if parent_node in tree:
                transitions = tree[parent_node]
                
                sorted_transitions = sorted(
                    transitions.items(), 
                    key=lambda x: x[1]['probability'], 
                    reverse=True
                )[:max_branches]
                
                for i, (next_state, data) in enumerate(sorted_transitions):
                    if parent_node == "START":
                        child_node = f"({next_state})"
                    else:
                        parent_states = parent_node.strip("()")
                        child_node = f"({parent_states},{next_state})"
                    
                    if child_node not in G:
                        G.add_node(child_node)
                        
                        parent_x, parent_y = node_positions[parent_node]
                        num_children = len(sorted_transitions)
                        child_x = parent_x + level_width
                        
                        if num_children == 1:
                            child_y = parent_y
                        else:
                            y_offset = (i - (num_children - 1) / 2) * level_height / max(1, num_children - 1)
                            child_y = parent_y + y_offset
                        
                        node_positions[child_node] = (child_x, child_y)
                        level_nodes[level + 1].append(child_node)
                        
                        prob_percent = data['probability'] * 100
                        node_labels[child_node] = f"{next_state}\n{data['count']}/{data['total']}\n({prob_percent:.1f}%)"
                        node_colors[child_node] = colors[next_state % len(colors)]
                    
                    G.add_edge(parent_node, child_node)
                    prob_percent = data['probability'] * 100
                    edge_labels[(parent_node, child_node)] = f"{prob_percent:.1f}%"
    
    pos = node_positions
    
    for node in G.nodes():
        x, y = pos[node]
        color = node_colors.get(node, colors[0])
        
        bbox = FancyBboxPatch(
            (x - 0.4, y - 0.3), 0.8, 0.6,
            boxstyle="round,pad=0.05",
            facecolor=color,
            edgecolor='black',
            linewidth=2,
            alpha=0.8
        )
        ax.add_patch(bbox)
        
        ax.text(x, y, node_labels.get(node, node), 
                ha='center', va='center', 
                fontsize=9, fontweight='bold')
    
    for edge in G.edges():
        start_node, end_node = edge
        start_x, start_y = pos[start_node]
        end_x, end_y = pos[end_node]
        
        arrow_start_x = start_x + 0.4
        arrow_end_x = end_x - 0.4
        
        ax.annotate('', xy=(arrow_end_x, end_y), xytext=(arrow_start_x, start_y),
                   arrowprops=dict(arrowstyle='->', lw=2, color='darkblue', alpha=0.7))
        
        mid_x = (arrow_start_x + arrow_end_x) / 2
        mid_y = (start_y + end_y) / 2
        
        prob_label = edge_labels.get(edge, '')
        ax.text(mid_x, mid_y + 0.15, prob_label, 
               ha='center', va='center', 
               fontsize=8, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
    
    ax.set_xlim(-1, max([pos[n][0] for n in pos]) + 1)
    ax.set_ylim(min([pos[n][1] for n in pos]) - 1, max([pos[n][1] for n in pos]) + 1)
    ax.set_aspect('equal')
    ax.axis('off')
    
    ax.set_title('Trajectory Spanning Tree\nMost Common Paths and Transition Probabilities', 
                fontsize=16, fontweight='bold', pad=20)
    
    unique_states = set()
    for traj in trajectories:
        unique_states.update(traj['states'])
    
    legend_elements = []
    for state in sorted(unique_states):
        color = colors[state % len(colors)]
        legend_elements.append(mpatches.Patch(color=color, label=f'State {state}'))
    
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
    
    return fig

def create_trajectory_tree_diagram(common_trajectories, trajectories):
    """Create a tree diagram showing the most common complete trajectories."""
    fig, ax = plt.subplots(figsize=(16, 10))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(common_trajectories)))
    y_positions = np.linspace(0.9, 0.1, len(common_trajectories))
    
    for i, (trajectory, count) in enumerate(common_trajectories):
        y_pos = y_positions[i]
        
        percentage = (count / len(trajectories)) * 100
        x_positions = np.linspace(0.1, 0.9, len(trajectory))
        
        ax.text(0.05, y_pos, f'Trajectory {i+1}\n({count} people, {percentage:.1f}%)', 
                ha='center', va='center', fontsize=10, weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor=colors[i], alpha=0.3))
        
        for j, state in enumerate(trajectory):
            x_pos = x_positions[j]
            
            bbox = FancyBboxPatch((x_pos-0.03, y_pos-0.02), 0.06, 0.04,
                                boxstyle="round,pad=0.01", 
                                facecolor=colors[i], alpha=0.7,
                                edgecolor='black', linewidth=1)
            ax.add_patch(bbox)
            
            ax.text(x_pos, y_pos, f'{state}', ha='center', va='center', 
                   fontsize=12, weight='bold')
            
            if j < len(trajectory) - 1:
                ax.arrow(x_pos + 0.03, y_pos, x_positions[j+1] - x_pos - 0.06, 0,
                        head_width=0.015, head_length=0.02, 
                        fc=colors[i], ec=colors[i], alpha=0.8)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title('Most Common Complete Trajectories', fontsize=16, weight='bold')
    ax.axis('off')
    
    return fig

def analyze_mlmc_patterns(mlmc_model, trajectories):
    """Analyze patterns in the MLMC model."""
    print("\n=== Multi-Length Markov Chain Analysis ===")
    
    # Group by context length
    by_order = defaultdict(list)
    for context, data in mlmc_model.items():
        by_order[data['order']].append((context, data))
    
    for order in sorted(by_order.keys()):
        print(f"\nOrder {order} contexts ({len(by_order[order])} total):")
        
        # Sort by support (frequency)
        sorted_contexts = sorted(by_order[order], 
                               key=lambda x: x[1]['support'], reverse=True)
        
        for context, data in sorted_contexts[:5]:  # Top 5 for each order
            print(f"  Context {context}: {data['support']} occurrences")
            for next_state, prob in sorted(data['probabilities'].items(), 
                                         key=lambda x: x[1], reverse=True)[:3]:
                print(f"    → {next_state}: {prob:.3f}")

def print_comprehensive_analysis(trajectories, markov_models, common_trajectories, mlmc_model):
    """Print comprehensive analysis results."""
    print("=== Comprehensive Trajectory Analysis ===")
    print(f"Total number of people: {len(trajectories)}")
    
    trajectory_lengths = [len(traj['states']) for traj in trajectories]
    print(f"Average trajectory length: {np.mean(trajectory_lengths):.2f}")
    print(f"Trajectory length range: {min(trajectory_lengths)} - {max(trajectory_lengths)}")
    
    all_states = set()
    for traj in trajectories:
        all_states.update(traj['states'])
    print(f"Total unique states: {len(all_states)}")
    
    print(f"\n=== Most Common Complete Trajectories ===")
    for i, (trajectory, count) in enumerate(common_trajectories):
        percentage = (count / len(trajectories)) * 100
        print(f"{i+1}. {' → '.join(map(str, trajectory))}: {count} people ({percentage:.1f}%)")
    
    print(f"\n=== Standard Markov Model Comparisons ===")
    for order, model in markov_models.items():
        print(f"\nOrder {order}:")
        print(f"  Unique transitions: {len(model['transitions'])}")
        print(f"  Most common transitions:")
        sorted_trans = sorted(model['transitions'].items(), 
                            key=lambda x: x[1], reverse=True)[:5]
        for (from_state, to_state), count in sorted_trans:
            prob = model['probabilities'][(from_state, to_state)]
            print(f"    {from_state} → {to_state}: {count} times (p={prob:.3f})")
    
    analyze_mlmc_patterns(mlmc_model, trajectories)

def run_comprehensive_analysis(psi, bkps, models):
    """Run the complete analysis pipeline with multiple models."""
    print("Parsing trajectories with segment merging...")
    trajectories = parse_person_trajectories(psi, bkps, models)
    
    print("Finding most common complete trajectories...")
    common_trajectories = find_common_trajectories(trajectories, top_k=5)
    
    print("Building standard Markov models of different orders...")
    markov_models = {}
    for order in [1, 2, 3]:
        markov_models[order] = build_standard_markov_chains(trajectories, order)
    
    print("Building Multi-Length Markov Chain model...")
    mlmc_model = build_mlmc_model(trajectories, max_order=4, min_support=2)
    
    # print("Building trajectory spanning tree...")
    tree_structure = build_trajectory_tree(trajectories, max_depth=5, min_frequency=1)
    
    # print("Creating visualizations...")
    # complete_trajectories_fig = create_trajectory_tree_diagram(common_trajectories, trajectories)
    # spanning_tree_fig = create_spanning_tree_visualization(tree_structure, trajectories, max_branches=3)
    
    print_comprehensive_analysis(trajectories, markov_models, common_trajectories, mlmc_model)
    
    return {
        'trajectories': trajectories,
        'markov_models': markov_models,
        'mlmc_model': mlmc_model,
        'common_trajectories': common_trajectories,
        'tree_structure': tree_structure
    }

# Test with your example
# if __name__ == "__main__":
#     # Your original example
#     psi = [0, 60, 120]
#     bkps = [0, 30, 60, 79, 85, 120, 155]
#     models = [0, 1, 0, 2, 0, 0, 2]
    
#     print("Running analysis on example data...")
#     results = run_comprehensive_analysis(psi, bkps, models)
    
#     # # Show both visualizations
#     # print("\nDisplaying visualizations...")
#     # plt.figure(1)
#     # plt.suptitle("Complete Trajectory Patterns", fontsize=14)
#     # results['complete_trajectories_figure']
    
#     # plt.figure(2) 
#     # plt.suptitle("Spanning Tree - Branching Probabilities", fontsize=14)
#     # results['spanning_tree_figure']
    
#     # plt.tight_layout()
#     # plt.show()
    
#     # Example of using the MLMC model for prediction
#     print("\n=== MLMC Prediction Example ===")
#     test_context = (0, 1)  # Example context
#     if test_context in results['mlmc_model']:
#         model_data = results['mlmc_model'][test_context]
#         print(f"Given context {test_context}:")
#         for next_state, prob in model_data['probabilities'].items():
#             print(f"  Next state {next_state}: {prob:.3f} probability")

def find_people_with_pattern(trajectories, pattern_type, **kwargs):
    """
    Find person start indexes for people who exhibit certain patterns.
    
    Args:
        trajectories: List of trajectory dictionaries from analysis
        pattern_type: Type of pattern to search for
        **kwargs: Pattern-specific parameters
    
    Returns:
        List of person IDs and their trajectories that match the pattern
    """
    matches = []
    
    for traj in trajectories:
        person_id = traj['person_id']
        states = traj['states']
        
        if pattern_type == "exact_sequence":
            # Find exact sequence match
            target_sequence = kwargs.get('sequence', [])
            if states == target_sequence:
                matches.append({'person_id': person_id, 'states': states})
        
        elif pattern_type == "contains_sequence":
            # Find trajectories containing a subsequence
            target_sequence = kwargs.get('sequence', [])
            if contains_subsequence(states, target_sequence):
                matches.append({'person_id': person_id, 'states': states})
        
        elif pattern_type == "starts_with":
            # Find trajectories starting with specific states
            start_sequence = kwargs.get('sequence', [])
            if len(states) >= len(start_sequence) and states[:len(start_sequence)] == start_sequence:
                matches.append({'person_id': person_id, 'states': states})
        
        elif pattern_type == "ends_with":
            # Find trajectories ending with specific states
            end_sequence = kwargs.get('sequence', [])
            if len(states) >= len(end_sequence) and states[-len(end_sequence):] == end_sequence:
                matches.append({'person_id': person_id, 'states': states})
        
        elif pattern_type == "contains_state":
            # Find trajectories containing specific state(s)
            target_states = kwargs.get('states', [])
            if any(state in states for state in target_states):
                matches.append({'person_id': person_id, 'states': states})
        
        elif pattern_type == "length":
            # Find trajectories of specific length
            target_length = kwargs.get('length', 0)
            if len(states) == target_length:
                matches.append({'person_id': person_id, 'states': states})
        
        elif pattern_type == "returns_to_state":
            # Find trajectories that return to a state (state appears multiple times)
            target_state = kwargs.get('state', None)
            if target_state is not None and states.count(target_state) > 1:
                matches.append({'person_id': person_id, 'states': states})
        
        elif pattern_type == "never_visits":
            # Find trajectories that never visit certain states
            avoided_states = kwargs.get('states', [])
            if not any(state in states for state in avoided_states):
                matches.append({'person_id': person_id, 'states': states})
        
        elif pattern_type == "custom":
            # Custom function for complex patterns
            custom_func = kwargs.get('function', None)
            if custom_func and custom_func(states):
                matches.append({'person_id': person_id, 'states': states})
    
    return matches

def contains_subsequence(sequence, subsequence):
    """Check if sequence contains subsequence."""
    if len(subsequence) == 0:
        return True
    if len(subsequence) > len(sequence):
        return False
    
    for i in range(len(sequence) - len(subsequence) + 1):
        if sequence[i:i+len(subsequence)] == subsequence:
            return True
    return False

def search_patterns(trajectories, psi):
    """
    Convenient wrapper with common search patterns.
    Returns actual person start indexes from psi array.
    """
    
    def get_person_starts(matches):
        """Convert person IDs to actual start indexes."""
        return [psi[match['person_id']] for match in matches]
    
    # Example searches
    print("=== PATTERN SEARCH RESULTS ===")
    
    # 1. People who follow exact sequence 7 → 0
    exact_70 = find_people_with_pattern(trajectories, "exact_sequence", sequence=[7, 0])
    print(f"\nPeople with exact sequence [7, 0]: {len(exact_70)}")
    print(f"Person start indexes: {get_person_starts(exact_70[:5])}")  # Show first 5
    
    # 2. People who start with state 7
    start_7 = find_people_with_pattern(trajectories, "starts_with", sequence=[7])
    print(f"\nPeople starting with state 7: {len(start_7)}")
    print(f"Person start indexes: {get_person_starts(start_7[:5])}")
    
    # 3. People with single-state trajectories (length 1)
    single_state = find_people_with_pattern(trajectories, "length", length=1)
    print(f"\nPeople with single-state trajectories: {len(single_state)}")
    print(f"Person start indexes: {get_person_starts(single_state[:5])}")
    
    # 4. People who visit state 0 at any point
    visit_0 = find_people_with_pattern(trajectories, "contains_state", states=[0])
    print(f"\nPeople who visit state 0: {len(visit_0)}")
    print(f"Person start indexes: {get_person_starts(visit_0[:5])}")
    
    # 5. People who return to the same state (showing cyclical behavior)
    cyclical = find_people_with_pattern(trajectories, "returns_to_state", state=7)
    print(f"\nPeople who return to state 7: {len(cyclical)}")
    print(f"Person start indexes: {get_person_starts(cyclical[:5])}")
    
    # 6. People who never visit states 0, 1, 2 (avoiding early states)
    avoid_early = find_people_with_pattern(trajectories, "never_visits", states=[0, 1, 2])
    print(f"\nPeople who never visit states 0, 1, or 2: {len(avoid_early)}")
    print(f"Person start indexes: {get_person_starts(avoid_early[:5])}")
    
    return {
        'exact_70': get_person_starts(exact_70),
        'start_7': get_person_starts(start_7),
        'single_state': get_person_starts(single_state),
        'visit_0': get_person_starts(visit_0),
        'cyclical': get_person_starts(cyclical),
        'avoid_early': get_person_starts(avoid_early)
    }

# Custom pattern examples
def complex_pattern_examples(trajectories, psi):
    """Examples of complex custom patterns."""
    
    print("\n=== COMPLEX PATTERN EXAMPLES ===")
    
    # Custom pattern 1: Trajectories with alternating high/low states
    def alternating_pattern(states):
        if len(states) < 3:
            return False
        high_states = {7, 9, 11, 12, 13}
        low_states = {0, 1, 2, 3, 4}
        
        for i in range(len(states) - 1):
            current_high = states[i] in high_states
            next_high = states[i + 1] in high_states
            if current_high == next_high:  # No alternation
                return False
        return True
    
    alternating = find_people_with_pattern(trajectories, "custom", function=alternating_pattern)
    alternating_starts = [psi[match['person_id']] for match in alternating]
    print(f"\nPeople with alternating high/low patterns: {len(alternating)}")
    print(f"Person start indexes: {alternating_starts[:5]}")
    
    # Custom pattern 2: Progressive trajectories (strictly increasing)
    def progressive_pattern(states):
        return len(states) > 1 and all(states[i] < states[i+1] for i in range(len(states)-1))
    
    progressive = find_people_with_pattern(trajectories, "custom", function=progressive_pattern)
    progressive_starts = [psi[match['person_id']] for match in progressive]
    print(f"\nPeople with strictly increasing trajectories: {len(progressive)}")
    print(f"Person start indexes: {progressive_starts[:5]}")
    
    # Custom pattern 3: Hub-centric (spend most time in states 7 or 9)
    def hub_centric_pattern(states):
        hub_states = {7, 9}
        hub_count = sum(1 for state in states if state in hub_states)
        return len(states) > 1 and hub_count / len(states) >= 0.8
    
    hub_centric = find_people_with_pattern(trajectories, "custom", function=hub_centric_pattern)
    hub_starts = [psi[match['person_id']] for match in hub_centric]
    print(f"\nPeople who spend 80%+ time in hub states (7,9): {len(hub_centric)}")
    print(f"Person start indexes: {hub_starts[:5]}")

# Quick search function for interactive use
def quick_search(trajectories, psi, pattern_name, **kwargs):
    """Quick search function for interactive use."""
    matches = find_people_with_pattern(trajectories, pattern_name, **kwargs)
    person_starts = [psi[match['person_id']] for match in matches]
    
    print(f"\nPattern '{pattern_name}' found {len(matches)} matches")
    print(f"Person start indexes: {person_starts}")
    print(f"Sample trajectories:")
    for i, match in enumerate(matches[:3]):  # Show first 3
        print(f"  Person {match['person_id']} (start: {psi[match['person_id']]}): {match['states']}")
    
    return person_starts

# # Usage examples:
# if __name__ == "__main__":
#     # Assuming you have results from your analysis
#     trajectories = results_dialog['trajectories']
#     psi = ps
    
#     print("=== EXAMPLE USAGE ===")
#     print("# Find people with exact sequence [7, 0]:")
#     matches = quick_search(trajectories, psi, 'exact_sequence', sequence=[7, 0])
#     print(matches)
#     print("# Find people starting with state 9:")
#     print("matches = quick_search(trajectories, psi, 'starts_with', sequence=[9])")
#     print()
#     print("# Find people who visit state 13:")
#     print("matches = quick_search(trajectories, psi, 'contains_state', states=[13])")
#     print()
#     print("# Find people with trajectories longer than 4 states:")
#     long_traj = find_people_with_pattern(trajectories, 'custom', function=lambda x: len(x) > 4)
#     print(long_traj)

def create_mlmc_spanning_tree(mlmc_model, starting_state, max_depth=4, top_k=2, min_probability=0.05, figsize=(24, 20)):
    """
    Create a vertical spanning tree visualization from MLMC model starting from a specific state.
    
    Args:
        mlmc_model: Multi-Length Markov Chain model from build_mlmc_model()
        starting_state: The state to start the tree from (e.g., 7)
        max_depth: Maximum depth of the tree
        top_k: Number of top transitions to show at each level (default 2)
        min_probability: Minimum probability threshold to include a transition
        figsize: Figure size tuple
    
    Returns:
        matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Colors for different states
    unique_states = set()
    for context, data in mlmc_model.items():
        unique_states.update(data['probabilities'].keys())
        if isinstance(context, tuple):
            unique_states.update(context)
        else:
            unique_states.add(context)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_states)))
    state_colors = {state: colors[i % len(colors)] for i, state in enumerate(sorted(unique_states))}
    
    # Build the tree structure
    tree_nodes = {}
    tree_edges = []
    node_positions = {}
    
    # Queue for BFS tree construction: (current_state, depth, parent_pos, branch_index, total_branches)
    queue = deque([(starting_state, 0, (0, 0), 0, 1)])
    node_counter = 0
    level_height = -6.0  # Increased vertical spacing (was -4.0)
    level_width = 6.0   # Increased horizontal spacing (was 4.0)
    
    # Track nodes at each level for better positioning
    level_nodes = defaultdict(list)
    
    while queue and max_depth > 0:
        current_state, depth, parent_pos, branch_idx, total_branches = queue.popleft()
        
        if depth >= max_depth:
            continue
        
        # Create unique node ID
        node_id = f"state_{current_state}_depth_{depth}_branch_{branch_idx}"
        node_counter += 1
        
        # Calculate vertical position (top to bottom)
        if depth == 0:
            pos = (0, 0)  # Root at top
        else:
            parent_x, parent_y = parent_pos
            # Calculate horizontal spread for branches
            if total_branches == 1:
                x_offset = 0
            else:
                # Increased branch spread for more spacing
                branch_spread = level_width * (total_branches - 1) / 1.5  # More aggressive spreading
                x_offset = (branch_idx * level_width * 1.5) - branch_spread  # Wider spacing between branches
            
            pos = (parent_x + x_offset, parent_y + level_height)  # Move down
        
        node_positions[node_id] = pos
        level_nodes[depth].append((node_id, pos))
        
        # Find possible transitions from current state using MLMC model
        transitions = []
        
        # Look for this state in MLMC model contexts
        for context, data in mlmc_model.items():
            # Check if this context ends with our current state
            context_matches = False
            if isinstance(context, tuple):
                if context[-1] == current_state:
                    context_matches = True
            else:
                if context == current_state:
                    context_matches = True
            
            if context_matches:
                for next_state, prob in data['probabilities'].items():
                    if prob >= min_probability:
                        transitions.append((next_state, prob, data['support'], data['order']))
        
        # Remove duplicates and sort by probability, keeping highest order context for each state
        state_transitions = {}
        for next_state, prob, support, order in transitions:
            if next_state not in state_transitions or order > state_transitions[next_state][3]:
                state_transitions[next_state] = (next_state, prob, support, order)
        
        transitions = list(state_transitions.values())
        transitions.sort(key=lambda x: x[1], reverse=True)
        
        # Only keep top_k transitions - this is the key change
        transitions = transitions[:top_k]
        
        # Store node information
        tree_nodes[node_id] = {
            'state': current_state,
            'depth': depth,
            'position': pos,
            'transitions': transitions
        }
        
        # Add children to queue - only for the top_k transitions
        for i, (next_state, prob, support, order) in enumerate(transitions):
            child_queue_item = (next_state, depth + 1, pos, i, len(transitions))
            queue.append(child_queue_item)
            
            # Store edge information
            tree_edges.append({
                'from': node_id,
                'to': f"state_{next_state}_depth_{depth+1}_branch_{i}",
                'next_state': next_state,
                'probability': prob,
                'support': support,
                'order': order
            })
    
    # Adjust positions to avoid overlaps
    _adjust_node_positions(node_positions, level_nodes, level_height)
    
    # Draw the tree
    _draw_tree_nodes(ax, tree_nodes, node_positions, state_colors)
    _draw_tree_edges(ax, tree_edges, tree_nodes, node_positions)
    
    # Set up the plot with vertical orientation and extra spacing
    all_x = [pos[0] for pos in node_positions.values()]
    all_y = [pos[1] for pos in node_positions.values()]
    
    margin_x = 4.0  # Increased margins (was 3.0)
    margin_y = 2.5  # Increased margins (was 1.5)
    ax.set_xlim(min(all_x) - margin_x, max(all_x) + margin_x)
    ax.set_ylim(min(all_y) - margin_y, max(all_y) + margin_y)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Title
    ax.set_title(f'MLMC Decision Tree from State {starting_state}\n'
                f'Top {top_k} most probable transitions at each level',
                fontsize=18, fontweight='bold', pad=20)
    
    # Create legend
    legend_elements = []
    for state in sorted(unique_states):
        if isinstance(state, (int, float)):
            legend_elements.append(mpatches.Patch(color=state_colors[state], label=f'State {state}'))
    
    if legend_elements:
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1), fontsize=12)
    
    # Add level labels on the left side
    for level in range(max_depth):
        level_y = level * level_height
        if level_y in [pos[1] for pos in node_positions.values()]:  # Only if nodes exist at this level
            ax.text(min(all_x) - margin_x + 0.5, level_y, f'Level {level}', 
                   ha='left', va='center', fontsize=12, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.7))
    
    plt.tight_layout()
    return fig

def _adjust_node_positions(node_positions, level_nodes, level_height):
    """Adjust node positions to minimize overlaps with vertical layout"""
    for level, nodes in level_nodes.items():
        if len(nodes) <= 1:
            continue
            
        # Sort nodes by x-position for horizontal arrangement
        nodes.sort(key=lambda x: x[1][0])
        
        # Check for overlaps and adjust horizontally if needed
        min_spacing = 5.0  # Increased minimum horizontal spacing (was 3.0)
        
        for i in range(1, len(nodes)):
            node_id, (x, y) = nodes[i]
            prev_node_id, (prev_x, prev_y) = nodes[i-1]
            
            if x - prev_x < min_spacing:
                new_x = prev_x + min_spacing
                node_positions[node_id] = (new_x, y)
                nodes[i] = (node_id, (new_x, y))

def _draw_tree_nodes(ax, tree_nodes, node_positions, state_colors):
    """Draw tree nodes with state information in vertical layout"""
    for node_id, node_data in tree_nodes.items():
        pos = node_positions[node_id]
        x, y = pos
        
        # Determine node color based on current state
        current_state = node_data['state']
        color = state_colors.get(current_state, 'lightgray')
        
        # Node size - make root larger with more spacing
        if node_data['depth'] == 0:
            base_size = 1.0  # Increased from 0.8
        else:
            base_size = 0.8  # Increased from 0.6
        
        # Draw main node
        node_patch = FancyBboxPatch(
            (x - base_size/2, y - base_size/2), 
            base_size, base_size,
            boxstyle="round,pad=0.05",
            facecolor=color,
            edgecolor='black',
            linewidth=2,
            alpha=0.9
        )
        ax.add_patch(node_patch)
        
        # Main state label
        ax.text(x, y, f'{current_state}', ha='center', va='center', 
               fontsize=14, fontweight='bold')
        
        # Show transition probabilities below the node with more spacing
        if node_data['transitions'] and len(node_data['transitions']) > 0:
            trans_y = y - base_size/2 - 0.6  # Increased spacing (was -0.4)
            
            # Only show the actual transitions that will be drawn
            trans_text = []
            for next_state, prob, support, order in node_data['transitions']:
                trans_text.append(f"→{next_state}: {prob:.0%}")
            
            if trans_text:
                ax.text(x, trans_y, " | ".join(trans_text), ha='center', va='top',
                       fontsize=10, 
                       bbox=dict(boxstyle="round,pad=0.2", facecolor='lightblue', 
                               edgecolor='blue', alpha=0.8))

def _draw_tree_edges(ax, tree_edges, tree_nodes, node_positions):
    """Draw edges between nodes with probability labels for vertical layout"""
    for edge in tree_edges:
        from_id = edge['from']
        to_id = edge['to']
        
        if from_id not in node_positions or to_id not in node_positions:
            continue
            
        from_pos = node_positions[from_id]
        to_pos = node_positions[to_id]
        
        # Calculate arrow positions
        from_x, from_y = from_pos
        to_x, to_y = to_pos
        
        # For vertical layout, arrows go from bottom of parent to top of child with more spacing
        start_x = from_x
        start_y = from_y - 0.6  # Increased offset (was -0.4)
        end_x = to_x
        end_y = to_y + 0.6      # Increased offset (was +0.4)
        
        # Draw arrow with thickness based on probability
        arrow_width = 2 + edge['probability'] * 4
        alpha = 0.7 + edge['probability'] * 0.3
        
        ax.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                   arrowprops=dict(arrowstyle='->', lw=arrow_width, 
                                 color='darkblue', alpha=alpha))
        
        # Edge label - only show for significant transitions
        if edge['probability'] > 0.15:  # Only label more significant transitions
            mid_x = (start_x + end_x) / 2
            mid_y = (start_y + end_y) / 2
            
            prob_label = f"{edge['probability']:.0%}"
            ax.text(mid_x + 0.3, mid_y, prob_label, ha='center', va='center',
                   fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.15", facecolor='white', 
                           edgecolor='darkblue', alpha=0.9))

def create_multiple_starting_trees(mlmc_model, starting_states, max_depth=3, top_k=2):
    """
    Create multiple spanning trees for different starting states in a grid layout.
    
    Args:
        mlmc_model: MLMC model
        starting_states: List of starting states to create trees for
        max_depth: Maximum depth for each tree
        top_k: Number of top transitions to show
    
    Returns:
        matplotlib figure with subplots
    """
    n_trees = len(starting_states)
    cols = min(3, n_trees)
    rows = (n_trees + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5*rows))
    if n_trees == 1:
        axes = [axes]
    elif rows == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for i, starting_state in enumerate(starting_states):
        if i < len(axes):
            ax = axes[i]
            
            # Create a smaller version of the tree for this subplot
            _create_mini_tree(ax, mlmc_model, starting_state, max_depth, top_k)
            ax.set_title(f'From State {starting_state}', fontsize=12, fontweight='bold')
    
    # Hide unused subplots
    for i in range(len(starting_states), len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    return fig

def _create_mini_tree(ax, mlmc_model, starting_state, max_depth, top_k):
    """Create a simplified tree for subplot display"""
    # This is a simplified version of the main tree creation
    # You could implement a condensed version here
    ax.text(0.5, 0.5, f'Tree from\nState {starting_state}\n(Implementation needed)', 
           ha='center', va='center', transform=ax.transAxes,
           fontsize=10, bbox=dict(boxstyle="round", facecolor='lightblue'))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

# Example usage function
def demonstrate_mlmc_spanning_tree(trajectories, starting_state=0):
    """
    Demonstrate the MLMC spanning tree visualization.
    
    Args:
        trajectories: List of trajectory dictionaries
        starting_state: State to start the tree from
    
    Returns:
        Figure object
    """
    # Build MLMC model
    mlmc_model = build_mlmc_model(trajectories, max_order=4, min_support=2)
    
    # Create spanning tree
    fig = create_mlmc_spanning_tree(
        mlmc_model=mlmc_model,
        starting_state=starting_state,
        max_depth=4,
        top_k=3,
        min_probability=0.05,
        figsize=(20, 14)
    )
    
    return fig

# Integration with existing code
def enhance_run_analysis_with_spanning_trees(psi, bkps, models, starting_states=None):
    """
    Enhanced analysis that includes MLMC spanning tree visualizations.
    
    Args:
        psi, bkps, models: Original trajectory data
        starting_states: List of states to create spanning trees for
    
    Returns:
        Dictionary with all analysis results including spanning trees
    """
    from collections import defaultdict, Counter  # Ensure imports
    
    # Parse trajectories
    trajectories = parse_person_trajectories(psi, bkps, models)
    
    # Build MLMC model
    mlmc_model = build_mlmc_model(trajectories, max_order=4, min_support=2)
    
    # Determine starting states if not provided
    if starting_states is None:
        all_states = set()
        for traj in trajectories:
            all_states.update(traj['states'])
        starting_states = sorted(list(all_states))[:3]  # Top 3 most common
    
    # Create spanning trees
    spanning_tree_figures = {}
    for state in starting_states:
        print(f"Creating spanning tree for starting state {state}...")
        fig = create_mlmc_spanning_tree(
            mlmc_model=mlmc_model,
            starting_state=state,
            max_depth=4,
            top_k=3,
            min_probability=0.05
        )
        spanning_tree_figures[f'state_{state}'] = fig
    
    # Create comparison figure
    comparison_fig = create_multiple_starting_trees(mlmc_model, starting_states)
    
    return {
        'trajectories': trajectories,
        'mlmc_model': mlmc_model,
        'spanning_tree_figures': spanning_tree_figures,
        'comparison_figure': comparison_fig,
        'starting_states': starting_states
    }


# ============================================================================
# MLMC SPANNING TREE VISUALIZATION
# ============================================================================

def get_lifestate_colours():
    """
    Get the colour palette matching the lifestate plotting functions.
    Returns consistent colours for states across visualisations.
    """
    return [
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


def create_mlmc_spanning_tree_from_results(markov_results, starting_state, 
                                          max_depth=4, top_k=3, 
                                          min_probability=0.05,
                                          figsize=(20, 16),
                                          output_path=None):
    """
    Create MLMC spanning tree from markov analysis results.
    
    Args:
        markov_results: Results dict from run_comprehensive_analysis()
        starting_state: State to start the tree from
        max_depth: Maximum depth of the tree
        top_k: Number of top transitions to show at each level
        min_probability: Minimum probability threshold to include a transition
        figsize: Figure size tuple
        output_path: Optional path to save the figure
    
    Returns:
        matplotlib figure object
    """
    mlmc_model = markov_results['mlmc_model']
    
    fig = create_mlmc_spanning_tree(
        mlmc_model=mlmc_model,
        starting_state=starting_state,
        max_depth=max_depth,
        top_k=top_k,
        min_probability=min_probability,
        figsize=figsize
    )
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved spanning tree to: {output_path}")
    
    return fig


def create_mlmc_spanning_tree(mlmc_model, starting_state, 
                              max_depth=3, top_k=3, 
                              min_probability=0.05, 
                              figsize=(20, 16),
                              max_context_order=1):
    """
    Create a vertical spanning tree visualisation from MLMC model.
    
    Args:
        mlmc_model: Multi-Length Markov Chain model from build_mlmc_model()
        starting_state: The state to start the tree from
        max_depth: Maximum depth of the tree
        top_k: Number of top transitions to show at each level
        min_probability: Minimum probability threshold to include a transition
        figsize: Figure size tuple
        max_context_order: Maximum order of contexts to use (default 1 for consistent probabilities)
                          Order 1 means probabilities will sum to 100% at each node
    
    Returns:
        matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Get consistent colours matching lifestate plots
    base_colours = get_lifestate_colours()
    
    # Colours for different states
    unique_states = set()
    for context, data in mlmc_model.items():
        unique_states.update(data['probabilities'].keys())
        if isinstance(context, tuple):
            unique_states.update(context)
        else:
            unique_states.add(context)
    
    # Extend colour palette if needed
    n_colours_needed = max(unique_states) + 1 if unique_states else 10
    colours = base_colours * ((n_colours_needed // len(base_colours)) + 1)
    
    # Map state ID directly to colour (like lifestate plots)
    # State 0 -> colour[0], State 1 -> colour[1], etc.
    state_colors = {state: colours[state] for state in unique_states}
    
    # Build the tree structure
    tree_nodes = {}
    tree_edges = []
    node_positions = {}
    
    # Queue for BFS tree construction
    queue = deque([(starting_state, 0, (0, 0), 0, 1)])
    level_height = -6.0
    level_width = 6.0
    
    # Track nodes at each level for better positioning
    level_nodes = defaultdict(list)
    
    while queue and max_depth > 0:
        current_state, depth, parent_pos, branch_idx, total_branches = queue.popleft()
        
        if depth >= max_depth:
            continue
        
        # Create unique node ID
        node_id = f"state_{current_state}_depth_{depth}_branch_{branch_idx}"
        
        # Calculate vertical position (top to bottom)
        if depth == 0:
            pos = (0, 0)  # Root at top
        else:
            parent_x, parent_y = parent_pos
            if total_branches == 1:
                x_offset = 0
            else:
                branch_spread = level_width * (total_branches - 1) / 1.5
                x_offset = (branch_idx * level_width * 1.5) - branch_spread
            
            pos = (parent_x + x_offset, parent_y + level_height)
        
        node_positions[node_id] = pos
        level_nodes[depth].append((node_id, pos))
        
        # Find possible transitions from current state using MLMC model
        # ONLY use contexts up to max_context_order
        transitions = []
        
        for context, data in mlmc_model.items():
            # Skip contexts that exceed max_context_order
            if data['order'] > max_context_order:
                continue
            
            context_matches = False
            if isinstance(context, tuple):
                if context[-1] == current_state:
                    context_matches = True
            else:
                if context == current_state:
                    context_matches = True
            
            if context_matches:
                for next_state, prob in data['probabilities'].items():
                    if prob >= min_probability:
                        transitions.append((next_state, prob, data['support'], data['order']))
        
        # Remove duplicates, keep highest order context for each state (within max_context_order limit)
        state_transitions = {}
        for next_state, prob, support, order in transitions:
            if next_state not in state_transitions or order > state_transitions[next_state][3]:
                state_transitions[next_state] = (next_state, prob, support, order)
        
        transitions = list(state_transitions.values())
        transitions.sort(key=lambda x: x[1], reverse=True)
        
        # Only keep top_k transitions
        transitions = transitions[:top_k]
        
        # Store node information
        tree_nodes[node_id] = {
            'state': current_state,
            'depth': depth,
            'position': pos,
            'transitions': transitions
        }
        
        # Add children to queue
        for i, (next_state, prob, support, order) in enumerate(transitions):
            child_queue_item = (next_state, depth + 1, pos, i, len(transitions))
            queue.append(child_queue_item)
            
            # Store edge information
            tree_edges.append({
                'from': node_id,
                'to': f"state_{next_state}_depth_{depth+1}_branch_{i}",
                'next_state': next_state,
                'probability': prob,
                'support': support,
                'order': order
            })
    
    # Adjust positions to avoid overlaps
    _adjust_spanning_tree_positions(node_positions, level_nodes)
    
    # Draw the tree
    _draw_spanning_tree_nodes(ax, tree_nodes, node_positions, state_colors)
    _draw_spanning_tree_edges(ax, tree_edges, tree_nodes, node_positions)
    
    # Set up the plot
    all_x = [pos[0] for pos in node_positions.values()]
    all_y = [pos[1] for pos in node_positions.values()]
    
    margin_x = 4.0
    margin_y = 2.5
    ax.set_xlim(min(all_x) - margin_x, max(all_x) + margin_x)
    ax.set_ylim(min(all_y) - margin_y, max(all_y) + margin_y)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Title
    title_text = f'MLMC Decision Tree from State {starting_state}\n'
    title_text += f'Top {top_k} most probable transitions at each level '
    title_text += f'(Order {max_context_order} contexts)'
    ax.set_title(title_text, fontsize=18, fontweight='bold', pad=20)
    
    # Create legend
    legend_elements = []
    for state in sorted(unique_states):
        if isinstance(state, (int, float)):
            legend_elements.append(mpatches.Patch(color=state_colors[state], 
                                                  label=f'State {state}'))
    
    if legend_elements:
        ax.legend(handles=legend_elements, loc='upper right', 
                 bbox_to_anchor=(1.15, 1), fontsize=12)
    
    # Add level labels
    for level in range(max_depth):
        level_y = level * level_height
        if level_y in [pos[1] for pos in node_positions.values()]:
            ax.text(min(all_x) - margin_x + 0.5, level_y, f'Level {level}', 
                   ha='left', va='center', fontsize=12, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.7))
    
    plt.tight_layout()
    return fig


def _adjust_spanning_tree_positions(node_positions, level_nodes):
    """Adjust node positions to minimise overlaps"""
    for level, nodes in level_nodes.items():
        if len(nodes) <= 1:
            continue
            
        nodes.sort(key=lambda x: x[1][0])
        
        min_spacing = 5.0
        
        for i in range(1, len(nodes)):
            node_id, (x, y) = nodes[i]
            prev_node_id, (prev_x, prev_y) = nodes[i-1]
            
            if x - prev_x < min_spacing:
                new_x = prev_x + min_spacing
                node_positions[node_id] = (new_x, y)
                nodes[i] = (node_id, (new_x, y))


def _draw_spanning_tree_nodes(ax, tree_nodes, node_positions, state_colors):
    """Draw tree nodes with state information"""
    for node_id, node_data in tree_nodes.items():
        pos = node_positions[node_id]
        x, y = pos
        
        current_state = node_data['state']
        color = state_colors.get(current_state, 'lightgray')
        
        if node_data['depth'] == 0:
            base_size = 1.0
        else:
            base_size = 0.8
        
        # Draw main node
        node_patch = FancyBboxPatch(
            (x - base_size/2, y - base_size/2), 
            base_size, base_size,
            boxstyle="round,pad=0.05",
            facecolor=color,
            edgecolor='black',
            linewidth=2,
            alpha=0.9
        )
        ax.add_patch(node_patch)
        
        # Main state label
        ax.text(x, y, f'{current_state}', ha='center', va='center', 
               fontsize=14, fontweight='bold')


def _draw_spanning_tree_edges(ax, tree_edges, tree_nodes, node_positions):
    """Draw edges between nodes with probability labels"""
    for edge in tree_edges:
        from_id = edge['from']
        to_id = edge['to']
        
        if from_id not in node_positions or to_id not in node_positions:
            continue
            
        from_pos = node_positions[from_id]
        to_pos = node_positions[to_id]
        
        from_x, from_y = from_pos
        to_x, to_y = to_pos
        
        start_x = from_x
        start_y = from_y - 0.6
        end_x = to_x
        end_y = to_y + 0.6
        
        # Draw arrow with thickness based on probability
        arrow_width = 2 + edge['probability'] * 4
        alpha = 0.7 + edge['probability'] * 0.3
        
        ax.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                   arrowprops=dict(arrowstyle='->', lw=arrow_width, 
                                 color='darkblue', alpha=alpha))
        
        # Edge label - show actual probability (not rounded to nearest percent)
        mid_x = (start_x + end_x) / 2
        mid_y = (start_y + end_y) / 2
        
        # Use 1 decimal place for percentages to show actual values
        prob_label = f"{edge['probability']*100:.1f}%"
        ax.text(mid_x + 0.3, mid_y, prob_label, ha='center', va='center',
               fontsize=10, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.15", facecolor='white', 
                       edgecolor='darkblue', alpha=0.9))


# def generate_spanning_trees_for_cluster(markov_results, cluster_name="", 
#                                        output_dir="./", 
#                                        starting_states=None,
#                                        max_depth=3, top_k=3,
#                                        max_context_order=1):
#     """
#     Generate spanning trees for multiple starting states from a cluster's markov results.
    
#     Args:
#         markov_results: Results dict from run_comprehensive_analysis()
#         cluster_name: Name/identifier for the cluster
#         output_dir: Directory to save plots
#         starting_states: List of states to create trees for (if None, uses most common)
#         max_depth: Maximum depth of trees
#         top_k: Number of top transitions per level
#         max_context_order: Maximum order of contexts to use (default 1 for consistent probabilities)
    
#     Returns:
#         Dictionary mapping starting states to figure objects
#     """
#     import os
#     os.makedirs(output_dir, exist_ok=True)
    
#     trajectories = markov_results['trajectories']
#     mlmc_model = markov_results['mlmc_model']
    
#     # Determine starting states if not provided
#     if starting_states is None:
#         # Find most common initial states
#         initial_states = [traj['states'][0] for traj in trajectories if traj['states']]
#         state_counts = Counter(initial_states)
#         starting_states = [state for state, count in state_counts.most_common(3)]
    
#     figures = {}
    
#     for state in starting_states:
#         print(f"  Creating spanning tree for state {state}...")
        
#         fig = create_mlmc_spanning_tree(
#             mlmc_model=mlmc_model,
#             starting_state=state,
#             max_depth=max_depth,
#             top_k=top_k,
#             min_probability=0.05,
#             figsize=(20, 16),
#             max_context_order=max_context_order
#         )
        
#         save_path = f"{output_dir}/{cluster_name}_state_{state}_spanning_tree.png"
#         plt.savefig(save_path, dpi=150, bbox_inches='tight')
#         plt.close(fig)
        
#         figures[state] = fig
#         print(f"    Saved to: {save_path}")
    
#     return figures

def generate_spanning_trees_for_cluster(markov_results, cluster_name="", 
                                       output_dir="./", 
                                       starting_states=None,
                                       max_depth=4, top_k=3,
                                       max_context_order=1):
    """
    Generate spanning trees for multiple starting states from a cluster's markov results.
    
    Args:
        markov_results: Results dict from run_comprehensive_analysis()
        cluster_name: Name/identifier for the cluster
        output_dir: Directory to save plots
        starting_states: List of states to create trees for. If None, extracts all unique 
                        states from trajectories (recommended for capturing rare states)
        max_depth: Maximum depth of trees
        top_k: Number of top transitions per level
        max_context_order: Maximum order of contexts to use (default 1 for consistent probabilities)
    
    Returns:
        Dictionary mapping starting states to figure objects
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    trajectories = markov_results['trajectories']
    mlmc_model = markov_results['mlmc_model']
    
    # Determine starting states if not provided
    if starting_states is None:
        # Extract ALL unique states from trajectories (captures rare states)
        all_states = set()
        for traj in trajectories:
            all_states.update(traj['states'])
        starting_states = sorted(list(all_states))
        print(f"  Auto-detected {len(starting_states)} unique states: {starting_states}")
    
    figures = {}
    
    for state in starting_states:
        print(f"  Creating spanning tree for state {state}...")
        
        fig = create_mlmc_spanning_tree(
            mlmc_model=mlmc_model,
            starting_state=state,
            max_depth=max_depth,
            top_k=top_k,
            min_probability=0.05,
            figsize=(20, 16),
            max_context_order=max_context_order
        )
        
        save_path = f"{output_dir}/{cluster_name}_state_{state}_spanning_tree.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        figures[state] = fig
        print(f"    Saved to: {save_path}")
    
    return figures

# def generate_all_cluster_spanning_trees(markov_results_per_cluster, 
#                                        output_dir="./spanning_trees",
#                                        max_depth=3, top_k=3,
#                                        max_context_order=1):
#     """
#     Generate spanning trees for all clusters.
    
#     Args:
#         markov_results_per_cluster: Dict from run_cluster_markov_analysis()
#         output_dir: Directory to save all trees
#         max_depth: Maximum depth of trees
#         top_k: Number of top transitions per level
#         max_context_order: Maximum order of contexts to use (default 1 for consistent probabilities)
    
#     Returns:
#         Dictionary mapping cluster IDs to their spanning tree figures
#     """
#     import os
#     os.makedirs(output_dir, exist_ok=True)
    
#     print("\n" + "="*80)
#     print("GENERATING MLMC SPANNING TREES FOR ALL CLUSTERS")
#     print("="*80)
#     print(f"Output directory: {output_dir}")
#     print(f"Using order-{max_context_order} contexts (probabilities sum to 100% at each node)")
    
#     all_figures = {}
    
#     for cluster_idx, (rep_idx, markov_results) in enumerate(sorted(markov_results_per_cluster.items())):
#         print(f"\nCluster {cluster_idx} (Representative {rep_idx}):")
        
#         cluster_output_dir = f"{output_dir}/cluster_{cluster_idx}"
        
#         figures = generate_spanning_trees_for_cluster(
#             markov_results=markov_results,
#             cluster_name=f"cluster_{cluster_idx}",
#             output_dir=cluster_output_dir,
#             starting_states=None,  # Auto-detect most common
#             max_depth=max_depth,
#             top_k=top_k,
#             max_context_order=max_context_order
#         )
        
#         all_figures[rep_idx] = figures
    
#     print("\n" + "="*80)
#     print("ALL SPANNING TREES GENERATED")
#     print("="*80)
#     print(f"Total clusters: {len(all_figures)}")
    
#     return all_figures

def generate_all_cluster_spanning_trees(markov_results_per_cluster, 
                                       output_dir="./spanning_trees",
                                       max_depth=3, top_k=3,
                                       max_context_order=1,
                                       state_selection_mode='all'):
    """
    Generate spanning trees for all clusters.
    
    Args:
        markov_results_per_cluster: Dict from run_cluster_markov_analysis()
        output_dir: Directory to save all trees
        max_depth: Maximum depth of trees
        top_k: Number of top transitions per level
        max_context_order: Maximum order of contexts to use (default 1 for consistent probabilities)
        state_selection_mode: Strategy for selecting which states to visualise
            - 'all': Generate tree for every state observed in trajectories
            - 'frequent_initial': Top 3 most common initial states (original behaviour)
            - 'min_frequency': States appearing at least N times (requires min_occurrences parameter)
    
    Returns:
        Dictionary mapping cluster IDs to their spanning tree figures
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print("GENERATING MLMC SPANNING TREES FOR ALL CLUSTERS")
    print("="*80)
    print(f"Output directory: {output_dir}")
    print(f"State selection mode: {state_selection_mode}")
    print(f"Using order-{max_context_order} contexts (probabilities sum to 100% at each node)")
    
    all_figures = {}
    
    for cluster_idx, (rep_idx, markov_results) in enumerate(markov_results_per_cluster.items()):
        print(f"\nCluster {cluster_idx} (Representative {rep_idx}):")
        
        cluster_output_dir = f"{output_dir}/cluster_{cluster_idx}"
        
        # Determine which states to generate trees for based on selection mode
        starting_states = _select_states_for_spanning_trees(
            markov_results, 
            mode=state_selection_mode
        )
        
        print(f"  Generating spanning trees for {len(starting_states)} states: {starting_states}")
        
        figures = generate_spanning_trees_for_cluster(
            markov_results=markov_results,
            cluster_name=f"cluster_{cluster_idx}",
            output_dir=cluster_output_dir,
            starting_states=starting_states,
            max_depth=max_depth,
            top_k=top_k,
            max_context_order=max_context_order
        )
        
        all_figures[rep_idx] = figures
    
    print("\n" + "="*80)
    print("ALL SPANNING TREES GENERATED")
    print("="*80)
    print(f"Total clusters: {len(all_figures)}")
    
    return all_figures


def _select_states_for_spanning_trees(markov_results, mode='all', min_occurrences=1):
    """
    Determine which states should have spanning trees generated.
    
    Args:
        markov_results: Results dict from run_comprehensive_analysis()
        mode: Selection strategy
            - 'all': Every state observed in trajectories
            - 'frequent_initial': Top 3 most common starting states
            - 'min_frequency': States appearing at least min_occurrences times
        min_occurrences: Minimum frequency threshold (only used if mode='min_frequency')
    
    Returns:
        Sorted list of state IDs to generate spanning trees for
    """
    trajectories = markov_results['trajectories']
    
    if mode == 'all':
        # Extract all unique states from trajectories
        all_states = set()
        for traj in trajectories:
            all_states.update(traj['states'])
        return sorted(list(all_states))
    
    elif mode == 'frequent_initial':
        # Original behaviour: most common initial states
        initial_states = [traj['states'][0] for traj in trajectories if traj['states']]
        state_counts = Counter(initial_states)
        return [state for state, count in state_counts.most_common(3)]
    
    elif mode == 'min_frequency':
        # States appearing at least N times anywhere in trajectories
        state_counts = Counter()
        for traj in trajectories:
            state_counts.update(traj['states'])
        
        filtered_states = [state for state, count in state_counts.items() 
                          if count >= min_occurrences]
        return sorted(filtered_states)
    
    else:
        raise ValueError(f"Invalid state_selection_mode: {mode}. "
                        f"Must be 'all', 'frequent_initial', or 'min_frequency'")


# ============================================================================
# INDIVIDUAL TRAJECTORY PLOTTING
# ============================================================================

def get_all_models_from_results(markov_results):
    """
    Extract list of all unique states/models from markov results.
    Returns sorted list for consistent colouring.
    
    Args:
        markov_results: Results dict from run_comprehensive_analysis()
    
    Returns:
        Sorted list of all unique states
    """
    all_states = set()
    for traj in markov_results['trajectories']:
        all_states.update(traj['states'])
    return sorted(list(all_states))


def plot_individual_trajectory(trajectory, psi, cluster_data, bin_plot_func,
                               feature_names=None, title=None, output_path=None):
    """
    Plot a single person's trajectory with their binary data.
    
    Args:
        trajectory: Single trajectory dict with 'person_id', 'states', 'durations'
        psi: List of person start indices
        cluster_data: The binary data array for this cluster (numpy array)
        bin_plot_func: The bin_plot function to use (pass it in from pipeline module)
        feature_names: Optional list of feature names for interpretation
        title: Optional title for the plot
        output_path: Optional path to save figure
    
    Returns:
        None (displays/saves plot)
    """
    person_id = trajectory['person_id']
    states = trajectory['states']
    durations = trajectory['durations']
    
    # Get person's data slice
    start_idx = psi[person_id]
    if person_id + 1 < len(psi):
        end_idx = psi[person_id + 1]
    else:
        end_idx = cluster_data.shape[0]
    
    person_data = cluster_data[start_idx:end_idx, :]
    
    # Construct breakpoints from durations (relative to person's start)
    bkps = [0] + [sum(durations[:i+1]) for i in range(len(durations))]
    
    # Create title if not provided
    if title is None:
        state_sequence = ' → '.join(map(str, states))
        title = f"Person {person_id}: {state_sequence}"
    
    # Print info
    print(f"\nPlotting Person {person_id}:")
    print(f"  States: {states}")
    print(f"  Durations: {durations}")
    print(f"  Breakpoints: {bkps}")
    print(f"  Data shape: {person_data.shape}")
    
    # Call bin_plot (no psis since we're showing single person)
    bin_plot_func(person_data, bkps=bkps, psis=[], models=states, fp=output_path)
    
    if output_path:
        print(f"  Saved to: {output_path}")


def plot_pattern_examples(trajectories, psi, cluster_data, bin_plot_func,
                          pattern_type, n_examples=5, output_dir='./',
                          cluster_name='', **pattern_kwargs):
    """
    Find people matching a pattern and plot their trajectories.
    
    Args:
        trajectories: List of trajectory dicts from markov analysis
        psi: List of person start indices
        cluster_data: The binary data array for this cluster
        bin_plot_func: The bin_plot function to use (from pipeline module)
        pattern_type: Type of pattern to search for (e.g., 'exact_sequence')
        n_examples: Number of examples to plot
        output_dir: Directory to save plots
        cluster_name: Name for the cluster (used in filenames)
        **pattern_kwargs: Additional arguments for pattern matching
    
    Returns:
        List of person IDs that were plotted
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Find matching people
    matches = find_people_with_pattern(trajectories, pattern_type, **pattern_kwargs)
    
    if len(matches) == 0:
        print(f"No matches found for pattern '{pattern_type}' with {pattern_kwargs}")
        return []
    
    print(f"\n{'='*80}")
    print(f"Found {len(matches)} people matching pattern '{pattern_type}'")
    print(f"Plotting {min(n_examples, len(matches))} examples")
    print(f"{'='*80}")
    
    # Plot first n_examples
    plotted_ids = []
    for i, match in enumerate(matches[:n_examples]):
        person_id = match['person_id']
        states = match['states']
        
        # Find the full trajectory object
        trajectory = next(t for t in trajectories if t['person_id'] == person_id)
        
        # Create filename
        state_str = '_'.join(map(str, states))
        filename = f"{cluster_name}_person_{person_id}_states_{state_str}.png"
        output_path = os.path.join(output_dir, filename)
        
        # Plot
        plot_individual_trajectory(
            trajectory=trajectory,
            psi=psi,
            cluster_data=cluster_data,
            bin_plot_func=bin_plot_func,
            output_path=output_path
        )
        
        plotted_ids.append(person_id)
    
    print(f"\n✓ Plotted {len(plotted_ids)} individual trajectories")
    print(f"  Saved to: {output_dir}/")
    
    return plotted_ids


def plot_examples_for_all_clusters(markov_results_per_cluster, psi, 
                                   segmentations, bin_plot_func,
                                   pattern_type, output_dir='./individual_trajectories',
                                   n_examples=3, **pattern_kwargs):
    """
    Plot pattern examples for all clusters.
    
    Args:
        markov_results_per_cluster: Dict from run_cluster_markov_analysis()
        psi: List of person start indices
        segmentations: Segmentations dict from pipeline (contains cluster_data)
        bin_plot_func: The bin_plot function from pipeline module
        pattern_type: Type of pattern to search for
        output_dir: Base directory for saving plots
        n_examples: Number of examples per cluster
        **pattern_kwargs: Pattern matching arguments
    
    Returns:
        Dictionary mapping cluster IDs to lists of plotted person IDs
    """
    import os
    
    print("\n" + "="*80)
    print("PLOTTING PATTERN EXAMPLES FOR ALL CLUSTERS")
    print("="*80)
    print(f"Pattern: {pattern_type}")
    print(f"Pattern kwargs: {pattern_kwargs}")
    print(f"Examples per cluster: {n_examples}")
    
    all_plotted = {}
    
    for cluster_idx, (rep_idx, markov_results) in enumerate(markov_results_per_cluster.items()):
        print(f"\n{'='*80}")
        print(f"CLUSTER {cluster_idx} (Representative {rep_idx})")
        print(f"{'='*80}")
        
        # Get cluster data
        cluster_data = segmentations[rep_idx]['cluster_data']
        trajectories = markov_results['trajectories']
        
        # Create output directory for this cluster
        cluster_output_dir = os.path.join(output_dir, f'cluster_{cluster_idx}')
        
        # Plot examples
        plotted_ids = plot_pattern_examples(
            trajectories=trajectories,
            psi=psi,
            cluster_data=cluster_data,
            bin_plot_func=bin_plot_func,
            pattern_type=pattern_type,
            n_examples=n_examples,
            output_dir=cluster_output_dir,
            cluster_name=f'cluster_{cluster_idx}',
            **pattern_kwargs
        )
        
        all_plotted[rep_idx] = plotted_ids
    
    print("\n" + "="*80)
    print("ALL PATTERN EXAMPLES PLOTTED")
    print("="*80)
    total_plotted = sum(len(ids) for ids in all_plotted.values())
    print(f"Total individuals plotted: {total_plotted}")
    
    return all_plotted


def explore_spanning_tree_path(markov_results, psi, cluster_data, bin_plot_func,
                              path_sequence, n_examples=5, output_dir='./',
                              cluster_name=''):
    """
    Convenience function to explore a specific path from a spanning tree.
    
    This makes it easy to:
    1. See a path in the spanning tree (e.g., 3 → 7 → 3 → 7)
    2. Find real people who followed that path
    3. Plot their actual binary data
    
    Args:
        markov_results: Results dict from run_comprehensive_analysis()
        psi: List of person start indices
        cluster_data: The binary data array for this cluster
        bin_plot_func: The bin_plot function from pipeline module
        path_sequence: List of states representing the path (e.g., [3, 7, 3, 7])
        n_examples: Number of examples to plot
        output_dir: Directory to save plots
        cluster_name: Name for the cluster
    
    Returns:
        List of person IDs that were plotted
    """
    print(f"\n{'='*80}")
    print(f"EXPLORING PATH: {' → '.join(map(str, path_sequence))}")
    print(f"{'='*80}")
    
    trajectories = markov_results['trajectories']
    
    # Find exact matches
    plotted_ids = plot_pattern_examples(
        trajectories=trajectories,
        psi=psi,
        cluster_data=cluster_data,
        bin_plot_func=bin_plot_func,
        pattern_type='exact_sequence',
        sequence=path_sequence,
        n_examples=n_examples,
        output_dir=output_dir,
        cluster_name=cluster_name
    )
    
    # Also find people who contain this sequence (might have more states)
    print(f"\nAlso checking for people who CONTAIN this sequence...")
    matches_contains = find_people_with_pattern(
        trajectories, 
        'contains_sequence', 
        sequence=path_sequence
    )
    
    if len(matches_contains) > len(plotted_ids):
        print(f"  Found {len(matches_contains) - len(plotted_ids)} additional people who contain this sequence")
        print(f"  (but have additional states before/after)")
    
    return plotted_ids


# ============================================================================
# MARKOV PATTERN EXPLORATION AND PLOTTING
# ============================================================================

def extract_top_markov_patterns(markov_results, order=2, top_n=10):
    """
    Extract the most common patterns from a Markov model of given order.
    
    Args:
        markov_results: Results dict from run_comprehensive_analysis()
        order: Markov order (1, 2, or 3)
        top_n: Number of top patterns to extract
    
    Returns:
        List of tuples: (pattern_sequence, count, probability)
    """
    if order not in markov_results['markov_models']:
        print(f"Warning: Order {order} not found in markov models")
        return []
    
    model = markov_results['markov_models'][order]
    transitions = model['transitions']
    probabilities = model['probabilities']
    
    # Sort by count (descending)
    sorted_transitions = sorted(transitions.items(), key=lambda x: x[1], reverse=True)
    
    patterns = []
    for (from_state, to_state), count in sorted_transitions[:top_n]:
        prob = probabilities[(from_state, to_state)]
        
        # Convert to sequence
        if order == 1:
            sequence = [from_state, to_state]
        else:
            # from_state is a tuple for order > 1
            sequence = list(from_state) + [to_state]
        
        patterns.append({
            'sequence': sequence,
            'count': count,
            'probability': prob,
            'order': order
        })
    
    return patterns


def plot_markov_pattern(pattern, trajectories, psi, cluster_data, bin_plot_func,
                       n_examples=3, output_dir='./', cluster_name=''):
    """
    Plot examples of a specific Markov pattern.
    
    Args:
        pattern: Pattern dict from extract_top_markov_patterns()
        trajectories: List of trajectory dicts
        psi: List of person start indices
        cluster_data: Binary data array
        bin_plot_func: The bin_plot function
        n_examples: Number of examples to plot
        output_dir: Directory to save plots
        cluster_name: Cluster name for filenames
    
    Returns:
        Number of examples actually plotted
    """
    import os
    
    sequence = pattern['sequence']
    count = pattern['count']
    prob = pattern['probability']
    order = pattern['order']
    
    # Create subdirectory for this pattern
    pattern_str = '_'.join(map(str, sequence))
    pattern_name = f"order_{order}_pattern_{pattern_str}_count_{count}_prob_{prob:.0%}"
    pattern_dir = os.path.join(output_dir, pattern_name)
    os.makedirs(pattern_dir, exist_ok=True)
    
    print(f"\n  Pattern: {' → '.join(map(str, sequence))}")
    print(f"    Count: {count}, Probability: {prob:.1%}")
    
    # Find people who contain this sequence
    matches = find_people_with_pattern(
        trajectories,
        'contains_sequence',
        sequence=sequence
    )
    
    if len(matches) == 0:
        print(f"    No matching individuals found")
        return 0
    
    print(f"    Found {len(matches)} individuals with this pattern")
    print(f"    Plotting {min(n_examples, len(matches))} examples...")
    
    # Plot examples
    n_plotted = 0
    for i, match in enumerate(matches[:n_examples]):
        person_id = match['person_id']
        trajectory = next(t for t in trajectories if t['person_id'] == person_id)
        
        filename = f"{cluster_name}_person_{person_id}.png"
        output_path = os.path.join(pattern_dir, filename)
        
        plot_individual_trajectory(
            trajectory=trajectory,
            psi=psi,
            cluster_data=cluster_data,
            bin_plot_func=bin_plot_func,
            output_path=output_path
        )
        
        n_plotted += 1
    
    return n_plotted


# def explore_markov_patterns(markov_results, psi, cluster_data, bin_plot_func,
#                            orders=[1, 2, 3], top_n_per_order=5,
#                            examples_per_pattern=3, output_dir='./markov_patterns/',
#                            cluster_name=''):
#     """
#     Comprehensive exploration of Markov patterns with automatic plotting.
    
#     This function:
#     1. Extracts top patterns from each Markov order
#     2. Finds real people who exhibit each pattern
#     3. Plots examples organized by pattern type
#     4. Creates a summary report
    
#     Args:
#         markov_results: Results dict from run_comprehensive_analysis()
#         psi: List of person start indices
#         cluster_data: Binary data array for this cluster
#         bin_plot_func: The bin_plot function from pipeline module
#         orders: List of Markov orders to explore (default [1, 2, 3])
#         top_n_per_order: Number of top patterns per order
#         examples_per_pattern: Number of individual examples to plot per pattern
#         output_dir: Base directory for saving plots
#         cluster_name: Name for the cluster (used in filenames)
    
#     Returns:
#         Dictionary with summary statistics
#     """
#     import os
    
#     os.makedirs(output_dir, exist_ok=True)
    
#     print("\n" + "="*80)
#     print(f"EXPLORING MARKOV PATTERNS: {cluster_name}")
#     print("="*80)
    
#     trajectories = markov_results['trajectories']
#     summary = {
#         'total_patterns': 0,
#         'total_individuals_plotted': 0,
#         'patterns_by_order': {}
#     }
    
#     # Explore each order
#     for order in orders:
#         print(f"\n{'='*80}")
#         print(f"ORDER {order} PATTERNS")
#         print(f"{'='*80}")
        
#         # Extract top patterns
#         patterns = extract_top_markov_patterns(
#             markov_results,
#             order=order,
#             top_n=top_n_per_order
#         )
        
#         if len(patterns) == 0:
#             print(f"  No patterns found for order {order}")
#             continue
        
#         print(f"  Found {len(patterns)} top patterns")
        
#         # Create order subdirectory
#         order_dir = os.path.join(output_dir, f'order_{order}')
        
#         order_summary = {
#             'n_patterns': len(patterns),
#             'n_individuals_plotted': 0,
#             'patterns': []
#         }
        
#         # Plot each pattern
#         for pattern_idx, pattern in enumerate(patterns, 1):
#             print(f"\n  [{pattern_idx}/{len(patterns)}]", end=' ')
            
#             n_plotted = plot_markov_pattern(
#                 pattern=pattern,
#                 trajectories=trajectories,
#                 psi=psi,
#                 cluster_data=cluster_data,
#                 bin_plot_func=bin_plot_func,
#                 n_examples=examples_per_pattern,
#                 output_dir=order_dir,
#                 cluster_name=cluster_name
#             )
            
#             order_summary['n_individuals_plotted'] += n_plotted
#             order_summary['patterns'].append({
#                 'sequence': pattern['sequence'],
#                 'count': pattern['count'],
#                 'probability': pattern['probability'],
#                 'n_plotted': n_plotted
#             })
        
#         summary['patterns_by_order'][order] = order_summary
#         summary['total_patterns'] += len(patterns)
#         summary['total_individuals_plotted'] += order_summary['n_individuals_plotted']
    
#     # Create summary report
#     summary_path = os.path.join(output_dir, 'pattern_summary.txt')
#     _write_pattern_summary(summary, summary_path, cluster_name)
    
#     print("\n" + "="*80)
#     print("MARKOV PATTERN EXPLORATION COMPLETE")
#     print("="*80)
#     print(f"Total patterns explored: {summary['total_patterns']}")
#     print(f"Total individuals plotted: {summary['total_individuals_plotted']}")
#     print(f"Results saved to: {output_dir}")
#     print(f"Summary report: {summary_path}")
    
#     return summary

def explore_markov_patterns(markov_results, psi, cluster_data, bin_plot_func,
                           orders=[1, 2, 3], top_n_per_order=5,
                           examples_per_pattern=3, output_dir='./markov_patterns/',
                           cluster_name='', 
                           ensure_all_states_represented=True,
                           rare_state_examples=5,
                           max_additional_rare_states=10):
    """
    Comprehensive exploration of Markov patterns with systematic state space coverage.
    
    This function implements a two-phase exploration strategy:
    Phase 1: Extract and visualise the most frequent Markov patterns
    Phase 2: Ensure all observed states receive representation through exemplar trajectories
    
    The second phase is essential for capturing theoretically significant but infrequent
    behavioural states (e.g., parenthood transitions in retail contexts, rare disease
    progressions in medical data) that may be systematically excluded from frequency-based
    pattern extraction.
    
    Args:
        markov_results: Results dict from run_comprehensive_analysis() containing:
                       - trajectories: List of individual state sequences
                       - markov_models: Standard Markov chain models
                       - mlmc_model: Multi-Length Markov Chain model
        psi: List of person start indices for data segmentation
        cluster_data: Binary data array of shape (T, d) for this cluster
        bin_plot_func: Visualisation function from pipeline module
        orders: List of Markov orders to analyse (default [1, 2, 3])
        top_n_per_order: Number of most frequent patterns per order (default 5)
        examples_per_pattern: Number of exemplar trajectories per common pattern (default 3)
        output_dir: Base directory for plot output
        cluster_name: Cluster identifier for filename construction
        ensure_all_states_represented: Whether to guarantee at least one exemplar per state (default True)
        rare_state_examples: Number of exemplars per underrepresented state (default 2)
        max_additional_rare_states: Maximum additional states beyond those in top patterns
                                    (default 5, prevents excessive output generation)
    
    Returns:
        Dictionary containing:
        - total_patterns: Number of high-frequency patterns explored
        - total_individuals_plotted: Total exemplar trajectories visualised
        - patterns_by_order: Detailed statistics per Markov order
        - states_represented: Set of all states with at least one exemplar
        - underrepresented_states: List of states requiring supplementary exploration
    """
    import os
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print(f"EXPLORING MARKOV PATTERNS: {cluster_name}")
    print("="*80)
    
    trajectories = markov_results['trajectories']
    
    # Identify complete state space
    all_states = set()
    for traj in trajectories:
        all_states.update(traj['states'])
    
    print(f"Total unique states in cluster: {len(all_states)}")
    print(f"State space: {sorted(list(all_states))}")
    
    summary = {
        'total_patterns': 0,
        'total_individuals_plotted': 0,
        'patterns_by_order': {},
        'states_represented': set(),
        'underrepresented_states': [],
        'all_states_count': len(all_states)
    }
    
    # PHASE 1: Explore high-frequency Markov patterns
    print(f"\n{'='*80}")
    print("PHASE 1: HIGH-FREQUENCY PATTERN EXTRACTION")
    print(f"{'='*80}")
    
    for order in orders:
        print(f"\n{'='*80}")
        print(f"ORDER {order} PATTERNS")
        print(f"{'='*80}")
        
        patterns = extract_top_markov_patterns(
            markov_results,
            order=order,
            top_n=top_n_per_order
        )
        
        if len(patterns) == 0:
            print(f"  No patterns found for order {order}")
            continue
        
        print(f"  Extracted {len(patterns)} patterns")
        
        order_dir = os.path.join(output_dir, f'order_{order}')
        
        order_summary = {
            'n_patterns': len(patterns),
            'n_individuals_plotted': 0,
            'patterns': []
        }
        
        for pattern_idx, pattern in enumerate(patterns, 1):
            print(f"\n  [{pattern_idx}/{len(patterns)}]", end=' ')
            
            n_plotted = plot_markov_pattern(
                pattern=pattern,
                trajectories=trajectories,
                psi=psi,
                cluster_data=cluster_data,
                bin_plot_func=bin_plot_func,
                n_examples=examples_per_pattern,
                output_dir=order_dir,
                cluster_name=cluster_name
            )
            
            # Track which states have been visualised
            summary['states_represented'].update(pattern['sequence'])
            
            order_summary['n_individuals_plotted'] += n_plotted
            order_summary['patterns'].append({
                'sequence': pattern['sequence'],
                'count': pattern['count'],
                'probability': pattern['probability'],
                'n_plotted': n_plotted
            })
        
        summary['patterns_by_order'][order] = order_summary
        summary['total_patterns'] += len(patterns)
        summary['total_individuals_plotted'] += order_summary['n_individuals_plotted']
    
    # PHASE 2: Ensure comprehensive state representation
    if ensure_all_states_represented:
        print(f"\n{'='*80}")
        print("PHASE 2: COMPREHENSIVE STATE REPRESENTATION")
        print(f"{'='*80}")
        
        unrepresented_states = all_states - summary['states_represented']
        
        if len(unrepresented_states) == 0:
            print("  All states represented in high-frequency patterns")
            print("  No supplementary exploration required")
        else:
            print(f"  States requiring supplementary exploration: {len(unrepresented_states)}")
            print(f"  Unrepresented states: {sorted(list(unrepresented_states))}")
            
            # Prioritise unrepresented states by frequency
            # (plot least frequent first, as they are most likely to be analytically significant)
            state_frequencies = _compute_state_frequencies(trajectories)
            unrepresented_with_freq = [
                (state, state_frequencies[state]) 
                for state in unrepresented_states
            ]
            unrepresented_with_freq.sort(key=lambda x: x[1])  # Ascending frequency
            
            # Also identify underrepresented states (present in top patterns but with low coverage)
            # This catches states that appear in longer sequences but deserve individual attention
            underrepresented = _identify_underrepresented_states(
                all_states, 
                summary['states_represented'],
                state_frequencies,
                max_additional=max_additional_rare_states
            )
            
            states_to_explore = unrepresented_with_freq + underrepresented
            
            n_supplementary_plotted, explored_state_ids = _plot_supplementary_state_examples(
                states_to_explore=states_to_explore,
                trajectories=trajectories,
                psi=psi,
                cluster_data=cluster_data,
                bin_plot_func=bin_plot_func,
                output_dir=output_dir,
                cluster_name=cluster_name,
                n_examples=rare_state_examples
            )
            
            summary['underrepresented_states'] = explored_state_ids
            summary['states_represented'].update(explored_state_ids)
            summary['total_individuals_plotted'] += n_supplementary_plotted
    
    # Summary statistics
    coverage = len(summary['states_represented']) / len(all_states) * 100
    
    print(f"\n{'='*80}")
    print("EXPLORATION SUMMARY")
    print(f"{'='*80}")
    print(f"Total unique states: {len(all_states)}")
    print(f"States with exemplars: {len(summary['states_represented'])} ({coverage:.1f}%)")
    print(f"High-frequency patterns: {summary['total_patterns']}")
    print(f"Supplementary states explored: {len(summary['underrepresented_states'])}")
    print(f"Total individuals plotted: {summary['total_individuals_plotted']}")
    
    # Create summary report
    summary_path = os.path.join(output_dir, 'pattern_summary.txt')
    _write_pattern_summary(summary, summary_path, cluster_name)
    
    print(f"\nResults saved to: {output_dir}")
    print(f"Summary report: {summary_path}")
    
    return summary


def _compute_state_frequencies(trajectories):
    """
    Compute the occurrence frequency of each state across all trajectories.
    
    Args:
        trajectories: List of trajectory dictionaries
    
    Returns:
        Dictionary mapping state ID to occurrence count
    """
    state_counts = Counter()
    for traj in trajectories:
        state_counts.update(traj['states'])
    return dict(state_counts)


def _identify_underrepresented_states(all_states, represented_states, 
                                      state_frequencies, max_additional=5):
    """
    Identify states that appeared in top patterns but may warrant individual exploration.
    
    Selection criterion: States in the bottom tertile by frequency that were represented
    in compound patterns but not as isolated states. This captures theoretically significant
    rare states that appear in longer sequences.
    
    Args:
        all_states: Set of all observed states
        represented_states: Set of states appearing in top patterns
        state_frequencies: Dictionary mapping state ID to frequency
        max_additional: Maximum number of additional states to explore
    
    Returns:
        List of (state_id, frequency) tuples for underrepresented states
    """
    # States that were represented but are in bottom tertile by frequency
    frequency_threshold = np.percentile(list(state_frequencies.values()), 33)
    
    underrepresented = []
    for state in represented_states:
        if state_frequencies[state] <= frequency_threshold:
            underrepresented.append((state, state_frequencies[state]))
    
    # Sort by frequency (ascending) and limit
    underrepresented.sort(key=lambda x: x[1])
    
    return underrepresented[:max_additional]


def _plot_supplementary_state_examples(states_to_explore, trajectories, psi, 
                                       cluster_data, bin_plot_func, output_dir,
                                       cluster_name, n_examples=2):
    """
    Generate exemplar visualisations for states requiring supplementary exploration.
    
    Args:
        states_to_explore: List of (state_id, frequency) tuples
        trajectories: List of trajectory dictionaries
        psi: Person start indices
        cluster_data: Binary data array
        bin_plot_func: Visualisation function
        output_dir: Output directory
        cluster_name: Cluster identifier
        n_examples: Number of exemplars per state
    
    Returns:
        Tuple of (total_plots_generated, list_of_explored_state_ids)
    """
    import os
    
    if len(states_to_explore) == 0:
        return 0, []
    
    # Create directory for supplementary state exploration
    supp_dir = os.path.join(output_dir, 'supplementary_states')
    os.makedirs(supp_dir, exist_ok=True)
    
    print(f"\n  Generating exemplars for {len(states_to_explore)} state(s):")
    
    n_plotted = 0
    explored_state_ids = []
    
    for state, frequency in states_to_explore:
        state_dir = os.path.join(supp_dir, f'state_{state}')
        os.makedirs(state_dir, exist_ok=True)
        
        n_trajectories = len(trajectories)
        percentage = (frequency / n_trajectories) * 100
        print(f"    State {state}: {frequency} occurrences ({percentage:.1f}%)")
        
        # Find individuals exhibiting this state
        matches = find_people_with_pattern(
            trajectories,
            'contains_state',
            states=[state]
        )
        
        if len(matches) == 0:
            print(f"      Warning: No trajectories found containing state {state}")
            continue
        
        explored_state_ids.append(state)
        
        # Generate exemplar visualisations
        n_to_plot = min(n_examples, len(matches))
        print(f"      Plotting {n_to_plot} exemplar(s)")
        
        for i, match in enumerate(matches[:n_to_plot]):
            person_id = match['person_id']
            trajectory = next(t for t in trajectories if t['person_id'] == person_id)
            
            filename = f"{cluster_name}_state_{state}_person_{person_id}.png"
            output_path = os.path.join(state_dir, filename)
            
            plot_individual_trajectory(
                trajectory=trajectory,
                psi=psi,
                cluster_data=cluster_data,
                bin_plot_func=bin_plot_func,
                output_path=output_path
            )
            
            n_plotted += 1
    
    print(f"\n  ✓ Generated {n_plotted} supplementary exemplars for {len(explored_state_ids)} state(s)")
    
    return n_plotted, explored_state_ids


def _write_pattern_summary(summary, output_path, cluster_name):
    """
    Generate comprehensive text summary of pattern exploration results.
    
    Args:
        summary: Summary dictionary from explore_markov_patterns()
        output_path: Path for output text file
        cluster_name: Cluster identifier
    """
    with open(output_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write(f"MARKOV PATTERN EXPLORATION SUMMARY: {cluster_name}\n")
        f.write("="*80 + "\n\n")
        
        # Overall statistics
        f.write("OVERALL STATISTICS\n")
        f.write("-"*80 + "\n")
        f.write(f"Total unique states: {summary['all_states_count']}\n")
        f.write(f"States with exemplars: {len(summary['states_represented'])}\n")
        coverage = len(summary['states_represented']) / summary['all_states_count'] * 100
        f.write(f"State space coverage: {coverage:.1f}%\n")
        f.write(f"High-frequency patterns explored: {summary['total_patterns']}\n")
        f.write(f"Supplementary states explored: {len(summary['underrepresented_states'])}\n")
        f.write(f"Total individuals plotted: {summary['total_individuals_plotted']}\n\n")
        
        # High-frequency patterns by order
        for order in sorted(summary['patterns_by_order'].keys()):
            order_data = summary['patterns_by_order'][order]
            
            f.write(f"\n{'='*80}\n")
            f.write(f"ORDER {order} PATTERNS\n")
            f.write(f"{'='*80}\n")
            f.write(f"Number of patterns: {order_data['n_patterns']}\n")
            f.write(f"Individuals plotted: {order_data['n_individuals_plotted']}\n\n")
            
            for i, pattern in enumerate(order_data['patterns'], 1):
                seq_str = ' → '.join(map(str, pattern['sequence']))
                f.write(f"{i}. {seq_str}\n")
                f.write(f"   Frequency: {pattern['count']}, ")
                f.write(f"Probability: {pattern['probability']:.1%}, ")
                f.write(f"Exemplars: {pattern['n_plotted']}\n")
        
        # Supplementary state exploration
        if summary['underrepresented_states']:
            f.write(f"\n{'='*80}\n")
            f.write("SUPPLEMENTARY STATE EXPLORATION\n")
            f.write(f"{'='*80}\n")
            f.write(f"States explored: {summary['underrepresented_states']}\n\n")
            f.write("These states were either:\n")
            f.write("(a) Not represented in high-frequency patterns, or\n")
            f.write("(b) Appeared in compound patterns but warrant individual examination\n")
            f.write("    due to their theoretical significance despite low frequency.\n")
    
    print(f"\n✓ Comprehensive summary saved to: {output_path}")


def _write_pattern_summary(summary, output_path, cluster_name):
    """Write a text summary of explored patterns."""
    with open(output_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write(f"MARKOV PATTERN EXPLORATION SUMMARY: {cluster_name}\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Total patterns explored: {summary['total_patterns']}\n")
        f.write(f"Total individuals plotted: {summary['total_individuals_plotted']}\n\n")
        
        for order in sorted(summary['patterns_by_order'].keys()):
            order_data = summary['patterns_by_order'][order]
            
            f.write(f"\n{'='*80}\n")
            f.write(f"ORDER {order} PATTERNS\n")
            f.write(f"{'='*80}\n")
            f.write(f"Number of patterns: {order_data['n_patterns']}\n")
            f.write(f"Individuals plotted: {order_data['n_individuals_plotted']}\n\n")
            
            for i, pattern in enumerate(order_data['patterns'], 1):
                seq_str = ' → '.join(map(str, pattern['sequence']))
                f.write(f"{i}. {seq_str}\n")
                f.write(f"   Count: {pattern['count']}, ")
                f.write(f"Probability: {pattern['probability']:.1%}, ")
                f.write(f"Examples plotted: {pattern['n_plotted']}\n")
    
    print(f"\n✓ Summary report saved to: {output_path}")


def explore_all_clusters_markov_patterns(markov_results_per_cluster, psi, segmentations,
                                        bin_plot_func, orders=[1, 2, 3],
                                        top_n_per_order=5, examples_per_pattern=3,
                                        output_dir='./markov_patterns/'):
    """
    Explore Markov patterns for all clusters.
    
    Args:
        markov_results_per_cluster: Dict from run_cluster_markov_analysis()
        psi: List of person start indices
        segmentations: Segmentations dict from pipeline
        bin_plot_func: The bin_plot function from pipeline module
        orders: List of Markov orders to explore
        top_n_per_order: Number of top patterns per order
        examples_per_pattern: Number of examples per pattern
        output_dir: Base directory for all outputs
    
    Returns:
        Dictionary mapping cluster IDs to their summaries
    """
    import os
    
    print("\n" + "="*80)
    print("EXPLORING MARKOV PATTERNS FOR ALL CLUSTERS")
    print("="*80)
    
    all_summaries = {}
    
    for cluster_idx, (rep_idx, markov_results) in enumerate(sorted(markov_results_per_cluster.items())):
        cluster_output_dir = os.path.join(output_dir, f'cluster_{cluster_idx}')
        
        summary = explore_markov_patterns(
            markov_results=markov_results,
            psi=psi,
            cluster_data=segmentations[rep_idx]['cluster_data'],
            bin_plot_func=bin_plot_func,
            orders=orders,
            top_n_per_order=top_n_per_order,
            examples_per_pattern=examples_per_pattern,
            output_dir=cluster_output_dir,
            cluster_name=f'cluster_{cluster_idx}'
        )
        
        all_summaries[rep_idx] = summary
    
    print("\n" + "="*80)
    print("ALL CLUSTERS EXPLORED")
    print("="*80)
    total_patterns = sum(s['total_patterns'] for s in all_summaries.values())
    total_plotted = sum(s['total_individuals_plotted'] for s in all_summaries.values())
    print(f"Total patterns across all clusters: {total_patterns}")
    print(f"Total individuals plotted: {total_plotted}")
    
    return all_summaries
