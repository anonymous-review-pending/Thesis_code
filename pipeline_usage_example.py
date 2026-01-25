from pipeline_functions import *
from markov_functions import *

# import csv
df = pd.read_csv('filepath.csv')

# filter df if required
# df = df.iloc[:, :] 

# convert to numpy array
data = np.array(df)

# define a list of person start indices
psi = ...

# create pipeline instance
pipeline = BinaryTimeSeriesPipeline(data, seed=42, person_start_indices=psi)

# Stage 1
selected = pipeline.select_features(mode='auto', n_random_segs=50)
print(selected)

# Stage 2 - define number of clusters
clusters = pipeline.cluster_features(n_clusters=2)
print(clusters)

# Stage 3
segmentations = pipeline.segment_clusters(show_plots=True, segments_lower=, segments_upper=, classes_lower=, classes_upper=, filter_threshold=1, min_size=5)
print(segmentations)

feature_names = {}
for key, item in clusters.items():
    # print(key, item)
    feature_names[key] = list(df.columns[item])

# After running pipeline:
plot_all_clusters(
    segmentations=segmentations,
    output_dir='file_path',
    feature_names_dict=feature_names,
    show_plots=False  # Set to True if you want to see them
)

# 1. Run markov analysis for all clusters
markov_results = run_cluster_markov_analysis(segmentations, psi, verbose=True)

# 2. Print summary
print_cluster_markov_summary(markov_results)

# 3. Save results
save_cluster_markov_results(markov_results, 'file_path.pkl')

# 4. Generate spanning trees
all_trees = generate_all_cluster_spanning_trees(
    markov_results_per_cluster=markov_results,
    output_dir='file_path'
)

# Explore patterns for all clusters at once
all_summaries = explore_all_clusters_markov_patterns(
    markov_results_per_cluster=markov_results,
    psi=psi,
    segmentations=segmentations,
    bin_plot_func=bin_plot,
    output_dir='file_path'
)
