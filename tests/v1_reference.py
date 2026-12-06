"""Verbatim copies of the v1 statistical functions (RealStats, AISTATS 2026 release).

Copied from ``utils.py`` and ``stat_test.py`` of the v1 release with only the ``tqdm`` progress
bars and the ``torch`` import removed, so that ``tests/test_legacy_equivalence.py`` can check
that ``RealStatsConfig.legacy()`` reproduces v1 exactly without a GPU stack.
DO NOT EDIT: this file is a frozen reference.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum

import networkx as nx
import numpy as np
from scipy.stats import chi2_contingency, combine_pvalues, kstest, norm, spearmanr


class TestType(Enum):
    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"


def calculate_chi2_cremer_v_and_corr(i, j, dist_1, dist_2, bins):
    """Compute Cramér's V and correlation for two distributions."""
    try:
        corr, _ = spearmanr(dist_1, dist_2)
        correlation = abs(corr)
        contingency_table, _, _ = np.histogram2d(dist_1, dist_2, bins=(bins, bins), range=[[0, 1], [0, 1]])
        chi2_stat, _, _, _ = chi2_contingency(contingency_table)
        n = contingency_table.sum()
        k = min(contingency_table.shape)
        cramers_v = np.sqrt(chi2_stat / (n * (k - 1)))
        return i, j, cramers_v, correlation
    except ValueError:
        return i, j, -1, correlation


def compute_chi2_and_corr_matrix(keys, distributions, max_workers=128, bins=10):
    """Compute Chi-Square-derived association metrics and correlation matrix."""
    # Stage 2.1: Pairwise dependence testing via chi-square and Cramér's V.
    num_dists = len(distributions)
    chi2_p_matrix = np.zeros((num_dists, num_dists))
    corr_matrix = np.zeros((num_dists, num_dists))

    tasks = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for i in range(num_dists):
            dist_1 = distributions[i]
            for j in range(num_dists):
                if i <= j:
                    continue
                dist_2 = distributions[j]
                tasks.append(executor.submit(calculate_chi2_cremer_v_and_corr, i, j, dist_1, dist_2, bins))

        for future in as_completed(tasks):
            i, j, chi2_p, corr = future.result()
            if chi2_p is not None:
                chi2_p_matrix[i, j] = chi2_p
                chi2_p_matrix[j, i] = chi2_p
                corr_matrix[i, j] = corr
                corr_matrix[j, i] = corr

    return chi2_p_matrix, corr_matrix


def find_largest_independent_group_iterative(keys, p_matrix, p_threshold=0.05, test_type="chi2"):
    """Enumerate maximal cliques that satisfy the independence threshold."""
    # Stage 2.2: Independence graph construction from weakly associated statistics.
    graph = nx.Graph()
    graph.add_nodes_from(keys)

    if test_type == "chi2":
        indices = np.triu(p_matrix >= p_threshold, k=1)
    else:
        masked_p = p_matrix.copy()
        masked_p[np.tril_indices_from(masked_p)] = 1
        indices = masked_p < p_threshold

    rows, cols = np.where(indices)
    edges = np.column_stack((np.array(keys)[rows], np.array(keys)[cols]))
    graph.add_edges_from(edges)

    subgraph = graph.subgraph([node for node, degree in graph.degree() if degree > 0])
    return list(nx.find_cliques(subgraph))


def compute_cdf(histogram_values, bins=1000, test_id=None):
    """Compute histogram and cumulative distribution for a statistic."""
    hist, bin_edges = np.histogram(histogram_values, bins=bins, density=True)
    cdf = np.cumsum(hist) * np.diff(bin_edges)
    return hist, bin_edges, cdf


def perform_ensemble_testing(pvalues, ensemble_test):
    """Aggregate p-values according to the requested ensemble method."""
    if ensemble_test == 'stouffer':
        stats = []
        pvals = []
        for p in pvalues:
            stat, pval = combine_pvalues(p, method='stouffer')
            stats.append(stat)
            pvals.append(pval)
        return np.array(stats), np.array(pvals)

    if ensemble_test == 'manual-stouffer':
        pvalues = np.clip(pvalues, np.finfo(np.float32).eps, 1.0 - np.finfo(np.float32).eps)
        inverse_z_scores = norm.ppf(pvalues)
        stouffer_z = np.sum(inverse_z_scores, axis=1) / np.sqrt(pvalues.shape[1])
        stouffer_pvalues = norm.cdf(stouffer_z)
        return stouffer_z, stouffer_pvalues

    if ensemble_test == 'minp':
        pvalues = np.clip(pvalues, np.finfo(np.float32).eps, 1.0 - np.finfo(np.float32).eps)
        min_pvals = np.min(pvalues, axis=1)
        n = pvalues.shape[1]
        aggregated_pvals = 1 - (1 - min_pvals) ** n
        return norm.ppf(aggregated_pvals), aggregated_pvals

    raise ValueError(f"Invalid ensemble test: {ensemble_test}")


def finding_optimal_independent_subgroup_deterministic(
    keys,
    chi2_p_matrix,
    pvals_matrix,
    ensemble_test,
    ks_pvalue_abs_threshold=0.25,
    cremer_v_threshold=0.05,
    preferred_statistics=None,
):
    """Deterministic search over cliques favouring preferred statistics."""
    # Stage 2.3: Maximal clique validation with KS uniformity safeguard.
    preferred_lookup = {
        token.lower()
        for stat in preferred_statistics or ()
        if stat is not None and (token := str(stat).strip())
    }
    preferred_total = len(preferred_lookup)

    candidates = []
    cliques = find_largest_independent_group_iterative(
        keys, chi2_p_matrix, p_threshold=cremer_v_threshold, test_type="cramer_v"
    )

    for clique in cliques:
        independent_keys_group = list(clique)
        independent_indices = [keys.index(key) for key in independent_keys_group]
        independent_pvals = pvals_matrix[independent_indices].T
        _, ensembled_pvals = perform_ensemble_testing(independent_pvals, ensemble_test)
        ensembled_pvals_subsampled = np.random.choice(ensembled_pvals, size=1000, replace=False)
        _, ks_pvalue = kstest(ensembled_pvals_subsampled, 'uniform', args=(0, 1))
        if abs(ks_pvalue - 0.5) > ks_pvalue_abs_threshold:
            continue

        matched_preferred = {
            preferred_token
            for preferred_token in preferred_lookup
            if any(preferred_token in key.lower() for key in independent_keys_group)
        }
        candidates.append({
            'group': independent_keys_group,
            'size': len(independent_keys_group),
            'ks_pvalue': ks_pvalue,
            'matched_preferred': matched_preferred,
        })

    if not candidates:
        raise ValueError("No valid groups found within the KS p-value range")

    if preferred_total:
        key_fn = lambda c: (len(c['matched_preferred']), c['size'])
    else:
        key_fn = lambda c: (c['size'],)

    best_candidate = max(candidates, key=key_fn)
    best_results = {
        'best_KS': best_candidate['ks_pvalue'],
        'best_N': best_candidate['size'],
        'best_alpha_threshold': cremer_v_threshold,
    }

    if preferred_total:
        preferred_hits = len(best_candidate['matched_preferred'])
        best_results['preferred_hits'] = preferred_hits
        best_results['preferred_total'] = preferred_total
        best_results['preferred_coverage_ratio'] = preferred_hits / preferred_total
        best_results['preferred_missing'] = preferred_total - preferred_hits

    return best_candidate['group'], best_results, None


def calculate_cdfs_pvalues(real_population_cdfs, input_samples_values, test_type=TestType.LEFT):
    """
    Calculate p-values for input samples against real population CDFs.
    """
    p_values_per_test = []
    for descriptor, sample in input_samples_values.items():
        _, bin_edges, population_cdf = real_population_cdfs[descriptor]

        bin_index = np.clip(np.digitize(sample, bin_edges) - 1, 0, len(population_cdf) - 1)
        pvalue = None

        if test_type == TestType.LEFT:
            # Only compute left-tailed p-values
            pvalue = population_cdf[bin_index]

        elif test_type == TestType.RIGHT:
            # Only compute right-tailed p-values
            left_p_values = population_cdf[bin_index]
            pvalue = 1 - left_p_values

        elif test_type == TestType.BOTH:
            # Compute two-tailed p-values
            left_p_values = population_cdf[bin_index]
            right_p_values = 1 - left_p_values
            pvalue = np.minimum(left_p_values, right_p_values) * 2

        p_values_per_test.append(pvalue)

    return p_values_per_test


def validate_real_population_cdfs(real_population_cdfs, input_samples):
    """
    Ensure all descriptors in input samples are present in real_population_cdfs.
    """
    sample_descriptors = set(input_samples[0].keys())
    missing_descriptors = sample_descriptors - real_population_cdfs.keys()
    if missing_descriptors:
        raise KeyError(f"Descriptors missing in real_population_cdfs: {missing_descriptors}")


def calculate_pvals_from_cdf(real_population_cdfs, samples_histogram, test_type=TestType.LEFT):
    input_samples = [dict(zip(samples_histogram.keys(), values)) for values in zip(*samples_histogram.values())]
    validate_real_population_cdfs(real_population_cdfs, input_samples)
    input_samples_pvalues = [calculate_cdfs_pvalues(real_population_cdfs, sample, test_type) for sample in input_samples]
    return input_samples_pvalues
