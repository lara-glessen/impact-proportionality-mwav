# Standard library imports
import os
import csv
import signal
import random
from datetime import datetime
from multiprocessing import Pool
from itertools import product

# Third-party imports
import numpy as np
import matplotlib.pyplot as plt
from abcvoting import abcrules, properties, scores

# Local application/library imports
from synth_sampling import generate_custom_election, approval_scores, convert_to_profile, add_dict_entr
from prefsampling.core.euclidean import EuclideanSpace


class TimeoutException(Exception):
    pass

def handler(signum, frame):
    raise TimeoutException()
signal.signal(signal.SIGALRM, handler)


def sampling_dep_k(prof, com_size, num_samples, axiom, timeout_sec=900):
    """Sample dependently under axiom with timeout (only for Linux) find r JR committees (resp. EJR+) and
        1. compute JR-ratio of that instance
        2. compute for each candidate axiom-fraction and Power-Index-I
    """
    signal.alarm(timeout_sec)
    n = len(prof)
    num_prop = 0

    try:
        x = 0
        C = prof.candidates
        check_func = getattr(properties, f"check_{axiom}", n / com_size)

        while num_prop < num_samples:
            x += 1
            committee = random.sample(C, com_size)
            if check_func(prof, committee):
                num_prop += 1
        ratio = num_prop / x

        return ratio

    except TimeoutException:
        return "timeout"
    finally:
        signal.alarm(0)  # Disable the alarm after function ends


def write_results_dep_k_to_csv_synth(filename, dict_results, params, output_dir):
    """
    Writes the dictionary results to a CSV file with specified formatting.

    Parameters:
        filename (str): Base name for the CSV file.
        dict_results (dict): Dictionary where keys are labels and values are lists/arrays of results.
        num_voters (int): Number of voters (n).
        num_candidates (int): Number of candidates (m).
        axiom (str): Name of the axiom tested.
        num_samples (int): Number of samples (r).
    """
    # Construct the final filename
    final_filename =  filename + '.csv'
    filepath = os.path.join(output_dir, final_filename)

    # Ensure directory exists if filename includes a path
    os.makedirs(os.path.dirname(filepath), exist_ok=True) if os.path.dirname(final_filename) else None

    with open(filepath, mode='w', newline='') as file:
        writer = csv.writer(file)

        # Write metadata in the first row
        writer.writerow([f"{key}: {value}" for key, value in params.items()])

        # Write each key and corresponding array values
        for key, values in dict_results.items():
            row = [key] + list(values)
            writer.writerow(row)

    print(f"Results written to {final_filename}")


def run_analysis_dep_k_synth(filename, election, num_voters, num_candidates, num_samples, axiom, params, output_dir):

    ratios = np.zeros(num_candidates, float)
    approvals_rel = np.zeros(num_candidates, int)
    a_scores = approval_scores(election, num_candidates)
    prof = convert_to_profile(election, num_candidates, num_voters)

    for k in range(1, num_candidates+1):
        ratio = sampling_dep_k(prof, k, num_samples, axiom)
        if isinstance(ratio, str) and ratio == 'timeout':
            print('timeout: for k=', k, filename)
            ratio = np.nan
        ratios[k - 1] = ratio
        for score in a_scores:
            if score >= num_voters / k:
                approvals_rel[k - 1] += 1

    enumeration_to_k = np.arange(1, num_candidates+1)

    #save in .csv file
    dict_results = {}
    add_dict_entr(dict_results, 'k', enumeration_to_k)
    add_dict_entr(dict_results, 'axiom-ratio', ratios)
    add_dict_entr(dict_results, '#candidates with score >= n/k', approvals_rel)
    write_results_dep_k_to_csv_synth(filename, dict_results, params, output_dir)

    # Plot: k vs. Ratios with labels from approvals_rel
    plt.figure(figsize=(8, 6))
    plt.scatter(enumeration_to_k, ratios, color='blue')

    # Add labels next to each point
    for i, (x, y) in enumerate(zip(enumeration_to_k, ratios)):
        label = str(approvals_rel[i])
        plt.annotate(label, (x, y), textcoords="offset points", xytext=(5, 5), ha='left', fontsize=9)

    info_text = f"m: {num_candidates}, n: {num_voters}"
    plt.text(0.95, 0.05, info_text,
             transform=plt.gca().transAxes,
             fontsize=10,
             verticalalignment='bottom',
             horizontalalignment='right',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgrey', alpha=0.5))

    plt.xlabel('k')
    plt.ylabel('Ratio')
    plt.title('k vs. Ratio (labels: #candidates with score ≥ n/k)')
    plt.tight_layout()

    filename = os.path.join(output_dir, filename + '.png')  # Save inside the output folder
    plt.savefig(filename)
    plt.close()
    print(f"Plot saved to: {filename}")


# simulation for euclidean
def run_instance_dep_k_euc(args):
    seed, i, j, thresholds, dimensions, el_type, axiom, r, output_dir = args
    params = {'num_voters': 150, 'num_candidates': 50, 'num_dimensions': dimensions[j], 'voters_radius': thresholds[i], 'candidates_radius' : 0.0, 'voters_positions': EuclideanSpace.UNIFORM_CUBE, 'candidates_positions': EuclideanSpace.UNIFORM_CUBE,'seed': seed}
    keys_to_include = list(params.keys())
    selected_values = [params[keys_to_include[i]] for i in [2, 3, 7]]
    el = generate_custom_election(el_type, **params)

    filename = "euc_" + "_".join(str(v) for v in selected_values) + f"_{axiom}"

    m = params['num_candidates']
    n = params['num_voters']

    run_analysis_dep_k_synth(filename, el, n, m, r, axiom, params, output_dir)


# simulation for resampling
def run_instance_dep_k_res(args):
    seed, i, j, p_values, phi_values, el_type, axiom, r, output_dir = args
    params = {'num_voters': 150, 'num_candidates': 50, 'phi': phi_values[j], 'p': p_values[i], 'seed': seed}
    keys_to_include = list(params.keys())
    selected_values = [params[keys_to_include[i]] for i in [2, 3, 4]]
    el = generate_custom_election(el_type, **params)

    filename = "res_" + "_".join(str(v) for v in selected_values) + f"_{axiom}"
    m = params['num_candidates']
    n = params['num_voters']

    run_analysis_dep_k_synth(filename, el, n, m, r, axiom, params, output_dir)


def main():
    # Get current date and time
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Create output directory path
    output_dir = os.path.join(os.getcwd(), f"output_{timestamp}")

    # Make the directory
    os.makedirs(output_dir, exist_ok=True)

    # Optional: print where outputs will go
    print(f"[INFO] Saving all outputs to: {output_dir}")

    p_values = [0.1, 0.3]
    phi_values = [0.6, 0.7, 0.8, 0.9]
    thresholds = [0.04, 0.08, 0.12, 0.16, 0.2, 0.24, 0.28, 0.32]
    dimensions = [1, 2]

    num_seeds = 50
    r = 1000
    threads = 10

    for axiom in ['JR', 'EJR_plus']:
        euclidean_dir = os.path.join(output_dir, "euclidean", axiom)
        os.makedirs(euclidean_dir, exist_ok=True)

        jobs = list(product(range(num_seeds), range(len(thresholds)), range(len(dimensions))))
        job_args = [(seed, i, j, thresholds, dimensions, 'euclidean_vcr', axiom, r, euclidean_dir) for seed, i, j in jobs]

        # Build job list for euc and run with Pool
        with Pool(processes=threads) as pool:
             pool.map(run_instance_dep_k_euc, job_args)

    for axiom in ['JR', 'EJR_plus']:
        resampling_dir = os.path.join(output_dir, "resampling", axiom)
        os.makedirs(resampling_dir, exist_ok=True)

        jobs = list(product(range(num_seeds), range(len(p_values)), range(len(phi_values))))
        job_args = [(seed, i, j, p_values, phi_values, 'resampling', axiom, r, resampling_dir) for seed, i, j in jobs]

        # Build job list for res and run with Pool
        with Pool(processes=threads) as pool:
            pool.map(run_instance_dep_k_res, job_args)

    return 0


if __name__ == '__main__':
    main()

