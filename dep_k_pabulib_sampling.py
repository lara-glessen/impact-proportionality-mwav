# Standard library imports
import os
import csv
import glob
import math
import traceback
from datetime import datetime
from multiprocessing import Pool

# Third-party imports
import numpy as np
import matplotlib.pyplot as plt  # Corrected from `matplotlib as plt`

# Local application/library imports
from synth_sampling import approval_scores, convert_to_profile, add_dict_entr
from dep_k_synth_sampling import sampling_dep_k
from pabulib_sampling import csv_to_approval_profile



def write_results_dep_k_to_csv_pb(filename, dict_results, num_voters, num_candidates, axiom, num_samples, output_dir):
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
    final_filename = filename + '_' + axiom + '.csv'
    filepath = os.path.join(output_dir, final_filename)

    # Ensure directory exists if filename includes a path
    os.makedirs(os.path.dirname(filepath), exist_ok=True) if os.path.dirname(final_filename) else None

    with open(filepath, mode='w', newline='') as file:
        writer = csv.writer(file)

        # Write metadata in the first row
        writer.writerow([f"n: {num_voters}", f"m: {num_candidates}", f"axiom: {axiom}", f"r: {num_samples}"])

        # Write each key and corresponding array values
        for key, values in dict_results.items():
            row = [key] + list(values)
            writer.writerow(row)

    print(f"Results written to {final_filename}")


def run_analysis_dep_k_pb(approvals, num_voters, num_candidates, axiom, num_samples, filename, output_dir):

    ratios = np.zeros(num_candidates, float)
    approvals_rel = np.zeros(num_candidates, int)
    a_scores = approval_scores(approvals, num_candidates)
    prof = convert_to_profile(approvals, num_candidates, num_voters)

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
    write_results_dep_k_to_csv_pb(filename, dict_results, num_voters, num_candidates, axiom, num_samples, output_dir)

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

    plt.savefig(os.path.join(output_dir, filename), format='png')
    filename = filename + '_' + axiom + '.png'
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()
    print(f"Plot saved to: {filename}")


def run_instance_dep_k_pb(args):
    filepath, axiom, r, axiom_output_dir = args
    try:
        approvals,  _ , filename, num_voters, num_candidates = csv_to_approval_profile(filepath)
        run_analysis_dep_k_pb(approvals, num_voters, num_candidates, axiom, r, filename, axiom_output_dir)
    except Exception as e:
        print(f"Error processing {filepath} for {axiom}: {e}")


def main():
    # Get current date and time
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Create output directory path
    output_dir = os.path.join(os.getcwd(), f"output_{timestamp}", "pabulib")
    os.makedirs(output_dir, exist_ok=True)

    print(f"[INFO] Saving all outputs to: {output_dir}")

    # CSV input directory
    input_dir = 'pabulib-data/pabulib-mwav'
    csv_files = glob.glob(os.path.join(input_dir, '*.csv'))

    axioms = ['JR', 'EJR_plus']
    r = 1000
    threads = 10

    for axiom in axioms:
        axiom_output_dir = os.path.join(output_dir, axiom)
        os.makedirs(axiom_output_dir, exist_ok=True)

        job_args = [(filepath, axiom, r, axiom_output_dir) for filepath in csv_files]

        with Pool(processes=threads) as pool:
            pool.map(run_instance_dep_k_pb, job_args)

    return 0

if __name__ == '__main__':
    main()
