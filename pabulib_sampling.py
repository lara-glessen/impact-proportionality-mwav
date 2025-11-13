# Standard library imports
import os
import csv
import glob
import math
from datetime import datetime
from multiprocessing import Pool

# Local application/library imports
from synth_sampling import (
    _stringify,
    approval_scores,
    convert_to_profile,
    timeout_handler,
    create_scatter_plot,
    add_dict_entr,
    rounded_pcc,
    max_distance,
    avg_distance,
    comp_distance,
    voting_rules,
    sampling,
)


def csv_to_approval_profile(csv_path):
    approvals = []
    k = None  # Committee size
    num_voters = 0
    num_candidates = 0

    # Read the CSV file
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader, None)  # Skip the first row (just zeros)
        for row in reader:
            if row[0] == 'k': # Attention, not the k we use!
                k = math.floor(float(row[1])) # Committee size (k), immer abrunden!
                continue  # Skip to the next row

            # For each voter, create a set of approved candidates (based on '1' values)
            approval = {i for i, val in enumerate(row) if val.strip() == '1'}
            approvals.append(approval)

            # Update number of voters
            num_voters += 1

            # Update number of candidates (the number of columns in each row)
            num_candidates = max(num_candidates, len(row))  # Ensure we get the maximum column count

    # Extract the filename without the directory and .csv extension
    filename = os.path.splitext(os.path.basename(csv_path))[0]

    # Return the approvals, committee size, filename, number of voters, and number of candidates
    return approvals, k, filename, num_voters, num_candidates


def write_arrays_to_csv_pb(params, fts, dict_results, ratio, distances, results_vot_rules, output_dir):
    """
    Creates a CSV file with a structured format for Participatory Budgeting (PB) use cases.

    Parameters:
        params (dict): Parameters used to construct the filename.
        fts (dict): Features dictionary (first row).
        dict_results (dict): Keyed arrays of results.
        ratio (float): Final scalar value to write.
        distances (dict): Distances between JR-committees or similar.
        results_vot_rules (dict): Voting rule comparison results.
        output_dir (str): Directory to write the CSV into.

    Returns:
        str: Full path to the written CSV file.
    """
    import os, csv, re

    os.makedirs(output_dir, exist_ok=True)

    # Construct filename from sorted param keys
    keys = sorted(params)
    filename_parts = [_stringify(params[k]) for k in keys]
    sanitized_parts = [re.sub(r'[^\w.-]', '_', part) for part in filename_parts]
    filename = '_'.join(sanitized_parts) + ".csv"
    full_path = os.path.join(output_dir, filename)

    with open(full_path, mode='w', newline='') as file:
        writer = csv.writer(file)

        # First row: fts dictionary as "key:value"
        writer.writerow([f"{k}:{_stringify(v)}" for k, v in fts.items()])

        # Main results
        for key, array in dict_results.items():
            # Special handling for dict-valued keys like 'pair-impact'
            if isinstance(array, dict):
                formatted_items = [f"{k}: {v}" for k, v in array.items()]
                writer.writerow([key] + formatted_items)
            else:
                if not hasattr(array, '__iter__') or isinstance(array, str):
                    raise ValueError(f"The value for '{key}' is not a proper iterable.")
                writer.writerow([key] + list(array))

        # Distance row
        writer.writerow(['distance of JR-committees'] + [f"{k}: {v}" for k, v in distances.items()])

        # Ratio row
        writer.writerow(['ratio', _stringify(ratio)])

        # Voting rule results
        writer.writerow(['results_vot_rules'])  # header to separate this section
        for key, value in results_vot_rules.items():
            if not hasattr(value, '__iter__') or isinstance(value, str):
                value = [value]  # wrap single value
            writer.writerow([key] + list(value))

    return full_path


def run_analysis_pb(approvals, num_voters, num_candidates, com_size, axiom, num_samples, filename, output_dir):
    """
    Run sampling and analysis for Participatory Budgeting data and save results using the new sampling_new_features.

    Parameters:
        approvals (list): Approval data of voters.
        num_voters (int): Number of voters.
        num_candidates (int): Number of candidates.
        com_size (int): Committee size.
        axiom (str): Axiom name for sampling.
        num_samples (int): Number of samples to draw.
        filename (str): Filename base for output.
        output_dir (str): Directory to save output CSV.

    Returns:
        tuple: (ratio, list of pccs, list of distances)
    """

    fts = {'filename': filename}
    add_dict_entr(fts, 'axiom', axiom)
    params = fts.copy()
    m = num_candidates
    n = num_voters

    a2 = approval_scores(approvals, m)
    prof = convert_to_profile(approvals, m, n)

    # Use new sampling function
    a1, a3, ratio, distances, pair_appearance, pair_shared_approvals, pair_impact, triplet_appearance, committee_approval_scores, committee_coverage_scores = sampling(prof, com_size, num_samples, axiom, 86400)
    add_dict_entr(fts, 'k', com_size)
    add_dict_entr(fts, 'm', m)
    add_dict_entr(fts, 'n', n)

    dict_results = {
        'prevalence': a1,
        'approval-scores': a2,
        'power-index-I': a3,
        'pair-appearance': pair_appearance,
        'pair-shared-approvals': pair_shared_approvals,
        'pair-impact': pair_impact,
        'triplet-appearance': triplet_appearance,
        'committee-approval-scores': committee_approval_scores,
        'committee-coverage-scores': committee_coverage_scores
    }

    results_vot_rules = voting_rules(prof, com_size)
    file = write_arrays_to_csv_pb(params, fts, dict_results, ratio, distances, results_vot_rules, output_dir)

    pcc = [rounded_pcc(a2, a1), rounded_pcc(a3, a1)]
    dist = [max_distance(distances), avg_distance(distances)]

    distances_comp = [
        comp_distance(dict_results['approval-scores'], com_size, results_vot_rules),
        comp_distance(dict_results['power-index-I'], com_size, results_vot_rules),
        comp_distance(dict_results['prevalence'], com_size, results_vot_rules)
    ]

    create_scatter_plot(file, [2], 1, dist, [pcc[0]], [distances_comp[0]], 'approval', output_dir)
    create_scatter_plot(file, [3], 1, dist, pcc[1:2], distances_comp[1:2], 'power-index-I', output_dir)

    return ratio, pcc, distances_comp


def run_instance_pb(args):
    filepath, axiom, r, axiom_output_dir = args
    try:
        approvals, k, filename, num_voters, num_candidates = csv_to_approval_profile(filepath)
        k = math.floor(num_candidates / 2)  # newly defined k!
        run_analysis_pb(approvals, num_voters, num_candidates, k, axiom, r, filename, axiom_output_dir)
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
    r = 5000
    threads = 10

    for axiom in axioms:
        axiom_output_dir = os.path.join(output_dir, axiom)
        os.makedirs(axiom_output_dir, exist_ok=True)

        job_args = [(filepath, axiom, r, axiom_output_dir) for filepath in csv_files]

        with Pool(processes=threads) as pool:
            pool.map(run_instance_pb, job_args)

    return 0

if __name__ == '__main__':
    main()






