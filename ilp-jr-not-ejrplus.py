
import gurobipy as gp
from gurobipy import GRB
import math
from pabulib_sampling import csv_to_approval_profile
from datetime import datetime
import os
import multiprocessing as mp
from multiprocessing import Pool, Lock
from multiprocessing import Semaphore
import time

semaphore = None  # global semaphore for limiting concurrent Gurobi sessions
lock = None       # global lock for file writing

def init(l, sem):
    global lock, semaphore
    lock = l
    semaphore = sem


def solve_ilp_for_csv(csv_path):
    approvals, _k_unused, filename, n, m = csv_to_approval_profile(csv_path)
    k = math.floor(m / 2)
    print(f"[INFO] {filename}: n = {n}, m = {m}, setting k = {k}", flush=True)

    epsilon = 1e-6
    N = range(n)
    C = range(m)

    total_time_limit = 1800  # Total time for the entire instance
    start_time = time.time()

    for ell in range(2, k + 1):
        elapsed_time = time.time() - start_time
        remaining_time = total_time_limit - elapsed_time

        if remaining_time <= 0:
            print(f"Timeout (overall) for {filename} before ell = {ell}", flush=True)
            return {'feasible': 'timeout', 'ell': ell - 1}

        model = gp.Model(f"committee_feasibility_ell_{ell}")
        model.Params.OutputFlag = 0
        model.Params.Threads = 50
        model.Params.TimeLimit = remaining_time  # Use remaining time only!

        x = model.addVars(C, vtype=GRB.BINARY, name="x")
        y = model.addVars(N, vtype=GRB.BINARY, name="y")
        v = model.addVars(N, vtype=GRB.BINARY, name="v")
        u = model.addVars(C, vtype=GRB.BINARY, name="u")

        model.addConstr(x.sum() == k, name="committee_size")

        for i in N:
            for j in approvals[i]:
                model.addConstr(y[i] >= x[j], name=f"y_ge_x_v{i}_c{j}")
            model.addConstr(y[i] <= gp.quicksum(x[j] for j in approvals[i]), name=f"y_le_sum_x_v{i}")

        for j in C:
            disapprovals = gp.quicksum(1 - y[i] for i in N if j in approvals[i])
            model.addConstr(disapprovals <= (n / k) - epsilon, name=f"strict_ineq_c{j}")

        model.addConstr(v.sum() >= ell * n / k, name="group_size")
        model.addConstr(u.sum() >= 1, name="common_approvals")

        for j in C:
            for i in N:
                in_approval = 1 if j in approvals[i] else 0
                model.addConstr(u[j] <= in_approval + (1 - v[i]), name=f"u_le_indicator_v{i}_c{j}")

        for i in N:
            approved_set = approvals[i]
            lhs = gp.quicksum(x[j] for j in approved_set)
            model.addConstr(lhs <= ell - 1 + m * (1 - v[i]), name=f"strict_committee_bound_v{i}")

        model.optimize()

        if model.status == GRB.Status.OPTIMAL or model.SolCount > 0:
            print(f"Model is feasible for {filename} with ell = {ell}", flush=True)
            return {'feasible': True, 'ell': ell}
        elif model.status == GRB.Status.TIME_LIMIT:
            print(f"Timeout for {filename} at ell = {ell} (partial)", flush=True)
            return {'feasible': 'timeout', 'ell': ell}

    print(f"No ell found for which model is feasible for {filename}", flush=True)
    return {'feasible': False}



def worker(args):
    csv_path, results_path = args
    try:
        semaphore.acquire()
        try:
            solution = solve_ilp_for_csv(csv_path)
        finally:
            semaphore.release()
    except Exception as e:
        line = f"{os.path.basename(csv_path)}: ERROR - {str(e)}"
    else:
        if solution is None:
            line = f"{os.path.basename(csv_path)}: Skipped (committee size k missing or error)"
        elif solution['feasible'] == True:
            line = f"{os.path.basename(csv_path)}: Feasible (ell = {solution['ell']})"
        elif solution['feasible'] == 'timeout':
            line = f"{os.path.basename(csv_path)}: Timeout (stopped at ell = {solution['ell']})"
        else:
            line = f"{os.path.basename(csv_path)}: Infeasible"

    with lock:
        with open(results_path, 'a') as f:
            f.write(line + "\n")

    return line


def main():
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(os.getcwd(), f"output_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"[INFO] Saving all outputs to: {output_dir}")

    folder_path = "pabulib-data/pabulib-mwav"
    results_path = os.path.join(output_dir, "jr-not-ejr-results.txt")

    with open(results_path, 'w') as f:
        f.write("Feasibility results:\n")

    csv_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith('.csv')]
    worker_args = [(csv_file, results_path) for csv_file in csv_files]

    l = Lock()
    sem = Semaphore(2)  # limit to 2 concurrent Gurobi sessions
    # 4 workers but max 2 concurrent Gurobi solves
    with Pool(processes=4, initializer=init, initargs=(l, sem)) as pool:
        for result_line in pool.imap_unordered(worker, worker_args):
            print(result_line)

if __name__ == "__main__":
    mp.set_start_method('fork')
    main()
