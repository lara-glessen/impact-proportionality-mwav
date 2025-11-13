import gurobipy as gp
from gurobipy import GRB
from pabulib_sampling import csv_to_approval_profile
import os
import multiprocessing as mp
from multiprocessing import Pool, Lock, Semaphore
from datetime import datetime
import time
import math

semaphore = None
lock = None

def init(l, sem):
    global lock, semaphore
    lock = l
    semaphore = sem

def solve_custom_ilp(csv_path):
    approvals, _k_unused, filename, n, m = csv_to_approval_profile(csv_path)
    k = math.floor(m / 2)
    print(f"[INFO] {filename}: n = {n}, m = {m}, setting k = {k}", flush=True)

    N = range(n)
    C = range(m)
    L = range(1, k + 1)
    epsilon = 1e-6

    model = gp.Model(f"custom_ilp_{os.path.basename(filename)}")
    model.Params.OutputFlag = 0
    model.Params.Threads = 4
    model.Params.TimeLimit = 1800

    # Variables
    x = model.addVars(C, vtype=GRB.BINARY, name="x")
    a = model.addVars(C, vtype=GRB.BINARY, name="a")
    z = model.addVars(C, vtype=GRB.BINARY, name="z")
    y = model.addVars(N, L, vtype=GRB.BINARY, name="y")
    b = model.addVars(N, L, vtype=GRB.BINARY, name="b")

    # Objective
    model.setObjective(gp.quicksum(z[j] for j in C), GRB.MAXIMIZE)

    # Constraint: x and a are of size k
    model.addConstr(x.sum() == k, name="x_sum_k")
    model.addConstr(a.sum() == k, name="a_sum_k")

    # Coverage constraints
    for i in N:
        for l in L:
            model.addConstr(
                l * y[i, l] <= gp.quicksum(x[j] for j in approvals[i]),
                name=f"cover_y_{i}_{l}"
            )
            model.addConstr(
                l * b[i, l] <= gp.quicksum(a[j] for j in approvals[i]),
                name=f"cover_b_{i}_{l}"
            )

    # Fairness or aggregate balance constraints
    for j in C:
        for l in L:
            y_expr = gp.quicksum(1 - y[i, l] for i in N if j in approvals[i])
            b_expr = gp.quicksum(1 - b[i, l] for i in N if j in approvals[i])
            model.addConstr(
                y_expr <= l * (n / k) + n * x[j] - epsilon,
                name=f"balance_y_{j}_{l}"
            )
            model.addConstr(
                b_expr <= l * (n / k) + n * a[j] - epsilon,
                name=f"balance_b_{j}_{l}"
            )

    # z definition: item in exactly one of x or a
    for j in C:
        model.addConstr(z[j] <= x[j], name=f"z_le_x_{j}")
        model.addConstr(z[j] <= 1 - a[j], name=f"z_le_1minusa_{j}")

    model.optimize()

    if model.Status == GRB.Status.OPTIMAL:
        overlap = sum(1 for j in C if x[j].X > 0.5 and a[j].X > 0.5)
        distance = sum(z[j].X for j in C)
        print(f"{filename}: Optimal | Distance = {distance}, Overlap = {overlap}", flush=True)
        return {'feasible': True, 'optimal': True, 'distance': distance, 'overlap': overlap}

    elif model.SolCount > 0:
        overlap = sum(1 for j in C if x[j].X > 0.5 and a[j].X > 0.5)
        distance = sum(z[j].X for j in C)
        print(f"{filename}: Feasible (not optimal) | Distance = {distance}, Overlap = {overlap}", flush=True)
        return {'feasible': True, 'optimal': False, 'distance': distance, 'overlap': overlap}

    elif model.Status == GRB.Status.TIME_LIMIT:
        print(f"{filename}: Timeout, no feasible solution", flush=True)
        return {'feasible': 'timeout'}

    else:
        print(f"{filename}: Infeasible", flush=True)
        return {'feasible': False}


def worker(args):
    csv_path, results_path = args
    try:
        semaphore.acquire()
        try:
            solution = solve_custom_ilp(csv_path)
        finally:
            semaphore.release()
    except Exception as e:
        line = f"{os.path.basename(csv_path)}: ERROR - {str(e)}"
    else:
        if solution is None:
            line = f"{os.path.basename(csv_path)}: Skipped"
        elif solution['feasible'] == True:
            status = "Optimal" if solution.get('optimal') else "Feasible (not optimal)"
            line = f"{os.path.basename(csv_path)}: {status} | Distance: {solution['distance']} | Overlap: {solution['overlap']}"
        elif solution['feasible'] == 'timeout':
            line = f"{os.path.basename(csv_path)}: Timeout"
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
    results_path = os.path.join(output_dir, "max-dist-ejrplus-results.txt")

    with open(results_path, 'w') as f:
        f.write("Custom ILP Results:\n")

    csv_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith('.csv')]
    worker_args = [(csv_file, results_path) for csv_file in csv_files]

    l = Lock()
    sem = Semaphore(2)
    with Pool(processes=4, initializer=init, initargs=(l, sem)) as pool:
        for result_line in pool.imap_unordered(worker, worker_args):
            print(result_line)


if __name__ == "__main__":
    mp.set_start_method('fork' if os.name != 'nt' else 'spawn')
    main()

