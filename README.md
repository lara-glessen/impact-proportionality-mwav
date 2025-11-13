# Axiomatic Committee Sampling Framework

We provide a framework for sampling JR and EJR+ committees for both synthetic and real-world data, and include some ILP-based implementations requiring Gurobi.


# Requirements

- Python 3.8+
- Linux OS (due to use of 'signal.alarm' for timeouts)
- Gurobi license (for ILP-based scripts: ilp-max-dist-jr.py, ilp-max-dist-ejrplus.py, ilp-jr-not-ejrplus.py)
- The following Python packages: numpy (version <2), matplotlib, scipy, abcvoting, prefsampling

# Example usage:

python3 synth_sampling.py

# File Descriptions

## Sampling 

Each file based on sampling allows in the main function control over the parameters:

1. 'r': Number of axiom-satisfying committees to find 
2. 'threads': Number of parallel processes to run (default: 10)

### 1. synth_sampling.py

1. Generates synthetic elections under euclidean and resampling model

2. Runs sampling under axioms JR and EJR+ for each election for a single fixed k (timeout: 2 days)
- Saves '.csv' files with sampled data
- Produces two plots per configuration (Approval score vs. axiom prevalence, Power index vs. axiom prevalence)

3. All output is saved to a timestamped folder:

output_<timestamp>/euclidean/{JR,EJR_plus}/
output_<timestamp>/resampling/{JR,EJR_plus}/


### 2. pabulib_sampling.py

1. Reads the downloaded pabulib elections in folder 'pabulib-data/pabulib-mwav'

2. Runs sampling under axioms JR and EJR+ for each election for a single fixed k (timeout: 2 days):
- Saves '.csv' files with sampled data
- Produces two plots per pabulib-election (Approval score vs. axiom prevalence, Power index vs. axiom prevalence)

3. All output is saved to a timestamped folder:

output_<timestamp>/pabulib/{JR,EJR_plus}/


### 3. dep_k_synth_sampling.py

1. Generates synthetic elections under euclidean and resampling model

2. Runs sampling under axioms JR and EJR+ for each election, for each k in [m] (timeout per k: 15min)
- Saves '.csv' files with sampled data
- Produces one plot per configuration (axiom-fraction vs. k)

3. All output is saved to a timestamped folder:

output_<timestamp>/euclidean/{JR,EJR_plus}/
output_<timestamp>/resampling/{JR,EJR_plus}/


### 4. dep_k_pabulib_sampling.py

1. Reads the downloaded pabulib elections in folder 'pabulib-data/pabulib-mwav'

2. Runs sampling under axioms JR and EJR+ for each election, for each k in [m] (timeout per k: 15min)
- Saves '.csv' files with sampled data
- Produces one plot per pabulib-election (axiom-fraction vs. k)

3. All output is saved to a timestamped folder:

output_<timestamp>/pabulib/{JR,EJR_plus}/

## ILP

Each file based on sampling allows in the main function control over the parameters:

1. sem = Semaphore(2) # limits the number of parallel gurobi sessions to 2
2. 'processes': Number of parallel gurobi processes to run (default: 4)

### 5. ilp-max-dist-jr.py

1. Reads the downloaded pabulib elections in folder 'pabulib-data/pabulib-mwav'

2. For each election, tries to find two JR committees with maximum distance (timeout: 30 minutes):

3. Writes results for all elections in 

output_<timestamp>/max-dist-jr-results.txt


### 6. ilp-max-dist-ejrplus.py

1. Reads the downloaded pabulib elections in folder 'pabulib-data/pabulib-mwav'

2. For each election, tries to find two EJR+ committees with maximum distance (timeout: 30 minutes):

3. Writes results for all elections in 

output_<timestamp>/max-dist-ejrplus-results.txt



### 7. ilp-jr-not-ejrplus.py

1. Reads the downloaded pabulib elections in folder 'pabulib-data/pabulib-mwav'

2. For each election, tries to find a committee satisfying JR but not EJR+ distance (timeout: 30 minutes):

3. Writes results for all elections in 

output_<timestamp>/jr-not-ejr-results.txt










