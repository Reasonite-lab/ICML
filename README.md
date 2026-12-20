# When Are Repeated Labels Necessary for Shift Diagnosis?

This anonymous supplement contains the executable analyses, coefficients and task-level results. The main benchmark is a self-contained independent implementation using fresh seeds. All reported label budgets count fresh independent conditional responses. No existing answer is copied to create a second observation.

The theoretical statements in the manuscript are conditional minimax results for fixed finite score templates. The semi-synthetic benchmark uses fixed scikit-learn feature matrices with their original labels discarded, so it is intended as a controlled stress test and not as a real-domain performance evaluation.

The root source files are authoritative for the revised manuscript. Regenerate `coverage_project.zip` after checking out a revision if you need a bundled source archive.

## Reproduce

Use Python 3.12 in a clean environment. Run from the directory with this file. The input features are bundled with scikit-learn. There are no remote model or dataset dependencies after package installation.

```sh
python -m pip install -r code/requirements.txt
python code/witness.py
python code/exact.py
python code/reversal.py
python code/audit.py
python code/analysis.py
python code/check.py
python code/figures.py
```

These commands write to results and figs. Run in a copy if preserving untouched output matters. The audit uses four CPU processes. Use a writable Matplotlib cache directory. Timing and floating-point output may vary with the BLAS library, hardware and solver. Files in code/plan.sha256 identify the primary design script and comparison plan before generating results. This local record is not a timestamped external registration. Verify it by running sha256sum -c plan.sha256 inside code.

## How to read the files

- witness.py searches for feasible Bernstein tables and verifies rational coefficients. The search uses sufficient inequalities. A search failure does not prove infeasibility. witness.json records tables for scores 1/4, 1/2 and 3/4 with fractions 1/4, 1/2, 1/4. To use the block test pass type indices in the order of the coefficient lists and the actual type fractions. The implementation consumes ignored padding outcomes too.
- exact.py computes the permutation-family game using integer coefficients, likelihoods and Bellman values. In exact.csv, m = -1 permits a flexible split. The last two fields contain full rational risks. The earlier fields are decimals. Set policy=True when calling solve to get a decision table. Pass that table to play with an independent binary draw callback and NumPy random generator. No prior is estimated in this game.
- reversal.py evaluates the two tests on exactly the same four-response design using hypergeometric and binomial probabilities plus score convolution. The integer coefficient vector in this example is a separate homogeneous certificate. Results are in reversal.csv.
- audit.py constructs new semi-synthetic conditional laws and runs all plans. audit.csv.gz is keyed by data, family, seed, draw, protocol, pi, method. d is the working positive log shift. m is realized coverage. err0 and err1 are the two conditional errors. risk averages them. flip indicates a strictly wrong expected sign in one or both worlds. Probability units are used throughout the CSV files. Multiply risk differences by 100 to obtain percentage points.
- base is 20 doubles and 20 singles. pairs, triples and single use fixed replication. rank_only changes the score ranking but retains baseline counts. old_rank optimizes counts at the old ranking scale. joint is the primary design with scale 0.8 and penalty 2. pen1 and pen4 vary the penalty. cap2 imposes a maximum of two labels per input. fixed40 fixes 40 first and 20 additional visits without a cap of two.
- analysis.py generates main.csv, by_data.csv, by_family.csv, by_pi.csv, paired.csv and stress.csv. The latter contains equal-prior testing errors of the two selected mixtures for each n, not the worst paired risk. For the count of paired successes, the statistic might lose information about the pair.
- check.py independently enumerates small assignment games and arm histories, integer allocations and binary sequences. It verifies the certificates and checks the query budget on two constrained examples and several other splits. It also rebuilds complete conditional batches for two selected seeds.
- figures.py regenerates the three figures from result tables. The PNGs use high resolution to keep all fonts in the submission PDF Type 1.

## Example for the empirical design

```python
import sys
sys.path.insert(0, 'code')
import numpy as np
from audit import allocate, cutoff

g = np.linspace(0.05, 0.95, 120)
d = np.log(1.5)
rows = allocate(g, d)
threshold = cutoff(g, d, rows)
assert len(rows) == 60
print(len(set(rows)), threshold)
```

The threshold above is in count units. Query a new independent response at each occurrence of each selected row. Declare the shifted conditional law when total successes exceed the threshold, with the numerical tie rule described in the paper. For fixed coverage and at most two visits, use allocate(g, d, m=40, r=20, cap=2). This empirical design does not use the error budget. The analytic rate guarantee is for the separate polynomial procedure.
