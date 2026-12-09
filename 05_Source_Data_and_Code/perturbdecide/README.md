# PerturbDecide

A Python toolkit for shared-control variance, pilot scoring, held-out action comparison and fixed-action confirmation bounds. The command line starts from a task roster with locked calls. The study's replay and figure-reconstruction scripts are documented separately in the enclosing source archive.

## Install and run

Run from the extracted source archive.

    python -m pip install ./perturbdecide
    perturbdecide --help

An equivalent command from an installed environment is python -m perturbdecide.cli. For the worked archive examples, run python worked_followup_example.py from the archive's code directory. The package version identifies the software interface. The source ZIP name identifies the frozen computational baseline.

## Prepare a comparison

Align the two action vectors by task ID. Save the IDs and calls to a UTF-8 CSV with columns task_id, baseline_action, candidate_action and an optional weight column. Omit the weight column for equal weights. Provided weights are nonnegative and normalized across all tasks, including agreements.

    task_id,baseline_action,candidate_action,weight
    A,within,within,1
    B,defer,within,1
    C,outside,outside,1

The threshold loss uses within, outside and defer. For an advance endpoint, retain and advance are aliases for within and outside. The equivalence loss uses equivalent, divergent and defer. The two loss models use outside probability and smoothed equivalence probability, respectively. Defer cost defaults to 0.25.

### Step 5 with the reference unopened

    perturbdecide bound actions.csv --loss threshold --target 0.1

For the example, the unit-range bound is 1/3 and the directional bound is 0.25/3, so the target 0.1 is ruled out. The command accepts only the locked-action table. A bound at or above the target leaves it unresolved. The equivalence model uses the allowed smoothed equivalence probability from 0 to its maximum at zero effect. Supply --margin and --smoothing explicitly if they differ from 0.25 and 0.15.

### Steps 2–4 with a held-out reference

When the reference is intended for evaluation and its scores can be used, prepare a separate CSV.

    task_id,reference_probability
    A,0.05
    B,0.10
    C,0.90

    perturbdecide score actions.csv --loss threshold --reference reference.csv

This returns baseline and candidate mean loss and baseline minus candidate gain. Use the same eligible task roster for comparisons against the pilot, equal allocation and ranking with a matched control floor. For this example, candidate gain is 0.05.

### Step 1 from pilot quantities

The Python function linear_estimand_variance takes estimand weights, treatment variances and shared comparator variance. expected_crossover_panel_size compares one-arm and shared-control variance drops under the equal-weight, equal-cost design. Score preparation and genuine experimental acquisition constraints remain inputs to the analysis. The legacy four-phase pilot diagnostic is a heuristic example. The five-step guide in the article defines the matched evaluation and confirmation workflow.

Run the package checks with python -m unittest discover -s perturbdecide/tests -v from the archive's code directory after installation. The study package includes the source code for review. Public distribution terms and a permanent repository record are subject to author approval.
