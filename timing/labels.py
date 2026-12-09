"""Readable names used in the paper for the scenario and policy identifiers in the code.

The code, result files and fig*_data.csv keep the short identifiers (left); the manuscript, figures, Table 1 and the
Supplementary Tables use the labels (right).
"""
SCEN_LABEL = {"mc_mid": "Comorbidity-mid", "mc_high": "Comorbidity-high", "het_high": "Nonlinear-high",
              "lin_high": "Linear-high", "mc_lowtime": "Comorbidity-realistic", "het_lowtime": "Nonlinear-realistic"}
POL_LABEL = {"t4_ice": "T4-ICE", "fqi_lin": "FQI-linear", "fqi_deep": "FQI-deep", "fqi_cql": "FQI-CQL",
             "fqi_bcq": "FQI-BCQ", "natpol_q": "Class-Q", "natpol_bcq": "Class-BCQ", "best_single": "Class-single",
             "deadline_6h_A": "Deadline-6h", "forced_s0_A": "Forced-start"}
LABEL = {**SCEN_LABEL, **POL_LABEL}


def lab(*ids, sep=", "):
    """Label(s) for one or more identifiers, e.g. lab("fqi_cql", "fqi_bcq") -> 'FQI-CQL, FQI-BCQ'."""
    return sep.join(LABEL[i] for i in ids)
