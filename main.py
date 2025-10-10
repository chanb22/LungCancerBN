# CSC4025Z Artifical Intelligence
# Assignment 1: Bayesian Networks
# Department of Computer Science, University of Cape Town
# Authors: Unays Bhad (BHDUNA001), Channing Bellamy (BLLCHA013), Raaziq Parkar (PRKRAA002)
# Date: 8 October 2025

import pandas as pd
import pyagrum as gum
import pyagrum.lib.notebook as gnb


def build_network(
    net: gum.BayesNet | gum.InfluenceDiagram,
    df: pd.DataFrame,
) -> None:
    """
    This builds the network (reusable across BN and DN)
    """

    # Add all nodes as binary
    for col in list(df.columns):
        net.add(gum.LabelizedVariable(col, col, 2))

    # Add arcs connecting nodes (motivation commented as BibTeX label)

    net.addArc("SMOKING", "COUGHING")  # LungCancer
    net.addArc("SMOKING", "SHORTNESS_OF_BREATH")  # LungCancer

    net.addArc("SMOKING", "LUNG_CANCER")  # SmokingLungCancer
    net.addArc("OLD_AGE", "LUNG_CANCER")  # AgeLungCancer
    net.addArc("FEMALE", "LUNG_CANCER")  # GenderLungCancer

    net.addArc("LUNG_CANCER", "COUGHING")  # LuncCancer
    net.addArc("LUNG_CANCER", "SHORTNESS_OF_BREATH")  # LuncCancer
    net.addArc("LUNG_CANCER", "CHEST_PAIN")  # LuncCancer


def add_cpts_to_network(
    net: gum.BayesNet | gum.InfluenceDiagram,
    df: pd.DataFrame,
) -> None:
    """
    Adds calculated conditional probability tables for every node in a network
    """

    # Repeat for every node in df
    nodes = [net.variable(node_id).name() for node_id in net.nodes()]
    for node in nodes:

        # Get parents names
        parents = [net.variable(p).name() for p in net.parents(node)]

        if len(parents) == 0:
            # Calc cpt if no parents
            cpt = df[node].value_counts(normalize=True).sort_index()
            net.cpt(node).fillWith(cpt.values)
        else:
            # Calc cpt if parents
            cpt = (
                df.groupby(parents, observed=False)[node]
                .value_counts(normalize=True)
                .unstack()
                .sort_index()
            )
            net.cpt(node).fillWith(cpt.values.flatten())


# --- Data loading

# Load CSV dataset
df = pd.read_csv("./resampled-lung-cancer.csv")

# --- Data preprocessing

# Rename some columns for better consistency
df = df.rename(
    columns={
        "CHRONIC DISEASE": "CHRONIC_DISEASE",
        "FATIGUE ": "FATIGUE",
        "ALLERGY ": "ALLERGY",
        "ALCOHOL CONSUMING": "ALCOHOL_CONSUMING",
        "SHORTNESS OF BREATH": "SHORTNESS_OF_BREATH",
        "SWALLOWING DIFFICULTY": "SWALLOWING_DIFFICULTY",
        "CHEST PAIN": "CHEST_PAIN",
    }
)

# Drop unused columns
unused_cols = [
    "ANXIETY",
    "PEER_PRESSURE",
    "CHRONIC_DISEASE",
    "FATIGUE",
    "ALLERGY",
    "WHEEZING",
    "ALCOHOL_CONSUMING",
    "SWALLOWING_DIFFICULTY",
]
df.drop(columns=unused_cols, axis=1, inplace=True)

# Map booleans (2 or 1 to be 'YES' or 'NO')
df_cols = list(df.columns)
bool_cols = [item for item in df_cols if item not in ["GENDER", "AGE"]]
for c in bool_cols:
    df[c] = df[c].replace({2: 1, 1: 0})

# Discretize age into 2 categories with high YOUNG because under-represented
df["OLD_AGE"] = pd.cut(df["AGE"], bins=[0, 65, 200], labels=[0, 1])

# Convert GENDER into FEMALE
df["FEMALE"] = df["GENDER"].map({"M": 0, "F": 1}).astype(int)

# Convert LUNG_CANCER to binary
df["LUNG_CANCER"] = df["LUNG_CANCER"].map({"NO": 0, "YES": 1}).astype(int)

# Drop AGE and FEMALE
df.drop(columns=["AGE", "GENDER"], axis=1, inplace=True)

# --- Networks construction

# Create bayesian network
bn = gum.BayesNet("LungCancerBN")
build_network(bn, df)
add_cpts_to_network(bn, df)

# Create decision network
dn = gum.InfluenceDiagram()
build_network(dn, df)
add_cpts_to_network(dn, df)

# Add decision making and utility nodes to decision network
dn.addDecisionNode(
    gum.LabelizedVariable("RECOMMEND_SCREENING", "RECOMMEND_SCREENING", 2)
)
dn.addUtilityNode(gum.LabelizedVariable("U", "U", 1))

# Add link between utility and result probability
dn.addArc("RECOMMEND_SCREENING", "U")
dn.addArc("LUNG_CANCER", "U")

# Set utility values
dn.utility("U")[{"RECOMMEND_SCREENING": 0, "LUNG_CANCER": 0}] = 10
dn.utility("U")[{"RECOMMEND_SCREENING": 0, "LUNG_CANCER": 1}] = -30
dn.utility("U")[{"RECOMMEND_SCREENING": 1, "LUNG_CANCER": 0}] = -10
dn.utility("U")[{"RECOMMEND_SCREENING": 1, "LUNG_CANCER": 1}] = 30

# Display network (use dn)
display(dn)

# Display CPTs (can only use bn)
cpts = [bn.cpt(node) for node in bn.names()]
names = list(bn.names())
batch_size = 2
for i in range(0, len(cpts), batch_size):
    gnb.sideBySide(*cpts[i : i + batch_size], captions=names[i : i + batch_size])

# --- Network usage

# # Perform inference on BN without evidence
# ie = gum.LazyPropagation(bn)
# ie.makeInference()

# # Perform inference on BN with some evidence
# evidence = {"SMOKING": 1, "YELLOW_FINGERS": 1, "COUGHING": 1}
# for var, val in evidence.items():
#     ie.addEvidence(var, val)
# ie.makeInference()

# # Perform inference on DN without evidence
# ie_dn = gum.ShaferShenoyLIMIDInference(dn)
# ie_dn.makeInference()
# print(f"Optimal decision: {ie_dn.optimalDecision('RECOMMEND_SCREENING')}")
# print(f"Expected utility: {ie_dn.MEU()}")

# gnb.showInference(dn, evs=evidence)

queries = [
    {"FEMALE": 1, "OLD_AGE": 1, "SMOKING": 1, "COUGHING": 1, "SHORTNESS_OF_BREATH": 1},
    {"FEMALE": 0, "OLD_AGE": 0, "SMOKING": 0, "COUGHING": 1},
    {"FEMALE": 0, "OLD_AGE": 0, "SMOKING": 0, "COUGHING": 0, "SHORTNESS_OF_BREATH": 0},
]

# BN queries
for q in queries:
    # Evidence needs to be reset for each query
    ie_bn = gum.LazyPropagation(bn)
    for var, val in q.items():
        ie_bn.addEvidence(var, val)
    ie_bn.makeInference()

    print(f"Query {q}: P(LUNG_CANCER=1) = {ie_bn.posterior('LUNG_CANCER')[1]}")

# DN queries
for q in queries:
    # Evidence needs to be reset for each query
    ie_dn = gum.ShaferShenoyLIMIDInference(dn)
    for var, val in q.items():
        ie_dn.addEvidence(var, val)
    ie_dn.makeInference()

    print(
        f"Query {q}: Optimal decision: {ie_dn.optimalDecision('RECOMMEND_SCREENING')}, Expected utility = {ie_dn.MEU()}"
    )
