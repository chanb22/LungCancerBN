# %load main.py
# CSC4025Z Artifical Intelligence
# Assignment 1: Bayesian Networks
# Department of Computer Science, University of Cape Town
# Authors: Unays Bhad (BHDUNA001), Channing Bellamy (BLLCHA013), Raaziq Parkar (PRKRAA002)
# Date: 8 October 2025

import pandas as pd
import pyagrum as gum
import pyagrum.lib.notebook as gnb


def calculate_cpts(df, bn):
    """
    Calculate Conditional Proabability Tables manually from the dataset and populate bn.
    """
    
    # AGE_CATEGORY - Root Node 
    age_probs = df['AGE_CATEGORY'].value_counts(normalize=True)
    bn.cpt("AGE_CATEGORY")[:] = [age_probs['YOUNG'], age_probs['OLD']]
    
    # GENDER - Root Node 
    gender_probs = df['GENDER'].value_counts(normalize=True)
    bn.cpt("GENDER")[:] = [gender_probs['F'], gender_probs['M']]
    
    # SMOKING - Root Node
    smoking_probs = df['SMOKING'].value_counts(normalize=True)
    bn.cpt("SMOKING")[:] = [smoking_probs['NO'], smoking_probs['YES']]
    
    # YELLOW_FINGERS - PARENT: SMOKING
    cpt = pd.crosstab(df['SMOKING'], df['YELLOW_FINGERS'], normalize='index')
    bn.cpt("YELLOW_FINGERS")[{'SMOKING': 'NO'}] = [cpt.loc['NO', 'NO'], cpt.loc['NO', 'YES']]
    bn.cpt("YELLOW_FINGERS")[{'SMOKING': 'YES'}] = [cpt.loc['YES', 'NO'], cpt.loc['YES', 'YES']]
    
    # CHEST_PAIN - PARENT: LUNG_CANCER
    cpt = pd.crosstab(df['LUNG_CANCER'], df['CHEST_PAIN'], normalize='index')
    bn.cpt("CHEST_PAIN")[{'LUNG_CANCER': 'NO'}] = [cpt.loc['NO', 'NO'], cpt.loc['NO', 'YES']]
    bn.cpt("CHEST_PAIN")[{'LUNG_CANCER': 'YES'}] = [cpt.loc['YES', 'NO'], cpt.loc['YES', 'YES']]
    
    # LUNG_CANCER - PARENTS: AGE_CATEGORY, GENDER, SMOKING
    lung_cancer_group = df.groupby(['AGE_CATEGORY', 'GENDER', 'SMOKING'])['LUNG_CANCER'].value_counts(normalize=True).unstack(fill_value=0)
    
    for age in ['YOUNG', 'OLD']:
        for gender in ['F', 'M']:
            for smoking in ['NO', 'YES']:
                probs = lung_cancer_group.loc[(age, gender, smoking)]
                bn.cpt("LUNG_CANCER")[{
                    'AGE_CATEGORY': age,
                    'GENDER': gender,
                    'SMOKING': smoking
                }] = [probs['NO'], probs['YES']]

                # Set Manully 
                # bn.cpt("LUNG_CANCER")[{
                #     'AGE_CATEGORY': age,
                #     'GENDER': gender,
                #     'SMOKING': smoking
                # }] = [0.5, 0.5]
    
    
    # COUGHING PARENTS: SMOKING, LUNG_CANCER
    coughing_group = df.groupby(['SMOKING', 'LUNG_CANCER'])['COUGHING'].value_counts(normalize=True)
    
    for smoking in ['NO', 'YES']:
        for lc in ['NO', 'YES']:
            probs = coughing_group.loc[(smoking, lc)]
            bn.cpt("COUGHING")[{
                'SMOKING': smoking,
                'LUNG_CANCER': lc
            }] = [probs['NO'], probs['YES']]

            # Set Manually 
            # bn.cpt("COUGHING")[{
            #     'SMOKING': smoking,
            #     'LUNG_CANCER': lc
            # }] = [0.5, 0.5]
    
    
    # SHORTNESS_OF_BREATH - PARENT: SMOKING, LUNG_CANCER
    sob_group = df.groupby(['SMOKING', 'LUNG_CANCER'])['SHORTNESS_OF_BREATH'].value_counts(normalize=True).unstack(fill_value=0)
    
    for smoking in ['NO', 'YES']:
        for lc in ['NO', 'YES']:
            probs = sob_group.loc[(smoking, lc)]
            bn.cpt("SHORTNESS_OF_BREATH")[{
                'SMOKING': smoking,
                'LUNG_CANCER': lc
            }] = [probs['NO'], probs['YES']]

            # Set Manually 
            # bn.cpt("SHORTNESS_OF_BREATH")[{
            #     'SMOKING': smoking,
            #     'LUNG_CANCER': lc
            # }] = [0.5, 0.5]

    return bn



# Load CSV dataset
df = pd.read_csv("survey lung cancer.csv")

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

# Map booleans (2 or 1 to be 'YES' or 'NO')
bool_cols = [
    "SMOKING",
    "YELLOW_FINGERS",
    "ANXIETY",
    "PEER_PRESSURE",
    "CHRONIC_DISEASE",
    "FATIGUE",
    "ALLERGY",
    "WHEEZING",
    "ALCOHOL_CONSUMING",
    "COUGHING",
    "SHORTNESS_OF_BREATH",
    "SWALLOWING_DIFFICULTY",
    "CHEST_PAIN",
    "LUNG_CANCER",
]
for c in bool_cols:
    df[c] = df[c].replace({2: "YES", 1: "NO"}).astype(str)

# Discretize age into 3 categories with high YOUNG because under-represented
df["AGE_CATEGORY"] = pd.cut(
    df["AGE"], bins=[0, 50, 200], labels=["YOUNG", "OLD"]
)
df["AGE_CATEGORY"] = df["AGE_CATEGORY"].astype(str)

# Unays CPT gen code here 

# Create bayesian network
bn = gum.BayesNet("LungCancerBN")
# Create decision network
dn = gum.InfluenceDiagram()

# This builds the network (reusable across BN and DN)
def build_network(network: gum.BayesNet | gum.InfluenceDiagram) -> None:
    # Define helper function to add nodes more easily
    def add_binary_node(network, name):
        return network.add(gum.LabelizedVariable(name, name, ["NO", "YES"]))

    # Add age and gender categorical nodes
    network.add(gum.LabelizedVariable("AGE_CATEGORY", "AGE_CATEGORY", ["YOUNG", "OLD"]))
    network.add(gum.LabelizedVariable("GENDER", "GENDER", ["M", "F"]))

    # Add all the binary nodes
    #add_binary_node(network, "PEER_PRESSURE")
    add_binary_node(network, "SMOKING")
    add_binary_node(network, "YELLOW_FINGERS")
    #add_binary_node(network, "ALCOHOL_CONSUMING")
    #add_binary_node(network, "CHRONIC_DISEASE")
    #add_binary_node(network, "ALLERGY")
    #add_binary_node(network, "ANXIETY")
    #add_binary_node(network, "FATIGUE")
    #add_binary_node(network, "WHEEZING")
    add_binary_node(network, "COUGHING")
    add_binary_node(network, "SHORTNESS_OF_BREATH")
    #add_binary_node(network, "SWALLOWING_DIFFICULTY")
    add_binary_node(network, "CHEST_PAIN")
    add_binary_node(network, "LUNG_CANCER")

    # Add arcs connecting nodes (motivation commented as BibTeX label)
    #network.addArc("PEER_PRESSURE", "SMOKING") # PeerPressureSmoking
    #network.addArc("PEER_PRESSURE", "ALCOHOL_CONSUMING")
    #network.addArc("ALCOHOL_CONSUMING", "SMOKING")
    network.addArc("SMOKING", "YELLOW_FINGERS") # SmokingYellowFingers
    network.addArc("SMOKING", "COUGHING") # LungCancer
#    network.addArc("SMOKING", "WHEEZING") # LungCancer
    network.addArc("SMOKING", "SHORTNESS_OF_BREATH") # LungCancer
    network.addArc("SMOKING", "LUNG_CANCER") # SmokingLungCancer
    network.addArc("AGE_CATEGORY", "LUNG_CANCER") # AgeLungCancer
    network.addArc("GENDER", "LUNG_CANCER") # GenderLungCancer
#    network.addArc("ALLERGY", "WHEEZING")
#    network.addArc("ALLERGY", "COUGHING")
#    network.addArc("CHRONIC_DISEASE", "FATIGUE")
#    network.addArc("CHRONIC_DISEASE", "SHORTNESS_OF_BREATH")
#    network.addArc("ANXIETY", "FATIGUE")
#    network.addArc("ANXIETY", "SHORTNESS_OF_BREATH")

    # LungCancer
    for symptom in [
        "COUGHING",
        "SHORTNESS_OF_BREATH",
        "CHEST_PAIN",
    #    "SWALLOWING_DIFFICULTY",
    #    "FATIGUE",
    #    "WHEEZING",
    ]:
        network.addArc("LUNG_CANCER", symptom)

# Build the networks
build_network(bn)
build_network(dn)

bn = calculate_cpts(df, bn)

# copy calcualted cpt from bn to dn
for node in bn.names():
    if node in dn.names():
        dn.cpt(node).fillWith(bn.cpt(node))


# Add decision making and utility function to DN
dn.addDecisionNode(gum.LabelizedVariable("RECOMMEND_SCREENING", "RECOMMEND_SCREENING", 2))
dn.addUtilityNode(gum.LabelizedVariable("U", "U", 1))

# which influences screening
dn.addArc("RECOMMEND_SCREENING", "U")
dn.addArc("LUNG_CANCER", "U")

dn.utility("U")[{'RECOMMEND_SCREENING':0,'LUNG_CANCER':0}] = 10
dn.utility("U")[{'RECOMMEND_SCREENING':0,'LUNG_CANCER':1}] = -30
dn.utility("U")[{'RECOMMEND_SCREENING':1,'LUNG_CANCER':0}] = -10
dn.utility("U")[{'RECOMMEND_SCREENING':1,'LUNG_CANCER':1}] = 30

# Perform inference on BN without evidence
ie = gum.LazyPropagation(bn)
ie.makeInference()

# Perform inference on BN with some evidence
evidence = {"SMOKING": "YES", "YELLOW_FINGERS": "YES", "COUGHING": "YES"}
for var, val in evidence.items():
    ie.addEvidence(var, val)
ie.makeInference()

# Perform inference on DN without evidence
ie = gum.ShaferShenoyLIMIDInference(dn)
ie.makeInference()

print(bn.cpt("LUNG_CANCER"))

# Perform inference on DN
ie_dn = gum.ShaferShenoyLIMIDInference(dn)
ie_dn.makeInference()
print(f"Optimal decision: {ie_dn.optimalDecision('RECOMMEND_SCREENING')}")
print(f"Expected utility: {ie_dn.MEU()}")

gnb.showInference(bn, evs=evidence)