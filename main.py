# CSC4025Z Artifical Intelligence
# Assignment 1: Bayesian Networks
# Department of Computer Science, University of Cape Town
# Authors: Unays Bhad (BHDUNA001), Channing Bellamy (BLLCHA013), Raaziq Parkar (PRKRAA002)
# Date: 8 October 2025

import pandas as pd
import pyagrum as gum
import pyagrum.lib.notebook as gnb
from sklearn.utils import resample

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
    df["AGE"], bins=[0, 39, 59, 200], labels=["YOUNG", "MIDDLE", "OLDER"]
)
df["AGE_CATEGORY"] = df["AGE_CATEGORY"].astype(str)

# split postive and negative lung cancer cases
df_positive = df[df['LUNG_CANCER'] == 'YES']
df_negative = df[df['LUNG_CANCER'] == 'NO']

# create additional samples - resample from negative cases [twice as many]
# resample -- from sklearn.utils import resample
df_extra_samples = resample(
    df_negative,
    replace=True,
    n_samples=len(df_positive) * 2, # Any factor - as long as its positive
    random_state=42
)

# Add resampled back to original dataset
df_resampled = pd.concat([df_positive, df_extra_samples])


# Create bayesian network
bn = gum.BayesNet("LungCancerBN")


# Define helper function to add nodes more easily
def add_binary_node(bn, name):
    return bn.add(gum.LabelizedVariable(name, name, ["NO", "YES"]))


# Add all the binary nodes
vn = {}
vn["PEER_PRESSURE"] = add_binary_node(bn, "PEER_PRESSURE")
vn["SMOKING"] = add_binary_node(bn, "SMOKING")
vn["YELLOW_FINGERS"] = add_binary_node(bn, "YELLOW_FINGERS")
vn["ALCOHOL_CONSUMING"] = add_binary_node(bn, "ALCOHOL_CONSUMING")
vn["CHRONIC_DISEASE"] = add_binary_node(bn, "CHRONIC_DISEASE")
vn["ALLERGY"] = add_binary_node(bn, "ALLERGY")
vn["ANXIETY"] = add_binary_node(bn, "ANXIETY")
vn["FATIGUE"] = add_binary_node(bn, "FATIGUE")
vn["WHEEZING"] = add_binary_node(bn, "WHEEZING")
vn["COUGHING"] = add_binary_node(bn, "COUGHING")
vn["SHORTNESS_OF_BREATH"] = add_binary_node(bn, "SHORTNESS_OF_BREATH")
vn["SWALLOWING_DIFFICULTY"] = add_binary_node(bn, "SWALLOWING_DIFFICULTY")
vn["CHEST_PAIN"] = add_binary_node(bn, "CHEST_PAIN")
vn["LUNG_CANCER"] = add_binary_node(bn, "LUNG_CANCER")

# Add age and gender categorical nodes
age_id = bn.add(
    gum.LabelizedVariable("AGE_CATEGORY", "Age category", ["YOUNG", "MIDDLE", "OLDER"])
)
gender_id = bn.add(gum.LabelizedVariable("GENDER", "GENDER", ["M", "F"]))

# Add arcs connecting nodes (motivation in comments)
bn.addArc(
    "PEER_PRESSURE", "SMOKING"
)  # Freedman KS, Nelson NM, Feldman LL. Smoking initiation among young adults in the United States and Canada, 1998-2010: a systematic review. Prev Chronic Dis 2012;9:110037. DOI: http://dx.doi.org/10.5888/pcd9.110037.
bn.addArc(
    "PEER_PRESSURE", "ALCOHOL_CONSUMING"
)  # do we really need a study to prove this? haha
bn.addArc("ALCOHOL_CONSUMING", "SMOKING")  # alcohol use is correlated with smoking
bn.addArc(
    "SMOKING", "YELLOW_FINGERS"
)  # John G, Pasche S, Rothen N, Charmoy A, Delhumeau-Cartier C, Genné D. Tobacco-stained fingers: a clue for smoking-related disease or harmful alcohol use? A case-control study. BMJ Open. 2013 Nov 7;3(11):e003304. doi: 10.1136/bmjopen-2013-003304. PMID: 24202054; PMCID: PMC3822299.
bn.addArc(
    "SMOKING", "COUGHING"
)  # https://www.mayoclinic.org/diseases-conditions/lung-cancer/symptoms-causes/syc-20374620
bn.addArc(
    "SMOKING", "WHEEZING"
)  # https://www.mayoclinic.org/diseases-conditions/lung-cancer/symptoms-causes/syc-20374620
bn.addArc(
    "SMOKING", "SHORTNESS_OF_BREATH"
)  # https://www.mayoclinic.org/diseases-conditions/lung-cancer/symptoms-causes/syc-20374620

bn.addArc(
    "SMOKING", "LUNG_CANCER"
)  # https://www.who.int/news-room/fact-sheets/detail/lung-cancer
bn.addArc(
    "AGE_CATEGORY", "LUNG_CANCER"
)  # https://www.cancer.org/health-care-professionals/american-cancer-society-prevention-early-detection-guidelines/lung-cancer-screening-guidelines.html
bn.addArc(
    "GENDER", "LUNG_CANCER"
)  # Fidler-Benaoudia MM, Torre LA, Bray F, Ferlay J, Jemal A. Lung cancer incidence in young women vs. young men: A systematic analysis in 40 countries. Int J Cancer. 2020 Aug 1;147(3):811-819. doi: 10.1002/ijc.32809. Epub 2020 Feb 5. PMID: 32020598.

bn.addArc(
    "ALLERGY", "WHEEZING"
)  # allergic respiratory disease causes wheezing; including this prevents wrongly attributing this symptom exclusively to lung cancer
bn.addArc(
    "ALLERGY", "COUGHING"
)  # allergic respiratory disease causes coughing; including this prevents wrongly attributing this symptom exclusively to lung cancer
bn.addArc("CHRONIC_DISEASE", "FATIGUE")  # comorbid chronic disease can cause fatigue
bn.addArc(
    "CHRONIC_DISEASE", "SHORTNESS_OF_BREATH"
)  # comorbid chronic disease can cause shortness of breath
bn.addArc(
    "ANXIETY", "FATIGUE"
)  # obviously... and it also can amplify existing fatigue too
bn.addArc("ANXIETY", "SHORTNESS_OF_BREATH")  # ever been REALLY anxious before? yep...

# lung cancer has A LOT of symptoms
# https://www.mayoclinic.org/diseases-conditions/lung-cancer/symptoms-causes/syc-20374620
for s in [
    "COUGHING",
    "SHORTNESS_OF_BREATH",
    "CHEST_PAIN",
    "SWALLOWING_DIFFICULTY",
    "FATIGUE",
    "WHEEZING",
]:
    bn.addArc("LUNG_CANCER", s)

# Show bn (requires jupyter)
bn

# Create a learner using the dataframe and bayesian network
learner = gum.BNLearner(df_resampled, bn)
# Use smoothing prior to avoid errors with missing sets (1.0 is laplace)
learner.useSmoothingPrior(1.0)
# Learn parameters only (the structure is unchanged, we only learn and generate the conditional probability tables)
learned_bn = learner.learnParameters(bn.dag())

# Perform inference without evidence
ie = gum.LazyPropagation(learned_bn)
ie.makeInference()

# Perform inference with some evidence
evidence = {"SMOKING": "YES", "YELLOW_FINGERS": "YES", "COUGHING": "YES"}
for var, val in evidence.items():
    ie.addEvidence(var, val)
ie.makeInference()

# Show some results from previous inference
posterior = ie.posterior(learned_bn.idFromName("LUNG_CANCER"))
print("P(LUNG_CANCER=no) = ", posterior[0])
print("P(LUNG_CANCER=yes) = ", posterior[1])

# Show inference graphically (requires jupyter)
gnb.showInference(learned_bn)
