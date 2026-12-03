import pandas as pd

# Basic investigation of the characteristics of the dataset

raw = pd.read_csv(
    "brca_metabric_clinical_data.tsv",
    sep="\t"
)

raw = raw.drop_duplicates()

# standard cleaning of the column names for further analysis
raw.columns = raw.columns.str.lower().str.strip().str.replace(" ", "_")

audit = pd.DataFrame({
    "dtype" : raw.dtypes,
    "missing_n" : raw.isna().sum(),
    "unique_n" : raw.nunique(dropna=True)
})

print(audit)
print(raw.shape)

# in here, we understand that there are 2509 rows, while there are 2509 unique patient_id, therefore no need for analysis on duplication of patient_id
# we also know that there are 8 different subtype of breast cancer in the dataset, which may be useful later on
# ER, PR and HER2 status looks well documented as well, and the data looks good only about 20% (500/2500) of data is missing in these catogories
# lymph_nodes_examined_positive will be an important column to further investigate, other interesting columns to investigate including neoplasm_histologic_grade, 3-gene_classifier_subtype, tmb_(nonsynonymous), tumour_size and tumour_stage

# further cleaning the data

columns = [
    "patient_id",
    "age_at_diagnosis",
    "cancer_type_detailed",
    "er_status",
    "her2_status",
    "pr_status",
    "lymph_nodes_examined_positive",
    "nottingham_prognostic_index",
    "overall_survival_(months)",
    "overall_survival_status",
    "tmb_(nonsynonymous)",
    "tumor_size",
    "tumor_stage"
]

work = raw[columns].copy()

columns_name = {
    "patient_id":"id",
    "age_at_diagnosis":"age",
    "cancer_type_detailed":"subtype",
    "er_status":"er",
    "her2_status":"her2",
    "pr_status":"pr",
    "lymph_nodes_examined_positive":"lymph",
    "nottingham_prognostic_index":"npi",
    "overall_survival_(months)":"os",
    "overall_survival_status":"os_status",
    "tmb_(nonsynonymous)":"tmb",
    "tumor_size":"size",
    "tumor_stage":"stage"
}

work.columns = work.columns.map(columns_name)
work = work.dropna(subset="lymph")

# set new column to define if there are any lymph node involvement
print(work["lymph"].value_counts())

lymph_status = []

for value in work["lymph"]:
    if value > 0:
        lymph_status.append(1)
    else:
        lymph_status.append(0)

work["lymph_status"] = lymph_status

# also need to clean other texts before turning certain columns into boolean
def clean_text(x):
    if isinstance(x, str):
        return x.lower().strip().replace(" ","_")
    else:
        return x

work = work.map(clean_text)

# clean the positive and negative in er, pr and her2 columns
positive = ["positive"]
negative = ["negative"]

def change_boolean(*cols):
    for col in cols:
        unknown = ~work[col].isin(positive+negative)
        work[col] = work[col].isin(positive).astype("boolean")
        work.loc[unknown, col] = pd.NA

change_boolean("er", "pr", "her2")

#clean the text in subtype and create dummy columns
print(work["subtype"].value_counts())

other =["breast_invasive_mixed_mucinous_carcinoma", "breast", "breast_angiosarcoma", "metaplastic_breast_cancer"]
work.loc[work["subtype"].isin(other), "subtype"] = "other"

work = pd.get_dummies(work, columns=["subtype"], dtype=int)

