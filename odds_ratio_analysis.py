import pandas as pd
from data_cleaning import work
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, mannwhitneyu, chi2_contingency
from scipy.stats.contingency import odds_ratio
import numpy as np
import statsmodels.api as sm

# first is to set the outcome to 1 or 0
positive_node = work[work["lymph_status"] == 1]
negative_node = work[work["lymph_status"] == 0]
continuous_variable = ["age", "size", "tmb"]

print(positive_node[continuous_variable].describe())
print(negative_node[continuous_variable].describe())
print(pd.crosstab(work["er"], work["lymph_status"]))

# plotting the distribution curve for the numerical variables, including age, tumour size and TMB
for col in continuous_variable:
    plt.figure(figsize=(9,6))
    plt.hist(positive_node[col].dropna(), bins=30, alpha=0.5,
             label="Node positive", density=True)
    plt.hist(negative_node[col].dropna(), bins=30, alpha=0.5,
             label="Node negative", density=True)
    plt.title(col)
    plt.legend()

# we establish that age is a normal distribution, while TMB and tumour size are more skewed distribution
# therefore, age should use T-test, while Tumour zie and TMB should use Mann-Whitney U test

result = ttest_ind(
    positive_node["age"].dropna(),
    negative_node["age"].dropna(),
    equal_var=False
)

print(result.statistic)
print(result.pvalue)

result = mannwhitneyu(
    positive_node["tmb"].dropna(),
    negative_node["tmb"].dropna(),
    alternative="two-sided"
)

print(result.statistic)
print(result.pvalue)

result = mannwhitneyu(
    positive_node["size"].dropna(),
    negative_node["size"].dropna(),
    alternative="two-sided"
)

print(result.statistic)
print(result.pvalue)

# p-value for age and lymph node status is 0.37
# p-value for TMB and lymph node status is 0.16
# p-value for tumour size and lymph node status is 0
# this is unsurprising, as the bigger the tumour, the more likely it will spread to the lymph nodes

# next is to investigate the categorical variables, including ER, PR, HER2 and histological subtype

table = pd.crosstab(work["er"], work["lymph_status"])

result = chi2_contingency(table)

print(result.statistic)
print(result.pvalue)
print(result.expected_freq)
result = odds_ratio(table, kind="sample")
print(result.statistic)
print(result.confidence_interval())


table = pd.crosstab(work["her2"], work["lymph_status"])

result = chi2_contingency(table)

print(result.statistic)
print(result.pvalue)
print(result.expected_freq)
result = odds_ratio(table, kind="sample")
print(result.statistic)
print(result.confidence_interval())

table = pd.crosstab(work["pr"], work["lymph_status"])

result = chi2_contingency(table)

print(result.statistic)
print(result.pvalue)
print(result.expected_freq)
result = odds_ratio(table, kind="sample")
print(result.statistic)
print(result.confidence_interval())

# the p-value for association between er, her2 and pr, and lymph node status are all 0.00, which suggested all are associated with lymph node involvement
# the odds ratio for er, her2 and pr are 71% (58% - 86%), 160% (121% - 211%) and 68% (57% - 82%) respectively

table = pd.crosstab(work["subtype"], work["lymph_status"])

result = chi2_contingency(table)

print(result.statistic)
print(result.pvalue)
print(result.expected_freq)

# the p-value for association between histology subtype and lymph status is 0.00, suggesting there is a statistical significant association here as well



