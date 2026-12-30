/**
 * Beginner-friendly statistical glossary explanations with expandable advanced detail.
 */

export const EDA_GLOSSARY = {
  correlation: {
    term: "Correlation",
    summary:
      "Measures how strongly two numerical columns move together (from -1 to +1). It does not prove cause and effect.",
    details:
      "Pearson r measures linear relationships, while Spearman ρ measures monotonic rank relationships. Strong correlation between features and a target does not guarantee high model accuracy.",
  },
  skewness: {
    term: "Skewness",
    summary:
      "Describes whether a numerical distribution has a long tail to the right (positive) or left (negative).",
    details:
      "Values near 0 indicate rough symmetry. Strong skew (|skewness| ≥ 1.0) pulls the mean away from the median and can make symmetric Z-score outlier rules overly sensitive.",
  },
  standard_deviation: {
    term: "Standard Deviation",
    summary: "Shows how spread out values are around the average (mean).",
    details:
      "OpenAutoML uses the sample standard deviation (N - 1 denominator, ddof=1). A value of 0 means every observation is identical (constant column).",
  },
  cardinality: {
    term: "Cardinality",
    summary: "The number of unique values in a column.",
    details:
      "High-cardinality categorical columns (such as IDs, postal codes, or free text) can create very wide feature matrices if one-hot encoded without care.",
  },
  outliers: {
    term: "Outliers",
    summary:
      "Observations far outside the bulk of the data. They may be data-entry errors or legitimate rare events.",
    details:
      "IQR fences use quartiles (Q1 - k·IQR, Q3 + k·IQR) and Z-scores measure distance from the mean in standard deviations. Neither method proves a record is wrong.",
  },
  class_imbalance: {
    term: "Class Imbalance",
    summary:
      "Occurs when one target category appears much more frequently than another.",
    details:
      "When imbalance is severe (for example, ≥ 3:1), plain accuracy can be misleading; stratified splits and precision/recall/F1 metrics help evaluate models more reliably.",
  },
};
