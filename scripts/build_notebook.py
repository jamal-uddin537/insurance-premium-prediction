"""Build and execute the EDA notebook with a kernel from this environment."""
from pathlib import Path
import sys

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    notebook = nbf.v4.new_notebook()
    markdown, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook.cells = [
        markdown("# Insurance Premium Categories — EDA\n\n**Synthetic demonstration data, not observed insurance records.**\n\nThis executed notebook describes the quality audit and training partition. The held-out test set is not used for exploratory feature choices. See `data/DATA_CARD.md` for the generator, reviewed public sources and licensing."),
        code("from pathlib import Path\nimport sys, json\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nROOT = Path.cwd() if (Path.cwd() / 'premium').exists() else Path.cwd().parent\nsys.path.insert(0, str(ROOT))\nfrom premium.data import load_clean, DATA_PATH, TARGET\nfrom premium.features import FeatureEngineer\nraw = pd.read_csv(DATA_PATH)\nclean = load_clean()\nsplit = json.loads((ROOT / 'reports/split_indices.json').read_text())\ntrain = clean.iloc[split['train']].copy()\nprint({'raw_rows': len(raw), 'duplicate_rows': int(raw.duplicated().sum()), 'training_rows': len(train), 'test_rows': len(split['test'])})"),
        markdown("## Missing values and duplicates\n\nThe generator intentionally adds 2% missing values to weight, income and city and repeats 30 records. We remove duplicates before splitting. Imputation is fitted inside model training folds, not here."),
        code("display(train.head())\ndisplay(train.isna().sum().rename('training_missing'))\ndisplay(train.describe(include='all').T)"),
        markdown("## Class balance\n\nThese labels are fixed bands of an invented noisy score. Macro-F1 weights the three categories equally rather than letting the largest class dominate selection."),
        code("display(train[TARGET].value_counts().to_frame('count'))\nsns.countplot(data=train, x=TARGET, order=['Low','Medium','High'], color='#147d92')\nplt.title('Synthetic training class counts')\nplt.show()"),
        markdown("## Numeric distributions and outliers\n\nIQR outliers are flags, not automatic deletion instructions. The synthetic income distribution is right-skewed by design. We retain valid extremes and use no test-derived clipping thresholds."),
        code("features = FeatureEngineer().fit_transform(train)\nfig, axes = plt.subplots(1,3,figsize=(12,3))\nfor ax, column in zip(axes, ['age','bmi','income_lpa']):\n    sns.histplot(features[column], ax=ax, bins=30)\nplt.tight_layout()\nplt.show()\naudit = json.loads((ROOT / 'reports/data_audit.json').read_text())\ndisplay(pd.Series(audit['iqr_outlier_counts'], name='training_IQR_flags'))"),
        code("sns.heatmap(features[['age','bmi','income_lpa']].corr(), annot=True, vmin=-1, vmax=1, cmap='vlag')\nplt.title('Synthetic training correlations')\nplt.show()"),
        markdown("## Shared engineered features\n\nFixed age bins, BMI interactions and explicit demo city groups are defined once in `premium/features.py`. No official city-tier or underwriting validity is claimed."),
        code("display(features.head())\ndisplay(pd.crosstab(features['lifestyle_risk'], train[TARGET], normalize='index'))"),
        markdown("## Evaluation outputs (read after model selection)\n\nAll four candidates were compared using training-only CV. Only the selected candidate was evaluated on the held-out test set, alongside a most-frequent-class baseline. The saved model remains fitted on the training partition so its test results remain independently reproducible."),
        code("comparison = pd.read_csv(ROOT / 'reports/model_comparison.csv')\ndisplay(comparison)\nmetadata = json.loads((ROOT / 'artifacts/metadata.json').read_text())\nprint('Selected:', metadata['estimator'])\ndisplay(pd.Series(metadata['test_metrics'], name='held_out_synthetic_test'))"),
        markdown("## Interpretation and limitations\n\nThese results measure recovery of an invented data-generating process, not performance on real premium decisions. Subgroup metrics are descriptive diagnostics only. Correlated socioeconomic proxies, unmeasured protected attributes, unrealistic joint distributions and uncalibrated probabilities prevent real-world fairness or validity claims. The next substantive improvement is a properly licensed observed dataset with explicit consent, well-defined targets and external validation."),
    ]
    notebook.metadata.kernelspec = {"display_name": "Insurance project Python", "language": "python", "name": "insurance-premium"}
    output = ROOT / "notebooks" / "01_eda.ipynb"
    output.parent.mkdir(parents=True, exist_ok=True)
    NotebookClient(notebook, timeout=180, kernel_name="insurance-premium", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.write(notebook, output)
    print(f"Executed {sum(cell.cell_type == 'code' for cell in notebook.cells)} notebook code cells.")


if __name__ == "__main__":
    main()
