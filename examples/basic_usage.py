import sys
from pathlib import Path

# Allows running from a source checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.model_selection import train_test_split
from mlimputer import MLimputer
from mlimputer.schemas.parameters import imputer_parameters
from mlimputer.data.data_generator import ImputationDatasetGenerator
from mlimputer.utils.serialization import ModelSerializer
from mlimputer.utils.output import RunOutputManager

import warnings
warnings.filterwarnings("ignore")

print("="*60)
print("MLIMPUTER - BASIC USAGE")
print("="*60)

# ============================================================================
# Generate Dataset
# ----------------------------------------------------------------------------
# Example data only — bring your own real dataset for actual use.
# ============================================================================
generator = ImputationDatasetGenerator(random_state=42)
X, y = generator.quick_multiclass(n_samples=2000, missing_rate=0.15, n_categorical=5)

print(f"\nDataset: {X.shape}")
print(f"Missing values: {X.isnull().sum().sum()} ({X.isnull().sum().sum()/X.size:.1%})")

X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)
X_train = X_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)

# ============================================================================
# Configure Imputation
# ============================================================================
print("\n" + "="*60)
print("IMPUTATION")
print("="*60)

# Extra keys are forwarded to the estimator; misspelled keys raise.
params = imputer_parameters()
params["GBR"]["n_estimators"] = 100
params["GBR"]["learning_rate"] = 0.1

# feature_fill_strategy fills NaN in the other feature columns, never the target.
imputer = MLimputer(
    imput_model="GBR",
    imputer_configs=params,
    feature_fill_strategy="mean",  # "mean" (default) | "median" | "most_frequent"
)

imputer.fit(X_train)

X_train_imputed = imputer.transform(X_train)
X_test_imputed = imputer.transform(X_test)

# ============================================================================
# Results
# ============================================================================
print("\n" + "="*60)
print("IMPUTATION RESULTS")
print("="*60)

print("\nTraining Set:")
print(f"  Missing values: {X_train.isnull().sum().sum():,} → {X_train_imputed.isnull().sum().sum():,}")
print(f"  Imputed: {X_train.isnull().sum().sum() - X_train_imputed.isnull().sum().sum():,} values")

print("\nTest Set:")
print(f"  Missing values: {X_test.isnull().sum().sum():,} → {X_test_imputed.isnull().sum().sum():,}")
print(f"  Imputed: {X_test.isnull().sum().sum() - X_test_imputed.isnull().sum().sum():,} values")

# ============================================================================
# Save Imputer
# ============================================================================
print("\n" + "="*60)
print("SAVE & LOAD")
print("="*60)

# Each run writes to its own mli_outputs/run_<timestamp>/ folder,
# with a .meta.json sidecar next to the saved model.
outputs = RunOutputManager()
imputer_path = outputs.path("fitted_imputer.joblib")

ModelSerializer.save(
    obj=imputer,
    filepath=imputer_path,
    format="joblib",
    metadata={"model": "GBR", "train_shape": X_train.shape},
)
print(f"✓ Imputer saved to '{imputer_path}'")

loaded_imputer, metadata = ModelSerializer.load_with_metadata(imputer_path, format="joblib")
print(f"✓ Imputer loaded successfully (metadata: {metadata})")

new_data = generator.quick_multiclass(n_samples=100, missing_rate=0.2, n_categorical=5)[0]
new_data_imputed = loaded_imputer.transform(new_data)
print(f"✓ New data imputed: {new_data.isnull().sum().sum()} → {new_data_imputed.isnull().sum().sum()} missing")

print("\n" + "="*60)
print("BASIC USAGE COMPLETED")
print("="*60)
