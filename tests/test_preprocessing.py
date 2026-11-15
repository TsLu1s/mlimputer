import numpy as np
import pandas as pd
import pytest

from mlimputer.preprocessing.encoders import AutoLabelEncoder
from mlimputer.preprocessing.imputers import AutoSimpleImputer


class TestAutoLabelEncoder:
    @pytest.fixture
    def cat_df(self):
        return pd.DataFrame(
            {
                "color": ["red", "blue", "green", "red", "blue"],
                "size": ["S", "M", "L", "M", "S"],
                "value": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )

    def test_fit_identifies_categorical_columns(self, cat_df):
        enc = AutoLabelEncoder()
        enc.fit(cat_df)
        cat_cols = enc.get_categorical_columns()
        assert set(cat_cols) == {"color", "size"}

    def test_transform_encodes_categorical(self, cat_df):
        enc = AutoLabelEncoder()
        enc.fit(cat_df)
        transformed = enc.transform(cat_df)
        assert transformed["color"].dtype in [np.int64, np.int32, int, np.intp]
        assert transformed["size"].dtype in [np.int64, np.int32, int, np.intp]
        # Numeric column untouched
        assert transformed["value"].dtype == np.float64

    def test_transform_preserves_shape(self, cat_df):
        enc = AutoLabelEncoder()
        enc.fit(cat_df)
        transformed = enc.transform(cat_df)
        assert transformed.shape == cat_df.shape

    def test_inverse_transform(self, cat_df):
        enc = AutoLabelEncoder()
        enc.fit(cat_df)
        transformed = enc.transform(cat_df)
        restored = enc.inverse_transform(transformed)
        assert list(restored["color"]) == list(cat_df["color"])

    def test_unknown_values_handled(self, cat_df):
        enc = AutoLabelEncoder()
        enc.fit(cat_df)
        new_df = cat_df.copy()
        new_df.loc[0, "color"] = "purple"  # unseen value
        transformed = enc.transform(new_df)
        # Should not raise
        assert not transformed.empty

    def test_unseen_values_emit_warning(self, cat_df, caplog):
        # Unseen categories must be reported so feature drift is visible.
        import logging

        enc = AutoLabelEncoder()
        enc.fit(cat_df)
        new_df = cat_df.copy()
        new_df.loc[0, "color"] = "purple"
        with caplog.at_level(logging.WARNING):
            enc.transform(new_df)
        msg = " ".join(rec.message for rec in caplog.records)
        assert "color" in msg
        assert "Unknown" in msg or "outside" in msg.lower()

    def test_nan_handled(self, cat_df):
        enc = AutoLabelEncoder()
        enc.fit(cat_df)
        new_df = cat_df.copy()
        new_df.loc[0, "color"] = np.nan
        transformed = enc.transform(new_df)
        assert not transformed.empty

    def test_not_fitted_raises(self):
        enc = AutoLabelEncoder()
        with pytest.raises(ValueError, match="not been fitted"):
            enc.transform(pd.DataFrame({"a": ["x"]}))

    def test_no_categorical_columns(self):
        enc = AutoLabelEncoder()
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
        enc.fit(df)
        assert enc.get_categorical_columns() == []
        transformed = enc.transform(df)
        pd.testing.assert_frame_equal(transformed, df)

    def test_get_encoder_info(self, cat_df):
        enc = AutoLabelEncoder()
        enc.fit(cat_df)
        info = enc.get_encoder_info()
        assert "color" in info
        assert "n_classes" in info["color"]
        assert "unknown_index" in info["color"]

    def test_fit_transform(self, cat_df):
        enc = AutoLabelEncoder()
        result = enc.fit_transform(cat_df)
        assert result["color"].dtype in [np.int64, np.int32, int, np.intp]


class TestAutoSimpleImputer:
    @pytest.fixture
    def df_with_nan(self):
        return pd.DataFrame(
            {
                "a": [1.0, np.nan, 3.0, 4.0],
                "b": [np.nan, 2.0, 3.0, 4.0],
                "c": [1.0, 2.0, 3.0, 4.0],
            }
        )

    def test_fit_transform_fills_nans(self, df_with_nan):
        imp = AutoSimpleImputer(strategy="mean")
        imp.fit(df_with_nan)
        result = imp.transform(df_with_nan)
        assert result.isna().sum().sum() == 0

    def test_mean_strategy(self, df_with_nan):
        imp = AutoSimpleImputer(strategy="mean")
        imp.fit(df_with_nan)
        result = imp.transform(df_with_nan)
        # col 'a' mean of [1,3,4] = 2.666...
        assert abs(result.loc[1, "a"] - (1 + 3 + 4) / 3) < 1e-10

    def test_median_strategy(self, df_with_nan):
        imp = AutoSimpleImputer(strategy="median")
        imp.fit(df_with_nan)
        result = imp.transform(df_with_nan)
        assert result.isna().sum().sum() == 0

    def test_not_fitted_raises(self):
        imp = AutoSimpleImputer()
        with pytest.raises(ValueError, match="not been fitted"):
            imp.transform(pd.DataFrame({"a": [1, 2]}))

    def test_no_numeric_columns(self):
        imp = AutoSimpleImputer()
        df = pd.DataFrame({"cat": ["a", "b", "c"]})
        imp.fit(df)
        result = imp.transform(df)
        pd.testing.assert_frame_equal(result, df)

    def test_inverse_transform_returns_same(self, df_with_nan):
        imp = AutoSimpleImputer()
        imp.fit(df_with_nan)
        result = imp.inverse_transform(df_with_nan)
        pd.testing.assert_frame_equal(result, df_with_nan)
