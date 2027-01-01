import unittest

import numpy as np
import pandas as pd

from recommender import df, knn, os_encoder, processor_encoder, scaler, weights, recommend_phone
from test_budget import PREFERENCES


class CatalogRegressionTests(unittest.TestCase):
    def test_verified_catalog_corrections(self):
        for catalog in (pd.read_csv("smartphones.csv"), df):
            blackview = catalog.loc[catalog["model"] == "Blackview BV5200 Pro"]
            self.assertEqual(len(blackview), 1)
            self.assertEqual(int(blackview.iloc[0]["5G_or_not"]), 0)
            iqoo = catalog.loc[catalog["model"] == "Vivo iQOO U3x"]
            self.assertEqual(len(iqoo), 1)
            self.assertEqual(int(iqoo.iloc[0]["5G_or_not"]), 1)

    def test_catalog_and_fitted_model_are_aligned(self):
        features = df[list(scaler.feature_names_in_)].copy()
        features["processor_brand"] = processor_encoder.transform(features["processor_brand"])
        features["os"] = os_encoder.transform(features["os"])
        np.testing.assert_allclose(knn._fit_X, scaler.transform(features) * weights, rtol=1e-9, atol=1e-9)

    def test_corrected_4g_phone_is_not_suggested_for_5g(self):
        results = recommend_phone(price=10000, **PREFERENCES)
        self.assertNotIn("Blackview BV5200 Pro", results["model"].tolist())
        self.assertEqual(set(results["model"]), {"Vivo iQOO U3x", "Honor Play 30", "Realme Q2i"})


if __name__ == "__main__":
    unittest.main()
