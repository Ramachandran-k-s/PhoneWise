import re
import unittest

from app import app
from recommender import df, recommend_phone
from test_budget import PREFERENCES


class StrictRecommendationTests(unittest.TestCase):
    def test_iphone_budget_no_match(self):
        results = recommend_phone(price=20000, **{**PREFERENCES, "os": "ios"})
        self.assertTrue(results.empty)

    def test_android_5g_10000_has_only_three_eligible_phones(self):
        results = recommend_phone(price=10000, **PREFERENCES)
        self.assertEqual(len(results), 3)
        self.assertTrue((results["price"] <= 10000).all())
        self.assertTrue((results["os"] == "android").all())
        self.assertTrue((results["5G_or_not"] == 1).all())

    def test_all_os_and_5g_combinations(self):
        for os in ("android", "ios", "other"):
            for is5g in (0, 1):
                for budget in (10000, 30000, 100000):
                    with self.subTest(os=os, is5g=is5g, budget=budget):
                        eligible = df.loc[(df["price"] <= budget) & (df["os"] == os) & (df["5G_or_not"] == is5g)]
                        results = recommend_phone(price=budget, **{**PREFERENCES, "os": os, "is5g": is5g})
                        self.assertEqual(len(results), min(5, len(eligible)))
                        self.assertTrue((results["os"] == os).all())
                        self.assertTrue((results["5G_or_not"] == is5g).all())
                        self.assertTrue((results["price"] <= budget).all())

    def test_invalid_os_and_5g(self):
        for extra in ({"os": "unknown"}, {"is5g": 2}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                recommend_phone(price=30000, **{**PREFERENCES, **extra})


class StrictWebTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_no_ios_matches_explained(self):
        response = self.client.post("/recommend", data={**PREFERENCES, "price": 20000, "os": "ios"})
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("No phones found", html)
        self.assertIn("Change your budget", html)
        self.assertNotIn("Recommended Smartphones", html)
        self.assertRegex(html, r'<option value="ios"\s+selected>')

    def test_matches_show_os_and_5g(self):
        response = self.client.post("/recommend", data={**PREFERENCES, "price": 10000})
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(re.findall(r'<span class="price">', html)), 3)
        self.assertEqual(html.count("OS: Android"), 3)
        self.assertEqual(html.count("5G: Yes"), 3)

    def test_non_5g_only(self):
        response = self.client.post("/recommend", data={**PREFERENCES, "price": 10000, "is5g": 0})
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(html.count("5G: No"), 5)
        self.assertNotIn("5G: Yes", html)
        self.assertRegex(html, r'<option value="0"\s+selected>')

    def test_invalid_filter_readable(self):
        for changes in ({"os": "unknown"}, {"is5g": "2"}, {"is5g": ""}):
            with self.subTest(changes=changes):
                response = self.client.post("/recommend", data={**PREFERENCES, "price": 10000, **changes})
                self.assertEqual(response.status_code, 400)
                self.assertIn(b"Choose a valid operating system and 5G option", response.data)


if __name__ == "__main__":
    unittest.main()
