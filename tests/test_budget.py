import re
import unittest

from app import app
from recommender import df, recommend_phone

PREFERENCES = dict(
    is5g=1, battery=5000, fast_charging=67, ram=8, storage=128,
    refresh_rate=120, rear_camera=50, front_camera=16, screen_size=6.6,
    processor="snapdragon", os="android",
)


class BudgetRecommendationTests(unittest.TestCase):
    def test_budget_is_a_hard_ceiling(self):
        for budget in (5000, 10000, 15000, 20000, 30000):
            with self.subTest(budget=budget):
                phones = recommend_phone(price=budget, **PREFERENCES)
                eligible_count = int(((df["price"] <= budget) & (df["os"] == "android") & (df["5G_or_not"] == 1)).sum())
                self.assertEqual(len(phones), min(5, eligible_count))
                self.assertTrue((phones["price"] <= budget).all())

    def test_inclusive_cap_and_fewer_than_five(self):
        budget = int(df.loc[(df["os"] == "android") & (df["5G_or_not"] == 1), "price"].min())
        phones = recommend_phone(price=budget, **PREFERENCES)
        self.assertGreater(len(phones), 0)
        self.assertLess(len(phones), 5)
        self.assertTrue((phones["price"] == budget).all())

    def test_no_eligible_phones(self):
        phones = recommend_phone(price=int(df["price"].min()) - 1, **PREFERENCES)
        self.assertTrue(phones.empty)
        self.assertIn("price", phones.columns)

    def test_invalid_budget(self):
        for budget in (0, -1, float("inf"), float("nan")):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                recommend_phone(price=budget, **PREFERENCES)


class BudgetWebTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_home(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"No phones found", response.data)

    def test_recommend_route_stays_under_budget(self):
        response = self.client.post("/recommend", data={**PREFERENCES, "price": 10000})
        self.assertEqual(response.status_code, 200)
        prices = re.findall(r'<span class="price">\s*₹(\d+)', response.get_data(as_text=True))
        self.assertEqual(len(prices), 3)
        self.assertTrue(all(int(price) <= 10000 for price in prices))

    def test_no_results_are_explained(self):
        response = self.client.post("/recommend", data={**PREFERENCES, "price": 1})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"No phones found", response.data)
        self.assertNotIn(b'Recommended Smartphones', response.data)

    def test_invalid_budget_shows_readable_error(self):
        for price in ("", "abc", "0", "-5", None):
            data = PREFERENCES.copy()
            if price is not None:
                data["price"] = price
            with self.subTest(price=price):
                response = self.client.post("/recommend", data=data)
                self.assertEqual(response.status_code, 400)
                self.assertIn(b"Enter a positive whole-number budget", response.data)


if __name__ == "__main__":
    unittest.main()
