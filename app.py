import math

from flask import Flask, render_template, request
from recommender import VALID_OS, recommend_phone

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def recommend():
    try:
        budget = int(request.form.get("price", ""))
        if budget <= 0 or not math.isfinite(budget):
            raise ValueError
    except (ValueError, OverflowError):
        return render_template(
            "index.html",
            budget_error="Enter a positive whole-number budget."
        ), 400

    selected_os = request.form.get("os", "").strip().lower()
    selected_5g = request.form.get("is5g", "")
    if selected_os not in VALID_OS or selected_5g not in ("0", "1"):
        return render_template(
            "index.html",
            budget=budget,
            filter_error="Choose a valid operating system and 5G option."
        ), 400
    selected_5g = int(selected_5g)

    phones = recommend_phone(
        price=budget,
        is5g=selected_5g,
        battery=int(request.form["battery"]),
        fast_charging=int(request.form["fast_charging"]),
        ram=int(request.form["ram"]),
        storage=int(request.form["storage"]),
        refresh_rate=int(request.form["refresh_rate"]),
        rear_camera=int(request.form["rear_camera"]),
        front_camera=int(request.form["front_camera"]),
        screen_size=float(request.form["screen_size"]),
        processor=request.form["processor"],
        os=selected_os
    )

    phones = phones.to_dict(orient="records")

    return render_template(
        "index.html",
        phones=phones,
        budget=budget,
        selected_os=selected_os,
        selected_5g=selected_5g
    )


if __name__ == "__main__":
    app.run(debug=True)