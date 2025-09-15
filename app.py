from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# -----------------------------
# Load models and encoders once
# -----------------------------
with open("prematch_model.pkl", "rb") as f:
    pre_package = pickle.load(f)

with open("midmatch_model.pkl", "rb") as f:
    mid_package = pickle.load(f)

# -----------------------------
# Home Route
# -----------------------------
@app.route("/")
def home():
    return render_template("home.html")

# -----------------------------
# Pre-Match Route
# -----------------------------
@app.route("/pre_match", methods=["GET", "POST"])
def pre_match():
    pre_winner = None
    pre_error = None
    pre_teams = pre_package["encoders"]["batting_team"].classes_
    pre_venues = pre_package["encoders"]["venue"].classes_
    pre_seasons = pre_package["encoders"]["season"].classes_

    batting_logo = None
    bowling_logo = None

    if request.method == "POST":
        try:
            batting_team = request.form["pre_batting_team"]
            bowling_team = request.form["pre_bowling_team"]

            input_df = pd.DataFrame({
                "batting_team": [batting_team],
                "bowling_team": [bowling_team],
                "venue": [request.form["pre_venue"]],
                "season": [request.form["pre_season"]]
            })

            # Encode features
            for col in ["batting_team", "bowling_team", "venue", "season"]:
                le = pre_package["encoders"][col]
                value = input_df[col][0]
                if value not in le.classes_:
                    raise ValueError(f"Unknown {col}: {value}")
                input_df[col] = le.transform([value])

            # Predict winner
            pred = pre_package["model"].predict(input_df)
            pre_winner = pre_package["target_encoder"].inverse_transform(pred)[0]

            # Dynamic logos
            batting_logo = batting_team.lower().replace(" ", "_") + ".png"
            bowling_logo = bowling_team.lower().replace(" ", "_") + ".png"

        except Exception as e:
            pre_error = str(e)

    return render_template(
        "pre_match.html",
        pre_winner=pre_winner,
        pre_error=pre_error,
        pre_teams=pre_teams,
        pre_venues=pre_venues,
        pre_seasons=pre_seasons,
        batting_logo=batting_logo,
        bowling_logo=bowling_logo
    )

# -----------------------------
# Mid-Match Route
# -----------------------------
@app.route("/mid_match", methods=["GET", "POST"])
def mid_match():
    mid_winner = None
    mid_error = None
    mid_teams = mid_package["encoders"]["batting_team"].classes_
    mid_venues = mid_package["encoders"]["venue"].classes_

    batting_logo = None
    bowling_logo = None

    if request.method == "POST":
        try:
            batting_team = request.form["mid_batting_team"]
            bowling_team = request.form["mid_bowling_team"]

            input_df = pd.DataFrame({
                "batting_team": [batting_team],
                "bowling_team": [bowling_team],
                "venue": [request.form["mid_venue"]],
                "team_runs": [int(request.form["team_runs"])],
                "team_wicket": [int(request.form["team_wicket"])],
                "team_balls": [int(request.form["team_balls"])]
            })

            # Encode features
            for col in ["batting_team", "bowling_team", "venue"]:
                le = mid_package["encoders"][col]
                value = input_df[col][0]
                if value not in le.classes_:
                    raise ValueError(f"Unknown {col}: {value}")
                input_df[col] = le.transform([value])

            # Predict winner
            pred = mid_package["model"].predict(input_df)
            mid_winner = mid_package["target_encoder"].inverse_transform(pred)[0]

            # Dynamic logos
            batting_logo = batting_team.lower().replace(" ", "_") + ".png"
            bowling_logo = bowling_team.lower().replace(" ", "_") + ".png"

        except Exception as e:
            mid_error = str(e)

    return render_template(
        "mid_match.html",
        mid_winner=mid_winner,
        mid_error=mid_error,
        mid_teams=mid_teams,
        mid_venues=mid_venues,
        batting_logo=batting_logo,
        bowling_logo=bowling_logo
    )

# -----------------------------
# Run Flask App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5001)
