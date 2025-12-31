from flask import Flask, render_template, request
from gnn_model import build_graph, encode_user, recommend
from datetime import datetime

app = Flask(__name__)
G = build_graph()

@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = None

    if request.method == "POST":
        name = request.form["name"]
        dob = request.form["dob"]
        hobbies = request.form.getlist("hobbies")

        age = datetime.now().year - int(dob.split("-")[0])
        user_features = encode_user(age, hobbies)

        recommendations = recommend(G, user_features)

    return render_template("index.html", recommendations=recommendations)

if __name__ == "__main__":
    app.run(debug=True)
