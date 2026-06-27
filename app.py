from flask import Flask, render_template, request
import os
import pandas as pd
from models.ml_models import run_ml
from models.dl_models import run_dl
from models.qa_model import answer_question
from models.text_generation import generate_text
from models.ner_model import run_ner
from models.apriori_model import run_apriori

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ml", methods=["GET", "POST"])
def ml():
    result = None

    if request.method == "POST":
        file = request.files["file"]

        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)

        result = run_ml(path)

    return render_template("ml.html", result=result)

@app.route("/dl", methods=["GET", "POST"])
def dl():
    result = None

    if request.method == "POST":
        file = request.files["file"]

        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)

        result = run_dl(path)

    return render_template("dl.html", result=result)

@app.route("/transformer")
def transformer():
    return render_template("transformer.html")

@app.route("/qa", methods=["POST"])
def qa():

    context = request.form["context"]
    question = request.form["question"]

    result = answer_question(context, question)

    return render_template("result.html",
                           title="Question Answering",
                           result=result)

@app.route("/generate", methods=["POST"])
def generate():

    text = request.form["text"]

    result = generate_text(text)

    return render_template("result.html",
                           title="Generated Text",
                           result=result)

@app.route("/ner", methods=["POST"])
def ner():

    text = request.form["text"]

    result = run_ner(text)

    return render_template("result.html",
                           title="NER Result",
                           result=result)

@app.route("/apriori", methods=["POST"])
def apriori():

    file = request.files["file"]

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    result = run_apriori(path)

    return render_template("result.html",
                           title="Association Rules",
                           result=result)

if __name__ == "__main__":
    app.run(debug=True)


