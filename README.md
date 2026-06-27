# AI Data Analytics Portal

This is a Flask web app for running machine learning, deep learning, NLP transformer tools, and Apriori association rule mining from one dashboard.

## Features

- Machine Learning prediction with a Random Forest classifier
- Deep Learning prediction with a TensorFlow/Keras ANN model
- Question answering from a paragraph/context
- Text generation from a prompt
- Named entity recognition from text
- Apriori association rule mining from transaction CSV files
- CSV upload support through the web interface

## Project Structure

```text
amlproject/
|-- app.py
|-- requirements.txt
|-- README.md
|-- models/
|   |-- ml_models.py
|   |-- dl_models.py
|   |-- qa_model.py
|   |-- text_generation.py
|   |-- ner_model.py
|   `-- apriori_model.py
|-- templates/
|   |-- index.html
|   |-- ml.html
|   |-- dl.html
|   |-- transformer.html
|   `-- result.html
|-- static/
|   `-- style.css
`-- uploads/
```

## Requirements

- Python 3.10 or newer
- pip
- Virtual environment recommended

Python packages are listed in `requirements.txt`.

## Installation

Open PowerShell in the project folder:

```powershell
cd "C:\Users\Ansir Sandha\Documents\NeuroNLP Studio\amlproject"
```

Create a virtual environment:

```powershell
python -m venv venv
```

Activate the virtual environment:

```powershell
.\venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run the App

Start the Flask server:

```powershell
python app.py
```

Open this URL in your browser:

```text
http://127.0.0.1:5000/
```

## Dataset Notes

Datasets are stored in the `uploads/` folder. These CSV files are local project datasets, not automatically downloaded by TensorFlow.

Useful examples:

- `Cancer_Data.csv`: cancer diagnosis dataset for the ML module
- `Loan Eligibility Prediction.csv`: loan approval prediction dataset
- `healthcare_dataset.csv`: healthcare records dataset
- `CelebAAttrs.csv`: face attribute dataset
- `market_basket_data.csv`: transaction dataset for Apriori
- `test_transactions.csv`: small Apriori test dataset
- `test_dl_sample.csv`: small deep learning test dataset

## Module Guide

### Machine Learning

The ML module reads a CSV file, preprocesses missing/text values, trains a Random Forest classifier, and shows accuracy.

If a `diagnosis` column exists, it is used as the target column. Otherwise, the last column is used as the target.

### Deep Learning

The DL module reads a CSV file and trains a small ANN model using TensorFlow/Keras.

The last column is treated as the target column. All previous columns are treated as input features.

### Transformer Tools

The transformer page includes:

- Question answering
- Text generation
- Named entity recognition
- Apriori association rules

Some transformer models may need internet access the first time they are downloaded. After download, they can be loaded from the local cache.

## Apriori CSV Format

Each row should represent one transaction.

Example:

```csv
Milk,Bread,Butter
Milk,Bread
Bread,Butter
Milk,Butter
```

## Important Notes

- Uploaded files are saved inside `uploads/`.
- This project is made for learning and local development.
- Do not use `debug=True` in production.
- TensorFlow is used for model training, not for downloading these CSV datasets.
