Climate Intelligence Hub – Rainfall Prediction System

PROJECT DESCRIPTION

This project predicts rainfall using machine learning and provides a web interface using Streamlit.

It includes:

A Jupyter Notebook for training models

Cleaned dataset

Saved joblib models and assets

Streamlit application for prediction and visualization

STEP 1: RUN THE JUPYTER NOTEBOOK FIRST

Open the .ipynb file using:

Jupyter Notebook, OR

Google Colab (recommended)

Run all cells in order.

In Colab:
Runtime → Run All

In Jupyter:
Cell → Run All

After completion, the notebook will generate:

cleaned_lac_data.csv

streamlit_assets folder

streamlit_assets.zip

Download streamlit_assets.zip.

Extract the ZIP file.

STEP 2: CHECK IF STREAMLIT IS INSTALLED

Open Command Prompt or Terminal and run:

streamlit --version

If a version number appears, Streamlit is installed.

If not installed, run:

pip install streamlit

If using Anaconda:

conda install -c conda-forge streamlit

After installation, check again:

streamlit --version

STEP 3: SET UP FOLDER STRUCTURE

All files must be placed in one main folder.

Create a folder named:

Climate_Intelligence_Hub

Inside it, arrange files like this:

Climate_Intelligence_Hub
|
|-- app.py
|-- cleaned_lac_data.csv
|
|-- streamlit_assets
| |
| |-- models
| | |-- logistic_regression.joblib
| | |-- random_forest.joblib
| | |-- xgboost.joblib
| | |-- scaler.joblib
| | |-- label_encoder.joblib
| | |-- feature_names.json
| |
| |-- plots
| |
| |-- model_metrics.json
|
|-- README.txt

IMPORTANT:

Do not rename any files.

Do not change folder names.

app.py and cleaned_lac_data.csv must be in main folder.

streamlit_assets must be in same folder as app.py.

STEP 4: RUN THE STREAMLIT APPLICATION

Open Command Prompt or Terminal.

Go to project folder:

cd Climate_Intelligence_Hub

Run the app:

streamlit run app.py

The app will open in your browser at:

http://localhost:8501

If it does not open automatically, copy the link from terminal and paste it in browser.

USING THE APPLICATION

The application contains:

Analytics Tab

Shows climate trends

Displays graphs and charts

Predict Rain Tab

Enter weather values

Select model

Get rainfall prediction

Model Comparison Tab

Shows accuracy

Compares all models

COMMON ERRORS AND SOLUTIONS

Streamlit Not Found

Error:
No module named 'streamlit'

Solution:
pip install streamlit

File Not Found Error

Error:
FileNotFoundError: streamlit_assets

Solution:

Check folder structure

Make sure streamlit_assets exists

Do not rename folders

Models Not Loading

Solution:

Re-run notebook

Re-download assets

Re-extract ZIP file

Replace old files

Port Already in Use

Solution:

streamlit run app.py --server.port 8502

RE-TRAINING MODELS (OPTIONAL)

If you want to train models again:

Open the notebook

Run all cells

Download new assets

Replace old streamlit_assets folder

PROJECT WORKFLOW

Dataset
→ Data Cleaning
→ EDA
→ Feature Engineering
→ Model Training
→ Evaluation
→ Saving Models
→ Streamlit App
→ Prediction

FINAL CHECKLIST

Before running, make sure:

Python is installed

Libraries are installed

Streamlit is installed

Notebook is executed

Assets are downloaded

Folder structure is correct

app.py exists

If all are correct, the application will run successfully