# AudiencePulse — Emotion Detection and Audience Analytics

## Project Overview

AudiencePulse is a machine learning and Natural Language Processing (NLP) project designed to identify emotions in English text and analyse audience reactions to public social media posts.

The project compares two emotion classification approaches:

- Bag of Words with Logistic Regression.
- Averaged GloVe Word Embeddings with a Multilayer Perceptron (MLP).

The best-performing model is integrated into two interactive Streamlit applications.

## Emotion Classes

The system classifies English text into six emotion categories:

- Sadness
- Joy
- Love
- Anger
- Fear
- Surprise

## Applications

### 1. Emotion Detection

A text classification application that allows users to enter English text and predict its emotion using the trained machine learning model.

### 2. AudiencePulse Dashboard

An interactive analytics dashboard that analyses public replies to Bluesky posts.

The dashboard provides:

- Public post analysis.
- English-language reply filtering.
- Dominant emotion identification.
- Interactive emotion distribution charts.
- Comparison between multiple posts.
- Analysis history using SQLite.
- PDF report generation.
- CSV result export.
- Model performance and evaluation visualisations.

## Dataset

The project uses the `dair-ai/emotion` dataset available on Hugging Face.

Dataset source:
https://huggingface.co/datasets/dair-ai/emotion

The original split contains 20,000 English text samples.

After data cleaning and quality verification, 19,897 samples were retained.

| Dataset Split | Original Samples | Final Samples |
|---------------|-----------------:|--------------:|
| Training | 16,000 | 15,923 |
| Validation | 2,000 | 1,988 |
| Testing | 2,000 | 1,986 |
| Total | 20,000 | 19,897 |

Data preparation included:

- Exploratory Data Analysis.
- Missing-value verification.
- Duplicate removal.
- Conflicting-label detection.
- Data leakage prevention.
- Text preprocessing.
- Class distribution analysis.

## Model Evaluation

Both models were evaluated using the same cleaned test dataset containing 1,986 samples.

| Model | Accuracy | Macro F1-score |
|-------|---------:|---------------:|
| Bag of Words + Logistic Regression | 89.12% | 83.29% |
| Averaged GloVe + MLP | 60.47% | 50.34% |

Bag of Words with Logistic Regression achieved the best performance and was selected for both applications.

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- PyTorch
- Pandas
- NumPy
- GloVe Word Embeddings
- Plotly
- Matplotlib
- Joblib
- SQLite
- ReportLab
- Bluesky Public API

## Installation

### Prerequisites

Ensure that Python and Git are installed on your computer.

Python 3.13 was used in the original development environment. For model compatibility, using the same Python and Scikit-learn versions as the training environment is recommended.

An internet connection is required for Bluesky post analysis.

### Step 1: Clone the Repository

Open a terminal and run:

```bash
git clone https://github.com/tabark-28/AudiencePulse.git
```

Navigate to the project directory:

```bash
cd AudiencePulse
```

Alternatively, download the project by selecting Code > Download ZIP on GitHub, then extract the downloaded archive.

### Step 2: Install Dependencies

Run the following command from the project directory:

```bash
python -m pip install -r requirements_audiencepulse.txt
```

### Step 3: Verify the Trained Model

Ensure the following trained model file is available:

```text
results/bow_lr/bow_logistic_regression.joblib
```

This file is required by both applications.

Retraining is not required to run the applications when the trained model is available.

## Running the Applications

### Application 1: Emotion Detection

Run the following command:

```bash
python -m streamlit run src/emotion_app.py --server.port 8501
```

Open the application in your browser:

http://localhost:8501

Enter an English sentence and select the prediction button to display the detected emotion.

### Application 2: AudiencePulse Dashboard

Run the following command:

```bash
python -m streamlit run src/audiencepulse_dashboard.py --server.port 8502
```

Open the dashboard in your browser:

http://localhost:8502

Copy the URL of a public Bluesky post, paste it into the dashboard, and start the analysis.

No Bluesky API key is required for public post analysis.

Both applications can run simultaneously by using separate terminal windows.

To stop either application, press Ctrl+C in its terminal.

## Project Structure

```text
AudiencePulse/
|
|-- src/
|   |-- emotion_app.py
|   |-- audiencepulse_dashboard.py
|   |-- text_preprocessing.py
|   |-- run_preprocessing.py
|   |-- clean_dataset.py
|   |-- bow_logistic_regression.py
|   |-- averaged_word_embeddings.py
|   |-- glove_mlp.py
|   |-- evaluate_models.py
|   |-- check_glove.py
|   |-- diagnose_glove.py
|
|-- assets/
|   |-- audiencepulse/
|
|-- results/
|   |-- bow_lr/
|   |-- glove_mlp/
|   |-- averaged_embeddings/
|   |-- final_evaluation/
|   |-- preprocessing/
|   |-- cleaning/
|
|-- eda_results/
|-- .streamlit/
|-- download_dataset.py
|-- eda.py
|-- requirements_audiencepulse.txt
|-- .gitignore
|-- README.md
```

## Dataset and GloVe Availability

The original dataset and large GloVe embedding files are excluded from the repository to avoid unnecessary storage usage and potential data redistribution restrictions.

To download the original dataset, install the required dataset library:

```bash
python -m pip install datasets
```

Then run:

```bash
python download_dataset.py
```

GloVe embeddings can be downloaded separately from the official Stanford website:

https://nlp.stanford.edu/projects/glove/

The project uses the following pretrained embedding file:

```text
glove.twitter.27B.100d.txt
```

GloVe embeddings and the original dataset are required for reproducing the training experiments, but they are not required to run the two applications with the saved Logistic Regression model.

## System Limitations

- The system supports English text only.
- The classifier supports six emotion categories and does not include a neutral class.
- Sarcasm, negation, ambiguous language and mixed emotions may result in incorrect predictions.
- The reported model accuracy is based on the original tweet test dataset, not an independently labelled Bluesky dataset.
- Bluesky analysis results represent the retrieved and analysed replies rather than the entire audience.
- The number of available replies may be affected by platform restrictions and API availability.

## Collaboration

Contributors should create a separate branch before making changes.

```bash
git checkout -b feature-name
```

After completing the changes:

```bash
git add .
git commit -m "Describe changes"
git push -u origin feature-name
```

Create a Pull Request on GitHub to propose merging the changes into the main branch.

## Project Objective

This project demonstrates the implementation, evaluation and practical deployment of machine learning techniques for multiclass emotion classification and social media audience analytics.
