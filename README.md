# Fake News Detection

A machine learning project that classifies news articles as **FAKE** or **REAL** using their text content. The project is implemented in a Jupyter Notebook with Python and scikit-learn.

## Project Overview

The notebook uses a **Multinomial Naive Bayes** classifier to learn patterns in the words used in news articles. Text is converted into numerical word-count features with `CountVectorizer`, then used to train and evaluate the classifier.

## Dataset

The notebook loads a file named `news.csv`. The dataset contains **6,335 rows** and the following columns:

| Column | Description |
|---|---|
| `Unnamed: 0` | Index or identifier column in the dataset |
| `title` | News article headline |
| `text` | News article content |
| `label` | Target class: `FAKE` or `REAL` |

All four columns were present for all 6,335 records in the notebook's dataset inspection.

> **Dataset setup:** The notebook currently reads the CSV from a Google Drive path:
> `/content/drive/MyDrive/machine learning add on/supervised/ml project add on/news.csv`
>
> Place `news.csv` in your own environment and update the `pd.read_csv(...)` path in the notebook before running it.

## Technologies and Libraries

- Python
- pandas
- scikit-learn
- Jupyter Notebook / Google Colab

## How It Works

1. **Load the data** using pandas.
2. **Separate features and labels**: the target is `label`; the input features are the remaining columns.
3. **Split the dataset** into training and testing sets using a 75% / 25% split (`random_state=50`).
4. **Convert text into features** using `CountVectorizer`, which creates a word-count representation of the article text.
5. **Train the classifier** using `MultinomialNB`.
6. **Evaluate the model** using accuracy, a confusion matrix, and a classification report.
7. **Predict a news label** for a sample article using the trained model.

The notebook also creates a scikit-learn `Pipeline` containing `CountVectorizer` and `MultinomialNB`, so text vectorization and classification can be performed together.

## Model Performance

The notebook reports the following results on the 1,584-item test set:

| Metric | Result |
|---|---:|
| Accuracy | **89.27%** |
| FAKE precision | 0.92 |
| FAKE recall | 0.86 |
| FAKE F1-score | 0.89 |
| REAL precision | 0.87 |
| REAL recall | 0.93 |
| REAL F1-score | 0.90 |

### Confusion Matrix

The notebook produces this confusion matrix:

| | Predicted FAKE | Predicted REAL |
|---|---:|---:|
| Actual FAKE | 682 | 112 |
| Actual REAL | 58 | 732 |

The model correctly classified 682 FAKE and 732 REAL articles in the test set.

## Installation

Install the required packages:

```bash
pip install pandas scikit-learn jupyter
```

## Run the Project

1. Download or clone this project.
2. Make sure `fake_news.ipynb` and `news.csv` are available.
3. Open the notebook in Jupyter Notebook or Google Colab.
4. Update the CSV file path in the data-loading cell.
5. Run the notebook cells from top to bottom.

## Example Prediction

The notebook includes a sample news article and uses the trained classifier to predict its label. The displayed prediction for that sample is `FAKE`.

To predict another article with the fitted pipeline, use:

```python
article = ["Paste the news article text here"]
prediction = p.predict(article)
print(prediction[0])
```

## Limitations

- The model learns from the dataset and may not correctly classify every article.
- The reported accuracy applies to this particular train/test split; it does not guarantee performance on new or current news.
- The notebook uses word counts and a Naive Bayes model. It does not independently verify claims, sources, or factual accuracy.
- Predictions should be treated as an automated estimate, not proof that an article is fake or real.

## Project Files

```text
.
├── fake_news.ipynb
├── news.csv
└── README.md
```

## Disclaimer

This project is for educational and machine learning practice. It should not be used as the sole basis for deciding whether real-world news is trustworthy.
