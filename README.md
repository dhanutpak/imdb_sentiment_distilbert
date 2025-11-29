# imdb_sentiment_distilbert
Sentiment analysis on IMDb movie reviews using DistilBERT and the Hugging Face Trainer API
# IMDb Sentiment Analysis with DistilBERT

This project fine-tunes a pre-trained DistilBERT model for sentiment classification on the IMDb movie review dataset. The model takes a review as input and predicts whether the sentiment is positive or negative.

The implementation is based on a CSV version of the dataset (`IMDB Dataset of 50K Movie Reviews`), and uses the Hugging Face `transformers` library together with the Trainer API.

---

## 1. Techniques and Tools

- Language: Python  
- Libraries: `transformers`, `torch`, `pandas`, `scikit-learn`, `numpy`  
- Model: `distilbert-base-uncased`  
- Methods:
  - Transformer-based text classification
  - Tokenisation with `DistilBertTokenizerFast`
  - Fine-tuning a pre-trained model using the `Trainer` API
  - Evaluation with accuracy, precision, recall, and F1-score

---

## 2. Repository Structure

- `train_imdb_distilbert.py`  
  - Loads the IMDb review dataset from a CSV file  
  - Maps `"positive"` / `"negative"` sentiments to numeric labels (1 / 0)  
  - Splits the data into training and validation sets  
  - Tokenises text using DistilBERT’s tokenizer  
  - Fine-tunes `distilbert-base-uncased` for binary sentiment classification  
  - Evaluates the model on the validation set  
  - Saves the fine-tuned model and tokenizer

The dataset itself is not included in this repository. On Kaggle, it corresponds to:

- **IMDB Dataset of 50K Movie Reviews** (by lakshmi25npathi)

---

## 3. How to Run

1. Prepare the CSV file and place it next to the script (or adjust the path in `CSV_PATH` inside `train_imdb_distilbert.py`):

   ```text
   IMDB_Dataset.csv
