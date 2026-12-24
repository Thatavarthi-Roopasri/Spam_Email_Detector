# Spam Email Detector

Paste a message into a Flask web form or run the classifier from a terminal. It labels the message as **spam** or **ham** (legitimate) using both text patterns and a Random Forest model.

**Python · Flask · scikit-learn · pandas · NumPy**

## How a message gets classified

1. [`main.py`](main.py) cleans the text and uses TF-IDF to represent sequences of one to three words. It combines those values with features from the original message.
2. A Random Forest with 200 trees estimates the probability of spam. A separate rule score considers cues such as urgency, prizes, links and repeated punctuation.
3. The final score is `0.8 × model probability + 0.2 × rule score`. A score greater than `0.5` produces the spam label. Treat the displayed percentage as a heuristic score.

## Run locally

Use Python 3.11 or 3.12. Run the commands from the repository root so the program can find [`spam.csv`](spam.csv).

```bash
git clone https://github.com/Thatavarthi-Roopasri/Spam_Email_Detector.git
cd Spam_Email_Detector
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python app.py
```

Open [localhost:5000](http://localhost:5000). The [Flask app](app.py) trains the model at startup, so the first page may take a moment to become available. For a terminal session instead, run `python main.py` and type `exit` to finish.

## Try two examples

- “Can we move today's project meeting to 3 pm?”
- “Congratulations! You won a free prize. Claim your reward now!!!”

Compare the labels, then remove the urgency and punctuation from the second example. The result shows how the classifier responds to changes in wording.

## Evaluation limits

The current training script fits TF-IDF before the stratified 80/20 split. That lets the held-out messages influence the vocabulary and term weights. For a clean evaluation, split the raw messages first, fit the vectorizer on the training set alone, and transform the test set with that fitted vectorizer. Measure precision, recall and false positives on the final combined classifier.
