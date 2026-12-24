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

## Reproduce the evaluation

Run this from the repository root after installing the dependencies. The command prints the class report and confusion matrix, then exits without starting the interactive prompt.

```bash
python main.py --evaluate
```

The dataset has 5,572 rows. After lowercasing, removing punctuation and normalising whitespace, 5,130 distinct messages remain. The script checks for conflicting labels and keeps one copy of each message before a stratified 80/20 split (seed 42). It fits the TF-IDF vocabulary and term weights on the 4,104 training messages only. The 1,026 test messages use the same combined score and threshold as the app.

### Held-out results

| Actual label | Predicted legitimate | Predicted spam |
| --- | ---: | ---: |
| Legitimate | 899 | 1 |
| Spam | 24 | 102 |

The detector flagged 103 messages, of which 102 were spam (**99.03% precision**). It caught 102 of 126 spam messages (**80.95% recall**). The 24 missed spam messages are the main source of errors.

| Metric | Result |
| --- | ---: |
| Accuracy | 97.56% |
| Spam F1 | 0.8908 |
| ROC AUC | 0.9959 |

These figures describe one split of the bundled dataset with scikit-learn 1.7.2. Similar messages can still differ by a few words. Performance on new inbox traffic may differ, and the displayed score is a heuristic.
