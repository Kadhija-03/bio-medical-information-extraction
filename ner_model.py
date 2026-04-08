"""
Medical NER Model using Conditional Random Fields (CRF)
Trained from scratch using sklearn-crfsuite
Dataset: NCBI Disease Corpus (BIO tagging format)
"""

import nltk
import sklearn_crfsuite
from sklearn_crfsuite import metrics
from sklearn.model_selection import cross_val_score
import pickle
import os

nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)


# ─────────────────────────────────────────────
# 1. FEATURE EXTRACTION (Heart of CRF)
# ─────────────────────────────────────────────

def word_features(sent, i):
    """
    Extract rich linguistic features for each token.
    CRF learns weights for these features — this is the ML training.
    """
    word = sent[i][0]
    pos  = sent[i][1]

    features = {
        # --- Lexical features ---
        'bias': 1.0,
        'word.lower()': word.lower(),
        'word[-3:]': word[-3:],          # suffix (e.g., '-itis', '-emia')
        'word[-2:]': word[-2:],
        'word[:3]': word[:3],            # prefix
        'word.isupper()': word.isupper(),
        'word.istitle()': word.istitle(),
        'word.isdigit()': word.isdigit(),
        'word.length': len(word),
        'has_hyphen': '-' in word,
        'has_digit': any(c.isdigit() for c in word),

        # --- POS tag (from NLTK POS tagger) ---
        'pos': pos,
        'pos[:2]': pos[:2],              # coarse POS (NN, VB, JJ ...)

        # --- Medical morphology ---
        'suffix_itis':  word.lower().endswith('itis'),    # inflammation
        'suffix_emia':  word.lower().endswith('emia'),    # blood condition
        'suffix_oma':   word.lower().endswith('oma'),     # tumor
        'suffix_osis':  word.lower().endswith('osis'),    # disease process
        'suffix_pathy': word.lower().endswith('pathy'),   # disease
        'suffix_algia': word.lower().endswith('algia'),   # pain
        'suffix_ectomy':word.lower().endswith('ectomy'),  # surgical removal
        'suffix_ology': word.lower().endswith('ology'),   # study of
        'suffix_mg':    word.lower().endswith('mg'),      # dosage
    }

    # --- Previous token features ---
    if i > 0:
        prev_word = sent[i-1][0]
        prev_pos  = sent[i-1][1]
        features.update({
            '-1:word.lower()': prev_word.lower(),
            '-1:word.istitle()': prev_word.istitle(),
            '-1:pos': prev_pos,
            '-1:pos[:2]': prev_pos[:2],
        })
    else:
        features['BOS'] = True   # Beginning of sentence

    # --- Next token features ---
    if i < len(sent) - 1:
        next_word = sent[i+1][0]
        next_pos  = sent[i+1][1]
        features.update({
            '+1:word.lower()': next_word.lower(),
            '+1:word.istitle()': next_word.istitle(),
            '+1:pos': next_pos,
            '+1:pos[:2]': next_pos[:2],
        })
    else:
        features['EOS'] = True   # End of sentence

    # --- Window of 2 features ---
    if i > 1:
        features['-2:word.lower()'] = sent[i-2][0].lower()
        features['-2:pos']          = sent[i-2][1]
    if i < len(sent) - 2:
        features['+2:word.lower()'] = sent[i+2][0].lower()
        features['+2:pos']          = sent[i+2][1]

    return features


def sentence_to_features(sent):
    return [word_features(sent, i) for i in range(len(sent))]

def sentence_to_labels(sent):
    return [label for _, _, label in sent]

def sentence_to_tokens(sent):
    return [token for token, _, _ in sent]


# ─────────────────────────────────────────────
# 2. POS TAGGING (NLTK)
# ─────────────────────────────────────────────

def pos_tag_sentence(tokens):
    """Apply NLTK POS tagger to a list of tokens."""
    return nltk.pos_tag(tokens)


# ─────────────────────────────────────────────
# 3. CRF MODEL TRAINING
# ─────────────────────────────────────────────

def train_crf(train_sents):
    """
    Train a CRF model from scratch.
    
    CRF is a discriminative sequence labeling model that:
    - Learns feature weights using L-BFGS optimization
    - Models P(label_sequence | feature_sequence)
    - Uses L1 + L2 regularization to prevent overfitting
    """
    X_train = [sentence_to_features(s) for s in train_sents]
    y_train = [sentence_to_labels(s) for s in train_sents]

    crf = sklearn_crfsuite.CRF(
        algorithm='lbfgs',          # Limited-memory BFGS optimizer
        c1=0.1,                     # L1 regularization
        c2=0.1,                     # L2 regularization
        max_iterations=50,
        all_possible_transitions=True
    )

    print("[*] Training CRF model...")
    crf.fit(X_train, y_train)
    print("[+] Training complete!")
    return crf, X_train, y_train


# ─────────────────────────────────────────────
# 4. EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(crf, test_sents):
    """Evaluate using precision, recall, F1 per entity class."""
    X_test = [sentence_to_features(s) for s in test_sents]
    y_test = [sentence_to_labels(s) for s in test_sents]

    y_pred = crf.predict(X_test)

    labels = list(crf.classes_)
    if 'O' in labels:
        labels.remove('O')   # Exclude non-entity label from report
    if not labels:
        print("⚠️ No entity labels found. Check dataset parsing.")
        return
    print("\n" + "="*60)
    print("           MODEL EVALUATION REPORT")
    print("="*60)
    print(metrics.flat_classification_report(
        y_test, y_pred, labels=labels, digits=4
    ))

    # Overall F1
    f1 = metrics.flat_f1_score(y_test, y_pred, average='weighted', labels=labels)
    print(f"  Weighted F1 Score: {f1:.4f}")
    print("="*60)
    return y_pred, y_test


# ─────────────────────────────────────────────
# 5. SAVE / LOAD MODEL
# ─────────────────────────────────────────────

def save_model(crf, path='model/crf_medical_ner.pkl'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(crf, f)
    print(f"[+] Model saved to {path}")

def load_model(path='model/crf_medical_ner.pkl'):
    with open(path, 'rb') as f:
        return pickle.load(f)
