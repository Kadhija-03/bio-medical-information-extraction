"""
Dataset Loader for NCBI Disease Corpus
Format: BIO (Beginning, Inside, Outside) tagging
Source: https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/

BIO Tag Scheme:
  B-Disease  → Beginning of a disease entity
  I-Disease  → Inside (continuation) of a disease entity
  O          → Outside (not an entity)

This module also includes a synthetic fallback dataset
so the project runs without downloading external files.
"""

import os
import nltk
import random

nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)


# ─────────────────────────────────────────────
# 1. NCBI CORPUS READER (.tsv / CoNLL format)
# ─────────────────────────────────────────────

import nltk

def load_ncbi_corpus(filepath):
    documents = {}
    annotations = {}

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            # --- TEXT LINES ---
            if '|t|' in line or '|a|' in line:
                parts = line.split('|')
                doc_id = parts[0]
                text = parts[2]

                if doc_id not in documents:
                    documents[doc_id] = text
                else:
                    documents[doc_id] += " " + text

            # --- ANNOTATION LINES ---
            else:
                parts = line.split('\t')

                if len(parts) < 5:
                    continue

                doc_id = parts[0]
                start = int(parts[1])
                end = int(parts[2])
                entity_text = parts[3]
                label = parts[4]

                if doc_id not in annotations:
                    annotations[doc_id] = []

                annotations[doc_id].append((start, end, entity_text, label))

    # ─────────────────────────────
    # CONVERT TO BIO FORMAT
    # ─────────────────────────────
    sentences = []

    for doc_id, text in documents.items():
        tokens = nltk.word_tokenize(text)
        pos_tags = nltk.pos_tag(tokens)

        labels = ['O'] * len(tokens)

        if doc_id in annotations:
            for start, end, entity_text, label in annotations[doc_id]:
                entity_tokens = nltk.word_tokenize(entity_text)

                for i in range(len(tokens) - len(entity_tokens) + 1):
                    if tokens[i:i+len(entity_tokens)] == entity_tokens:
                        labels[i] = 'B-Disease'
                        for j in range(1, len(entity_tokens)):
                            labels[i+j] = 'I-Disease'

        sentence = [(tok, pos, lbl)
                    for (tok, pos), lbl in zip(pos_tags, labels)]

        sentences.append(sentence)

    return sentences

# ─────────────────────────────────────────────
# 2. SYNTHETIC MEDICAL DATASET (Fallback)
# ─────────────────────────────────────────────

RAW_MEDICAL_SENTENCES = [
    # (text, {span_start_word: (length, entity_type)})
    # Format: list of (token, BIO-label)
    [("Patients", "O"), ("with", "O"), ("breast", "B-Disease"), ("cancer", "I-Disease"), ("were", "O"), ("enrolled", "O")],
    [("The", "O"), ("study", "O"), ("focused", "O"), ("on", "O"), ("Type", "B-Disease"), ("2", "I-Disease"), ("diabetes", "I-Disease")],
    [("Alzheimer", "B-Disease"), ("'s", "I-Disease"), ("disease", "I-Disease"), ("affects", "O"), ("memory", "O")],
    [("He", "O"), ("was", "O"), ("diagnosed", "O"), ("with", "O"), ("hypertension", "B-Disease"), ("and", "O"), ("obesity", "B-Disease")],
    [("Coronary", "B-Disease"), ("artery", "I-Disease"), ("disease", "I-Disease"), ("is", "O"), ("a", "O"), ("leading", "O"), ("cause", "O"), ("of", "O"), ("death", "O")],
    [("The", "O"), ("patient", "O"), ("presented", "O"), ("with", "O"), ("acute", "B-Disease"), ("myocardial", "I-Disease"), ("infarction", "I-Disease")],
    [("Parkinson", "B-Disease"), ("'s", "I-Disease"), ("disease", "I-Disease"), ("leads", "O"), ("to", "O"), ("tremors", "B-Disease")],
    [("Metformin", "O"), ("is", "O"), ("prescribed", "O"), ("for", "O"), ("diabetes", "B-Disease"), ("mellitus", "I-Disease")],
    [("Chronic", "B-Disease"), ("kidney", "I-Disease"), ("disease", "I-Disease"), ("requires", "O"), ("dialysis", "O")],
    [("Children", "O"), ("with", "O"), ("leukemia", "B-Disease"), ("received", "O"), ("chemotherapy", "O")],
    [("Rheumatoid", "B-Disease"), ("arthritis", "I-Disease"), ("is", "O"), ("an", "O"), ("autoimmune", "O"), ("condition", "O")],
    [("The", "O"), ("patient", "O"), ("had", "O"), ("a", "O"), ("stroke", "B-Disease"), ("last", "O"), ("year", "O")],
    [("Asthma", "B-Disease"), ("and", "O"), ("COPD", "B-Disease"), ("are", "O"), ("respiratory", "O"), ("diseases", "O")],
    [("HIV", "B-Disease"), ("/", "O"), ("AIDS", "B-Disease"), ("is", "O"), ("managed", "O"), ("with", "O"), ("antiretrovirals", "O")],
    [("Tuberculosis", "B-Disease"), ("is", "O"), ("caused", "O"), ("by", "O"), ("Mycobacterium", "O"), ("tuberculosis", "O")],
    [("The", "O"), ("biopsy", "O"), ("confirmed", "O"), ("pancreatic", "B-Disease"), ("cancer", "I-Disease")],
    [("Depression", "B-Disease"), ("and", "O"), ("anxiety", "B-Disease"), ("are", "O"), ("common", "O"), ("mental", "O"), ("disorders", "O")],
    [("Epilepsy", "B-Disease"), ("is", "O"), ("treated", "O"), ("with", "O"), ("anticonvulsants", "O")],
    [("Multiple", "B-Disease"), ("sclerosis", "I-Disease"), ("damages", "O"), ("the", "O"), ("myelin", "O"), ("sheath", "O")],
    [("The", "O"), ("child", "O"), ("was", "O"), ("born", "O"), ("with", "O"), ("Down", "B-Disease"), ("syndrome", "I-Disease")],
    [("Lupus", "B-Disease"), ("erythematosus", "I-Disease"), ("affects", "O"), ("multiple", "O"), ("organs", "O")],
    [("Anemia", "B-Disease"), ("was", "O"), ("detected", "O"), ("in", "O"), ("the", "O"), ("blood", "O"), ("test", "O")],
    [("Ovarian", "B-Disease"), ("cancer", "I-Disease"), ("was", "O"), ("staged", "O"), ("as", "O"), ("Stage", "O"), ("III", "O")],
    [("Celiac", "B-Disease"), ("disease", "I-Disease"), ("requires", "O"), ("a", "O"), ("gluten-free", "O"), ("diet", "O")],
    [("The", "O"), ("patient", "O"), ("showed", "O"), ("signs", "O"), ("of", "O"), ("sepsis", "B-Disease")],
    [("Pneumonia", "B-Disease"), ("was", "O"), ("treated", "O"), ("with", "O"), ("antibiotics", "O")],
    [("Bipolar", "B-Disease"), ("disorder", "I-Disease"), ("requires", "O"), ("mood", "O"), ("stabilizers", "O")],
    [("Hepatitis", "B-Disease"), ("B", "I-Disease"), ("is", "O"), ("preventable", "O"), ("by", "O"), ("vaccination", "O")],
    [("The", "O"), ("patient", "O"), ("suffered", "O"), ("from", "O"), ("chronic", "B-Disease"), ("pain", "I-Disease"), ("syndrome", "I-Disease")],
    [("Colorectal", "B-Disease"), ("cancer", "I-Disease"), ("screening", "O"), ("is", "O"), ("recommended", "O"), ("after", "O"), ("50", "O")],
    [("No", "O"), ("disease", "O"), ("was", "O"), ("found", "O"), ("in", "O"), ("the", "O"), ("scan", "O")],
    [("The", "O"), ("MRI", "O"), ("was", "O"), ("normal", "O"), ("with", "O"), ("no", "O"), ("abnormalities", "O")],
    [("Blood", "O"), ("pressure", "O"), ("was", "O"), ("within", "O"), ("normal", "O"), ("limits", "O")],
    [("The", "O"), ("patient", "O"), ("was", "O"), ("discharged", "O"), ("in", "O"), ("stable", "O"), ("condition", "O")],
    [("Follow", "O"), ("-", "O"), ("up", "O"), ("appointment", "O"), ("was", "O"), ("scheduled", "O")],
]


def build_synthetic_dataset():
    """
    Convert raw sentences into (token, pos_tag, bio_label) format.
    Applies NLTK POS tagging to each sentence.
    """
    dataset = []
    for sent in RAW_MEDICAL_SENTENCES:
        tokens   = [t for t, _ in sent]
        labels   = [l for _, l in sent]
        pos_tags = nltk.pos_tag(tokens)
        tagged   = [(tok, pos, lbl)
                    for (tok, pos), lbl in zip(pos_tags, labels)]
        dataset.append(tagged)

    # Augment by duplicating with slight shuffling (simple augmentation)
    augmented = dataset.copy()
    for _ in range(3):
        sample = random.sample(dataset, len(dataset))
        augmented.extend(sample)

    random.shuffle(augmented)
    return augmented


# ─────────────────────────────────────────────
# 3. TRAIN/TEST SPLIT
# ─────────────────────────────────────────────

def split_dataset(sentences, test_ratio=0.2, seed=42):
    random.seed(seed)
    data = sentences[:]
    random.shuffle(data)
    split = int(len(data) * (1 - test_ratio))
    return data[:split], data[split:]


# ─────────────────────────────────────────────
# 4. DATASET STATISTICS
# ─────────────────────────────────────────────

def dataset_stats(sentences, name="Dataset"):
    total_tokens   = sum(len(s) for s in sentences)
    entity_tokens  = sum(1 for s in sentences for _, _, l in s if l != 'O')
    entity_sents   = sum(1 for s in sentences if any(l != 'O' for _, _, l in s))

    label_counts = {}
    for s in sentences:
        for _, _, l in s:
            label_counts[l] = label_counts.get(l, 0) + 1

    print(f"\n{'─'*45}")
    print(f"  {name} Statistics")
    print(f"{'─'*45}")
    print(f"  Sentences       : {len(sentences)}")
    print(f"  Total Tokens    : {total_tokens}")
    print(f"  Entity Tokens   : {entity_tokens}")
    print(f"  Sentences w/ NE : {entity_sents}")
    print(f"  Label Distribution:")
    for lbl, cnt in sorted(label_counts.items()):
        print(f"    {lbl:<15} {cnt}")
    print(f"{'─'*45}\n")
