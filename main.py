"""
Main Script — Medical Information Extraction System
====================================================
Course Project: NLP — Information Extraction using POS Tagging & NER
Domain        : Healthcare / Medical
Model         : CRF (Conditional Random Fields) — trained from scratch
ML Library    : sklearn-crfsuite + scikit-learn
POS Tagger    : NLTK Averaged Perceptron Tagger

Run:
    python main.py
"""

import random
from dataset    import build_synthetic_dataset, split_dataset, dataset_stats
from ner_model  import train_crf, evaluate_model, save_model
from ie_pipeline import MedicalIEPipeline
from dataset import load_ncbi_corpus

# ─────────────────────────────────────────────
# DEMO MEDICAL TEXTS
# ─────────────────────────────────────────────

TEST_TEXTS = [
    """A 58-year-old male patient was admitted with acute myocardial infarction.
    He has a history of Type 2 diabetes and hypertension.
    He was prescribed metformin 500mg twice daily and aspirin 100mg.
    The patient underwent coronary angiography and was discharged after 7 days.""",

    """The child, aged 9, presented with symptoms of fever and fatigue.
    Biopsy confirmed Hodgkin lymphoma. Chemotherapy was initiated immediately.
    Follow-up MRI was scheduled after 3 months.""",

    """The patient has a long history of Alzheimer's disease and depression.
    She was started on anticonvulsants for recent seizures.
    Brain MRI showed no new lesions. She was monitored for 6 weeks.""",

    """Tuberculosis was confirmed via sputum culture. The patient received
    a standard 6-month antibiotic regimen. No signs of HIV or hepatitis B
    co-infection were found. Chest X-ray showed improvement after 2 months."""
]


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "█"*60)
    print("  MEDICAL INFORMATION EXTRACTION SYSTEM")
    print("  NLP Course Project — CRF + POS Tagging")
    print("█"*60)

    # ── 1. Load Dataset ───────────────────────
    print("\n[1/4] Building Medical Dataset...")
    #all_sentences = build_synthetic_dataset()
    #train_sents, test_sents = split_dataset(all_sentences, test_ratio=0.2)

    train_sents = load_ncbi_corpus(r"C:\Users\91701\Downloads\NLP INFO EXTRACT\data\NCBItrainset_corpus.txt")
    test_sents  = load_ncbi_corpus(r"C:\Users\91701\Downloads\NLP INFO EXTRACT\data\NCBItestset_corpus.txt")
    print(train_sents[0])
    dataset_stats(train_sents, "Training Set")
    dataset_stats(test_sents,  "Test Set")

    # ── 2. Train CRF Model ───────────────────
    print("[2/4] Training CRF Model from Scratch...")
    print("      Algorithm : L-BFGS")
    print("      Features  : Lexical, POS, Medical Morphology, Context Window")
    crf, X_train, y_train = train_crf(train_sents)

    # ── 3. Evaluate ───────────────────────────
    print("\n[3/4] Evaluating on Test Set...")
    evaluate_model(crf, test_sents)

    # Feature weights insight
    print("\n  Top 10 Positive Feature Weights (B-Disease):")
    try:
        weights = crf.state_features_
        disease_feats = [(v, f) for (f, l), v in weights.items()
                         if 'Disease' in l and v > 0]
        disease_feats.sort(reverse=True)
        for val, feat in disease_feats[:10]:
            print(f"    {feat:<40} {val:+.4f}")
    except Exception:
        pass

    # ── 4. Run IE Pipeline on Demo Texts ──────
    print("\n[4/4] Running Information Extraction Pipeline...\n")
    save_model(crf)

    pipeline = MedicalIEPipeline(crf)

    for i, text in enumerate(TEST_TEXTS, 1):
        print(f"\n{'─'*60}")
        print(f"  DEMO TEXT {i}/{len(TEST_TEXTS)}")
        result = pipeline.extract(text)
        pipeline.display_results(result)

    print("\n[✓] All done! Model saved to model/crf_medical_ner.pkl\n")


if __name__ == '__main__':
    main()
