"""
Medical Information Extraction Pipeline
Combines:
  1. Tokenization
  2. POS Tagging (NLTK)
  3. NER (CRF — trained from scratch)
  4. Relation/Attribute Extraction (rule-based post-processing)
"""

import re
import nltk
from ner_model import sentence_to_features, pos_tag_sentence

nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)


# ─────────────────────────────────────────────
# MEDICAL VOCABULARY DICTIONARIES
# ─────────────────────────────────────────────

DRUG_KEYWORDS = {
    'metformin', 'insulin', 'aspirin', 'ibuprofen', 'paracetamol',
    'amoxicillin', 'lisinopril', 'atorvastatin', 'omeprazole',
    'warfarin', 'heparin', 'morphine', 'codeine', 'prednisone',
     'antibiotics', 'antivirals', 'antiretrovirals',
    'anticonvulsants', 'statins', 'beta-blockers', 'diuretics',
    'salbutamol', 'remdesivir', 'hydroxychloroquine'
}

SYMPTOM_KEYWORDS = {
    'fever', 'pain', 'cough', 'fatigue', 'nausea', 'vomiting',
    'headache', 'dizziness', 'shortness', 'breathlessness',
    'tremors', 'seizures', 'swelling', 'rash', 'bleeding',
    'inflammation', 'infection', 'weakness', 'numbness'
}

PROCEDURE_KEYWORDS = {
    'surgery', 'biopsy', 'dialysis', 'chemotherapy', 'radiation',
    'mri', 'ct', 'scan', 'x-ray', 'ultrasound', 'ecg', 'eeg',
    'transplant', 'vaccination', 'screening', 'endoscopy'
}

KNOWN_DISEASES = {
    'diabetes', 'hypertension', 'asthma', 'covid', 'tuberculosis',
    'cancer', 'migraine', 'arthritis', 'hiv', 'hepatitis'
}

DOSAGE_PATTERN = re.compile(
    r'\b(\d+(?:\.\d+)?)\s*(mg|mcg|ml|g|units?|iu|mmol)\b', re.IGNORECASE
)

DURATION_PATTERN = re.compile(
    r'\b(\d+)\s*(day|week|month|year)s?\b', re.IGNORECASE
)

AGE_PATTERN = re.compile(
    r'\b(\d{1,3})[- ]?(year|yr|y)?[- ]?old\b|\bage[d]?\s+(\d+)\b', re.IGNORECASE
)

def split_entities(entity):
    separators = [' and ', ' or ']
    for sep in separators:
        if sep in entity:
            return [e.strip() for e in entity.split(sep)]
    return [entity]
# ─────────────────────────────────────────────
# CORE EXTRACTION PIPELINE
# ─────────────────────────────────────────────

class MedicalIEPipeline:
    """
    End-to-end Information Extraction Pipeline for medical text.
    """

    def __init__(self, crf_model):
        self.crf = crf_model

    # ── Step 1: Tokenize ─────────────────────
    def tokenize(self, text):
        sentences = nltk.sent_tokenize(text)
        tokenized = [nltk.word_tokenize(s) for s in sentences]
        return sentences, tokenized

    # ── Step 2: POS Tag ──────────────────────
    def pos_tag(self, tokenized_sents):
        return [pos_tag_sentence(tokens) for tokens in tokenized_sents]

    # ── Step 3: NER via CRF ──────────────────
    def predict_ner(self, pos_tagged_sents):
        """
        Build feature vectors and run CRF prediction.
        Returns list of [(token, pos, predicted_label), ...]
        """
        results = []
        for sent in pos_tagged_sents:
            # Build (token, pos, dummy_label) for feature extraction
            sent_with_dummy = [(tok, pos, 'O') for tok, pos in sent]
            features = sentence_to_features(sent_with_dummy)
            labels   = self.crf.predict_single(features)
            tagged   = [(tok, pos, lbl)
                        for (tok, pos), lbl in zip(sent, labels)]
            results.append(tagged)
        return results

    # ── Step 4: Reconstruct Entity Spans ─────
    def extract_entities(self, ner_results):
        """
        Convert BIO tags → entity spans.
        Returns list of {'text': ..., 'type': ..., 'tokens': [...]}
        """
        entities = []
        for sent in ner_results:
            current_entity = []
            current_type   = None

            for token, pos, label in sent:
                if label.startswith('B-'):
                    if current_entity:
                        entities.append({
                            'text': ' '.join(current_entity),
                            'type': current_type,
                            'tokens': current_entity[:]
                        })
                    current_entity = [token]
                    current_type   = label[2:]   # strip 'B-'

                elif label.startswith('I-') and current_entity:
                    current_entity.append(token)

                else:  # 'O'
                    if current_entity:
                        entities.append({
                            'text': ' '.join(current_entity),
                            'type': current_type,
                            'tokens': current_entity[:]
                        })
                        current_entity = []
                        current_type   = None

            if current_entity:
                entities.append({
                    'text': ' '.join(current_entity),
                    'type': current_type,
                    'tokens': current_entity[:]
                })

        return entities

    # ── Step 5: Attribute Extraction ─────────
    def extract_attributes(self, text):
        """
        Rule-based extraction of medical attributes:
        drugs, symptoms, procedures, dosages, durations, patient age.
        """
        text_lower = text.lower()
        tokens     = set(nltk.word_tokenize(text_lower))

        drugs      = [d for d in DRUG_KEYWORDS      if d in text_lower]
        symptoms   = [s for s in SYMPTOM_KEYWORDS   if s in text_lower]
        procedures = [p for p in PROCEDURE_KEYWORDS if p in text_lower]
        diseases = []
        for word in tokens:
            if word in KNOWN_DISEASES:
                diseases.append(word)
        dosages    = [(m.group(1), m.group(2)) for m in DOSAGE_PATTERN.finditer(text)]
        durations  = [(m.group(1), m.group(2)) for m in DURATION_PATTERN.finditer(text)]
        ages       = [m.group(1) or m.group(3) for m in AGE_PATTERN.finditer(text) if m.group(1) or m.group(3)]

        ages = []
        for num in re.findall(r'\b\d{1,3}\b', text):
            if 0 < int(num) < 120:
                ages.append(num)
        return {
            'diseases_fallback': list(set(diseases)), 
            'drugs':      list(set(drugs)),
            'symptoms':   list(set(symptoms)),
            'procedures': list(set(procedures)),
            'dosages':    dosages,
            'durations':  durations,
            'patient_ages': ages
        }

    # ── Main Pipeline Entry Point ─────────────
    def extract(self, text):
        """
        Full pipeline: text → structured medical information.
        """
        raw_sents, tokenized = self.tokenize(text)
        pos_tagged           = self.pos_tag(tokenized)
        ner_results          = self.predict_ner(pos_tagged)
        entities             = self.extract_entities(ner_results)
        attributes           = self.extract_attributes(text)
        # 🔥 MERGE DISEASES HERE (IMPORTANT)

        crf_diseases = [e['text'] for e in entities if e['type'] == 'Disease']
        fallback_diseases = attributes.get('diseases_fallback', [])

        merged_diseases = list(set(crf_diseases + fallback_diseases))

        # Store final diseases
        attributes['final_diseases'] = merged_diseases

        return {
            'input_text':    text,
            'sentences':     raw_sents,
            'pos_tags':      pos_tagged,
            'ner_results':   ner_results,
            'entities':      entities,
            'attributes':    attributes
        }

    # ── Pretty Print Results ──────────────────
    def display_results(self, result):
        print("\n" + "═"*60)
        print("   MEDICAL INFORMATION EXTRACTION RESULTS")
        print("═"*60)

        print(f"\n📄 Input Text:\n   {result['input_text']}\n")

        print("─"*60)
        print("🏷️  POS Tags:")
        for i, sent in enumerate(result['pos_tags']):
            print(f"   Sentence {i+1}:")
            for token, pos in sent:
                print(f"     {token:<20} → {pos}")

        print("\n─"*60)
        print("🔬 Diseases (CRF + Rule-based):")

        seen = set()

        # 🔹 CRF-based entities
        for e in result['entities']:
            if e['type'] == 'Disease':
                split_ents = split_entities(e['text'])
                for ent in split_ents:
                    if ent not in seen:
                        print(f"   → {ent}")
                        seen.add(ent)

        # 🔹 Rule-based fallback diseases
        fallback_diseases = result['attributes'].get('diseases_fallback', [])
        for d in fallback_diseases:
            if d not in seen:
                print(f"   → {d}")
                seen.add(d)

        if not seen:
            print("   None found")

        print("\n─"*60)
        print("🔬 Named Entities (CRF Predictions):")

        if result['entities']:
            seen_entities = set()
            for e in result['entities']:
                split_ents = split_entities(e['text'])
                for ent in split_ents:
                    if ent not in seen_entities:
                        print(f"   [{e['type']}]  →  \"{ent}\"")
                        seen_entities.add(ent)
        else:
            print("   No entities detected.")

        print("\n─"*60)
        print("💊 Extracted Attributes:")
        attr = result['attributes']
        print(f"   Drugs      : {attr['drugs']      or 'None found'}")
        print(f"   Symptoms   : {attr['symptoms']   or 'None found'}")
        print(f"   Procedures : {attr['procedures'] or 'None found'}")
        print(f"   Dosages    : {attr['dosages']    or 'None found'}")
        print(f"   Durations  : {attr['durations']  or 'None found'}")
        print(f"   Patient Age: {attr['patient_ages'] or 'Not mentioned'}")

        print("═"*60 + "\n")
