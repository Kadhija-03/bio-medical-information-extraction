import gradio as gr
import pickle
import nltk
from ie_pipeline import MedicalIEPipeline

# Download NLTK data
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

# Load model
with open("model/crf_medical_ner.pkl", "rb") as f:
    crf = pickle.load(f)

pipeline = MedicalIEPipeline(crf)

# Function for UI
def extract_medical_info(text):
    result = pipeline.extract(text)

    output = "🧠 Extracted Information:\n\n"

    # Diseases
    output += "🔬 Diseases:\n"

    # 🔹 Get CRF diseases
    crf_diseases = [e['text'] for e in result['entities'] if e['type'] == 'Disease']

    # 🔹 Get fallback diseases
    fallback_diseases = result['attributes'].get('diseases_fallback', [])

    # 🔹 Merge both
    all_diseases = list(set(crf_diseases + fallback_diseases))

    if all_diseases:
        for d in all_diseases:
            output += f"- {d}\n"
    else:
        output += "None\n"
    # Attributes
    attr = result['attributes']
    output += "\n💊 Drugs:\n" + ", ".join(attr['drugs'] or ["None"])
    output += "\n🧪 Procedures:\n" + ", ".join(attr['procedures'] or ["None"])
    output += "\n👤 Age:\n" + ", ".join(attr['patient_ages'] or ["None"])

    return output

# UI
app = gr.Interface(
    fn=extract_medical_info,
    inputs=gr.Textbox(lines=5, placeholder="Enter medical text..."),
    outputs="text",
    title="Medical Information Extraction System",
    description="CRF-based NLP system for extracting diseases and medical attributes"
)

app.launch()