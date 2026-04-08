# Medical Information Extraction System

This project uses NLP techniques to extract structured information from biomedical text.

## Features
- CRF-based Named Entity Recognition
- POS Tagging using NLTK
- Extracts:
  - Diseases
  - Drugs
  - Procedures
  - Age and Dosage
- Rule-based fallback for unseen entities
- Deployed using Hugging Face

## How to Run
Install dependencies:
pip install -r requirements.txt

Run:
python main.py

## Technologies Used
- Python
- NLTK
- sklearn-crfsuite
- Gradio
## Live Demo
Hugging Face Link: https://huggingface.co/spaces/Kadhija03/INFO-EXTRACT-NLP
Note: The trained CRF model (.pkl) is not included due to size. 
Please retrain using main.py or contact for model file.
