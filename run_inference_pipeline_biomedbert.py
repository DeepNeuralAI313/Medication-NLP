"""
================================================================================
Medication Processing Pipeline - Microsoft BiomedBERT Edition
================================================================================
This pipeline uses Microsoft's official BiomedBERT model for all NLP tasks.

Model: microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext

Tasks:
1. Medication Sentence Classification (Is this sentence medication-related?)
2. Status Classification (Accepted/Declined/Pending)
3. Named Entity Recognition (Extract medication entities)

Citation:
@misc{pubmedbert,
  author = {Yu Gu and Robert Tinn and Hao Cheng and Michael Lucas and Naoto Usuyama 
            and Xiaodong Liu and Tristan Naumann and Jianfeng Gao and Hoifung Poon},
  title = {Domain-Specific Language Model Pretraining for Biomedical NLP},
  year = {2020},
  eprint = {arXiv:2007.15779}
}
================================================================================
"""

import warnings
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    pipeline
)
import time 

# Suppress warnings
warnings.filterwarnings("ignore")

class MedicationPipeline:

    def __init__(self,MICROSOFT_BIOMEDBERT=None,CLASSIFICATION_MODEL=None,
                 STATUS_MODEL=None,NER_MODEL=None):
        # ============================================================================
        # Configuration - Microsoft BiomedBERT
        # ============================================================================
        self.MICROSOFT_BIOMEDBERT = MICROSOFT_BIOMEDBERT if MICROSOFT_BIOMEDBERT is not None else "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"

        # Model paths for fine-tuned versions (after running the notebooks)
        self.CLASSIFICATION_MODEL = CLASSIFICATION_MODEL if CLASSIFICATION_MODEL is not None else "models/classification_biomedbert"
        self.STATUS_MODEL = STATUS_MODEL if STATUS_MODEL is not None else "models/status_classifier_biomedbert"
        self.NER_MODEL = NER_MODEL if NER_MODEL is not None else "models/ner_biomedbert"

    def load_models(self, use_finetuned=True):
        """
        Load all models for the pipeline.
        
        Args:
            use_finetuned: If True, load fine-tuned models. If False, use base model.
        
        Returns:
            tuple: (med_classifier, status_classifier, ner_pipeline, device_str)
        """
        print("=" * 70)
        print("MEDICATION PIPELINE - Microsoft BiomedBERT")
        print("=" * 70)
        print(f"Base Model: {self.MICROSOFT_BIOMEDBERT}")
        print("Source: Microsoft Research (Authentic, Top Brand)")
        print("=" * 70)
        
        device = 0 if torch.cuda.is_available() else -1
        device_str = "GPU (CUDA)" if device == 0 else "CPU"
        print(f"\nDevice: {device_str}")
        
        # --- Model 1: Medication Sentence Classification ---
        print("\nLoading Model 1: Medication Classifier...")
        try:
            if use_finetuned:
                med_model_path = self.CLASSIFICATION_MODEL
                print(f"   Using fine-tuned model: {med_model_path}")
            else:
                med_model_path = self.MICROSOFT_BIOMEDBERT
                print(f"   Using base model: {med_model_path}")
            
            med_tokenizer = AutoTokenizer.from_pretrained(med_model_path)
            med_model = AutoModelForSequenceClassification.from_pretrained(
                med_model_path,
                num_labels=2,
                id2label={0: "non_medication", 1: "medication_related"},
                label2id={"non_medication": 0, "medication_related": 1}
            )
            med_classifier = pipeline(
                "text-classification", 
                model=med_model, 
                tokenizer=med_tokenizer, 
                device=device
            )
            print("Medication Classifier loaded successfully!")
        except Exception as e:
            print(f"Failed to load Medication Classifier: {e}")
            print(f"Falling back to base model...")
            med_tokenizer = AutoTokenizer.from_pretrained(self.MICROSOFT_BIOMEDBERT)
            med_model = AutoModelForSequenceClassification.from_pretrained(
                self.MICROSOFT_BIOMEDBERT, num_labels=2,
            )
            med_classifier = pipeline(
                "text-classification", 
                model=med_model, 
                tokenizer=med_tokenizer, 
                device=device
            )
            print("Loaded base model (untrained classification head)")

        # --- Model 2: Status Classification ---
        print("\nLoading Model 2: Status Classifier (Accepted/Declined/Pending)...")
        try:
            if use_finetuned:
                status_model_path = self.STATUS_MODEL
                print(f"   Using fine-tuned model: {status_model_path}")
            else:
                status_model_path = self.MICROSOFT_BIOMEDBERT
                print(f"   Using base model: {status_model_path}")
            
            status_tokenizer = AutoTokenizer.from_pretrained(status_model_path)
            status_model = AutoModelForSequenceClassification.from_pretrained(
                status_model_path,
                num_labels=3,
                id2label={0: "ACCEPTED", 1: "DECLINED", 2: "PENDING"},
                label2id={"ACCEPTED": 0, "DECLINED": 1, "PENDING": 2}
            )
            status_classifier = pipeline(
                "text-classification", 
                model=status_model, 
                tokenizer=status_tokenizer, 
                device=device
            )
            print("Status Classifier loaded successfully!")
        except Exception as e:
            print(f"Failed to load Status Classifier: {e}")
            print(f"Falling back to base model...")
            status_tokenizer = AutoTokenizer.from_pretrained(self.MICROSOFT_BIOMEDBERT)
            status_model = AutoModelForSequenceClassification.from_pretrained(
                self.MICROSOFT_BIOMEDBERT,
                num_labels=3,
                id2label={0: "ACCEPTED", 1: "DECLINED", 2: "PENDING"},
                label2id={"ACCEPTED": 0, "DECLINED": 1, "PENDING": 2}
            )

            status_classifier = pipeline(
                "text-classification", 
                model=status_model, 
                tokenizer=status_tokenizer, 
                device=device
            )
            print("Loaded base model (untrained classification head)")

        # --- Model 3: NER ---
        print("\nLoading Model 3: NER (Entity Extraction)...")
        try:
            if use_finetuned:
                ner_model_path = self.NER_MODEL
                print(f"   Using fine-tuned model: {ner_model_path}")
            else:
                ner_model_path = self.MICROSOFT_BIOMEDBERT
                print(f"   Using base model: {ner_model_path}")
            
            ner_pipeline_obj = pipeline(
                "ner", 
                model=ner_model_path, 
                tokenizer=ner_model_path, 
                aggregation_strategy="simple", 
                device=device
            )
            print("NER model loaded successfully!")
        except Exception as e:
            print(f"Failed to load NER model: {e}")
            print(f"NER will not be available for this run.")
            ner_pipeline_obj = None

        print("\n" + "=" * 70)
        print("All models loaded! Ready for inference.")
        print("=" * 70)
        
        return med_classifier, status_classifier, ner_pipeline_obj, device_str


    def process_sentence(self, sentence, med_classifier, status_classifier, ner_pipeline):
        """
        Process a single sentence through all three models.
        
        Args:
            sentence: Input text to process
            med_classifier: Medication classification pipeline
            status_classifier: Status classification pipeline
            ner_pipeline: NER pipeline
        
        Returns:
            dict: Results from all three models
        """
        results = {
            "sentence": sentence,
            "medication_classification": None,
            "status_classification": None,
            "entities": []
        }
        
        # Task 1: Medication Classification
        time_=time.time()
        med_result = med_classifier(sentence)
        print(f"Medication classification took {time.time()-time_} seconds")
        results["medication_classification"] = {
            "label": med_result[0]["label"],
            "score": med_result[0]["score"]
        }
        
        # Task 2: Status Classification
        time_=time.time()
        status_result = status_classifier(sentence)
        print(f"Status classification took {time.time()-time_} seconds")
        results["status_classification"] = {
            "label": status_result[0]["label"],
            "score": status_result[0]["score"]
        }
        
        # Task 3: NER
        time_=time.time()
        if ner_pipeline:
            ner_result = ner_pipeline(sentence)
            results["entities"] = [
                {
                    "text": e["word"],
                    "entity_type": e["entity_group"],
                    "score": e["score"]
                }
                for e in ner_result
            ]
            print(f"NER took {time.time()-time_} seconds")
        else:
            print("NER pipeline not available; skipping NER task.")
        
        return results


    def print_results(self,results):
        """Pretty print the processing results."""
        print(f"\nSentence: \"{results['sentence']}\"")
        print("-" * 70)
        
        # Medication Classification
        med = results["medication_classification"]
        print(f"\n[Task 1] Medication Classification:")
        print(f"   Label: {med['label']}")
        print(f"   Confidence: {med['score']:.4f}")
        
        # Status Classification
        status = results["status_classification"]
        print(f"\n[Task 2] Status Classification:")
        print(f"   Status: {status['label']}")
        print(f"   Confidence: {status['score']:.4f}")
        
        # NER
        print(f"\n[Task 3] Named Entity Recognition:")
        if results["entities"]:
            for entity in results["entities"]:
                print(f"{entity['text']:<25} | Type: {entity['entity_type']:<15} | Score: {entity['score']:.4f}")
        else:
            print("   No entities found.")


    def main(self, paragraph=None):
        """Main function to run the inference pipeline."""
        # Load all models
        med_classifier, status_classifier, ner_pipeline, device = self.load_models(use_finetuned=True)
        
        # Test paragraph with multiple sentences
         
        print("\n" + "=" * 70)
        print("PROCESSING TEST PARAGRAPH")
        print("=" * 70)
        print(f"Input:\n{paragraph.strip()}")
        print("=" * 70)
        
        # Split into sentences and process each
        sentences = [s.strip() for s in paragraph.replace("\n", " ").split(".") if len(s.strip()) > 10]
        
        for i, sentence in enumerate(sentences, 1):
            sentence = sentence.strip() + "."
            print(f"\n{'='*70}")
            print(f"Sentence {i} of {len(sentences)}")
            print("=" * 70)
            
            results = self.process_sentence(sentence, med_classifier, status_classifier, ner_pipeline)
            self.print_results(results)
        
        print("\n" + "=" * 70)
        print("Pipeline processing complete!")
        print("=" * 70)


if __name__ == "__main__":
    paragraph = """
        At this preventive visit, the HPV vaccine was administered after reviewing age-based recommendations. A Pap smear was recommended for cervical cancer screening; however, the patient declined during this visit. Sexually transmitted disease (STD) screening labs were ordered and are pending completion."""
    med_pipeline = MedicationPipeline()
    med_pipeline.main(paragraph=paragraph)