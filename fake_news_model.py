# fake_news_model.py

import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class FakeNewsModel:
    def __init__(self, model_paths=None, hf_token=""):
        if model_paths is None:
            model_paths = [
                r"C:\Users\Aniruddha\Coding\Projects\FakeNews\model\albert V2"
            ]

        self.models = []
        self.tokenizers = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for path in model_paths:
            try:
                # Allow loading from both local path and Hugging Face hub
                tokenizer = AutoTokenizer.from_pretrained(path, token=hf_token)
                model = AutoModelForSequenceClassification.from_pretrained(path,token=hf_token,torch_dtype=torch.float32,low_cpu_mem_usage=False).to(self.device)
                model.eval()
                self.models.append(model)
                self.tokenizers.append(tokenizer)
            except Exception as e:
                raise RuntimeError(f"❌ Failed to load model/tokenizer from '{path}': {e}")

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            return {
                'label': 'INVALID INPUT',
                'confidence_real': 0.0,
                'confidence_fake': 0.0
            }

        if not self.models:
            raise RuntimeError("❌ No models loaded.")

        probs_list = []
        for model, tokenizer in zip(self.models, self.tokenizers):
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.softmax(outputs.logits, dim=1)[0].cpu().tolist()
                probs_list.append(probs)

        avg_probs = [sum(p[i] for p in probs_list) / len(probs_list) for i in range(2)]
        label = 'REAL' if avg_probs[1] > avg_probs[0] else 'FAKE'

        return {
            'label': label,
            'confidence_real': round(avg_probs[1], 2),
            'confidence_fake': round(avg_probs[0], 2)
        }
