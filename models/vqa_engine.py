import torch
from transformers import ViltProcessor, ViltForQuestionAnswering

class VisualQuestionAnsweringEngine:
    """
    Visual Question Answering engine using ViLT (Vision-and-Language Transformer).
    Lightweight (~500MB), runs well on CPU/laptop.
    """

    def __init__(self, model_id="dandelin/vilt-b32-finetuned-vqa"):
        self.model_id = model_id
        self.processor = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load_model(self):
        """Loads the VQA model and processor."""
        print(f"Loading {self.model_id} on {self.device}...")
        self.processor = ViltProcessor.from_pretrained(self.model_id)
        self.model = ViltForQuestionAnswering.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully.")

    def answer_question(self, image, question):
        """
        Generates an answer to the question based on the image.
        
        Returns:
            tuple: (answer_text, confidence_score)
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        # ViLT expects the raw question text only (no context prefix)
        # Extract clean question from context-augmented prompt if present
        clean_question = question
        if "Question:" in question and "\nAnswer:" in question:
            # Extract the last question from context string
            parts = question.split("Question:")
            last_q = parts[-1].split("\nAnswer:")[0].strip()
            clean_question = last_q

        inputs = self.processor(image, clean_question, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)
        top_prob, top_idx = probabilities.max(-1)
        
        answer = self.model.config.id2label[top_idx.item()]
        confidence = top_prob.item()
        
        return answer, confidence
