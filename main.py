from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_DIR = "ticketsense_model_v3"
CONF_THRESHOLD = 0.60  
MARGIN_THRESHOLD = 0.20 

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()
labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

TEAM = {
    "INVOICE": "Accounting", "PAYMENT": "Accounting", "REFUND": "Accounting",
    "CANCEL": "Accounting",
    "ORDER": "Shipping", "DELIVERY": "Shipping", "SHIPPING": "Shipping",
    "ACCOUNT": "Technical Support", "CONTACT": "Customer Service",
    "FEEDBACK": "Quality", "SUBSCRIPTION": "Marketing",
}

URGENT = ["urgent", "asap", "immediately", "fraud", "charged twice", "scam",
          "عاجل", "فورا", "فوراً", "ضروري", "نصب", "اتخصم مرتين", "مرتين"]

def get_priority(text, category):
    t = text.lower()
    if any(k in t for k in URGENT):
        return "High"
    if category in ("REFUND", "PAYMENT", "ACCOUNT"):
        return "Medium"
    return "Low"

app = FastAPI(title="TicketSense API")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

class Ticket(BaseModel):
    text: str

@app.get("/")
def health():
    return {"status": "ok", "labels": labels}

@app.post("/predict")
def predict(t: Ticket):
    inputs = tok(t.text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    top2 = torch.topk(probs, 2)
    c1, c2 = top2.values[0].item(), top2.values[1].item()
    i1, i2 = top2.indices[0].item(), top2.indices[1].item()
    category = labels[i1]
    needs_review = (c1 < CONF_THRESHOLD) or ((c1 - c2) < MARGIN_THRESHOLD)
    return {
        "category": category,
        "confidence": round(c1, 3),
        "second_category": labels[i2],
        "second_confidence": round(c2, 3),
        "priority": get_priority(t.text, category),
        "team": "Manual Review" if needs_review else TEAM[category],
        "needs_review": needs_review,
    }