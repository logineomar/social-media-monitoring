
import torch
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

# Load the downloaded model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

# Select CPU or GPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
model.eval()

print("Device:", device)

# Arabic and English test sentences
texts = [
    "I love this product!",
    "The customer service is terrible.",
    "The company released a new phone today.",
    "المنتج ممتاز جداً",
    "خدمة العملاء سيئة للغاية",
    "أعلنت الشركة عن منتج جديد"
]

for text in texts:

    # Tokenize the input text
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    ).to(device)

    # Make a prediction
    with torch.no_grad():
        outputs = model(**inputs)

    # Calculate probabilities
    probabilities = torch.softmax(
        outputs.logits, dim=1
    )

    # Find the predicted class
    prediction = probabilities.argmax(dim=1).item()

    sentiment = model.config.id2label[prediction]
    confidence = probabilities[0][prediction].item()

    # Display results
    print("\nText:", text)
    print("Sentiment:", sentiment)
    print(f"Confidence: {confidence:.2%}")
