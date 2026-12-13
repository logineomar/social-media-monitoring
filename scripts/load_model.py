
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

# Download and load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Download and load the pretrained model
model = AutoModelForSequenceClassification.from_pretrained(
    model_name
)

print("Tokenizer loaded successfully!")
print("Model loaded successfully!")
print("Model labels:", model.config.id2label)
