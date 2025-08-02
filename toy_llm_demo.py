import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

# Use a small, fast model for easy experimentation
model_name = "distilbert-base-uncased"

try:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
except Exception as e:
    print(f"Error loading model or tokenizer: {e}")
    exit(1)

# Example prompt with a masked token
test_sentence = "The capital of France is [MASK]."
inputs = tokenizer(test_sentence, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    predictions = outputs.logits

# Get the predicted token for [MASK]
masked_index = (inputs.input_ids == tokenizer.mask_token_id).nonzero(as_tuple=True)[1].item()
predicted_token_id = predictions[0, masked_index].argmax(dim=-1).item()
predicted_token = tokenizer.decode([predicted_token_id])

print(f"Input: {test_sentence}")
print(f"Predicted token for [MASK]: {predicted_token}")
print(f"Full sentence: {test_sentence.replace('[MASK]', predicted_token)}")
