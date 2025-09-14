import torch
from gpt import BigramLanguageModel, decode

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load the model
model = BigramLanguageModel()
model.load_state_dict(torch.load("model_checkpoint.pth", map_location=device))
model.to(device)
model.eval()

# Generate text
context = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=500)
print(decode(generated[0].tolist()))
