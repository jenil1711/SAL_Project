import torch
import transformers
import datasets
import accelerate
import torchaudio
import huggingface_hub

print("=" * 50)
print("ENVIRONMENT VERIFICATION")
print("=" * 50)

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("Datasets:", datasets.__version__)
print("Accelerate:", accelerate.__version__)
print("Torchaudio:", torchaudio.__version__)
print("HuggingFace Hub:", huggingface_hub.__version__)

print("\nCUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\nAll core imports successful!")