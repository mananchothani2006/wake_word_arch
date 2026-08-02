import os
import scipy.io.wavfile
from transformers import AutoProcessor, BarkModel
import torch

print("Booting up the synthetic data factory...")

# --- CONFIGURE THIS ---
CUSTOM_WORD = "arch"  # e.g., "jarvis", "arch", "execute"
# ----------------------

output_dir = f"./data/{CUSTOM_WORD}"
os.makedirs(output_dir, exist_ok=True)

print("Downloading Bark model (This is a few Gigabytes, be patient)...")
# We use the small version so your machine doesn't catch fire
processor = AutoProcessor.from_pretrained("suno/bark-small")
model = BarkModel.from_pretrained("suno/bark-small")

# Move to GPU if you have one, otherwise CPU is fine (just slower)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Model loaded on {device}. Generating voices...")

# Bark has 10 built-in English voice profiles (0 through 9)
voice_presets = [f"v2/en_speaker_{i}" for i in range(10)]

for i, voice in enumerate(voice_presets):
    print(f"Generating voice profile {i}/9...")

    # Prepare the text for the specific AI voice
    inputs = processor(CUSTOM_WORD, voice_preset=voice)

    # Move inputs to same device as model
    for k, v in inputs.items():
        inputs[k] = v.to(device)

    # Generate the audio wave
    with torch.no_grad():
        audio_array = model.generate(**inputs)

    # Convert tensor back to a standard numpy array
    audio_array = audio_array.cpu().numpy().squeeze()

    # Save it to disk
    sample_rate = model.generation_config.sample_rate
    file_path = f"{output_dir}/{CUSTOM_WORD}_voice_{i}.wav"
    scipy.io.wavfile.write(file_path, rate=sample_rate, data=audio_array)

print(f"\nSuccess! Check your ./data/{CUSTOM_WORD} folder.")
