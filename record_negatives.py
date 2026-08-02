import sounddevice as sd
import torch
import torchaudio
import os
import time

CUSTOM_WORD = "not_arch" # <--- Saving to a new enemy folder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(BASE_DIR, "data", CUSTOM_WORD) 
os.makedirs(SAVE_DIR, exist_ok=True)

device_id = 0
device_info = sd.query_devices(device_id, 'input')
native_sr = int(device_info['default_samplerate'])

print("\n--- ANTI-CHEAT RECORDER ---")
print("Say random words like 'Hello', 'Hi', 'March', 'Computer'. Cough, or tap the desk.")

for i in range(1, 61): # Getting 60 negative samples
    input(f"Negative Sample {i}/60 - Press ENTER to record...")
    print("🔴 RECORDING...")
    recording = sd.rec(int(native_sr * 1), samplerate=native_sr, channels=1, device=device_id)
    sd.wait() 
    print("✅ Got it.")
    
    waveform = torch.FloatTensor(recording.T)
    unique_id = int(time.time() * 1000)

    filename = os.path.join(SAVE_DIR, f"noise_{unique_id}.wav")
    torchaudio.save(filename, waveform, native_sr)
    time.sleep(0.2)

print(f"\nAll 60 negative samples saved to {SAVE_DIR}!")