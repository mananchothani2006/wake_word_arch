import sounddevice as sd
import torch
import torchaudio
import os
import time

CUSTOM_WORD = "arch"
SAVE_DIR = f"speech_recognition/data/{CUSTOM_WORD}"
os.makedirs(SAVE_DIR, exist_ok=True)

# Hardware setup based on our last battle
device_id = 0
device_info = sd.query_devices(device_id, 'input')
native_sr = int(device_info['default_samplerate'])

print(f"Recording at {native_sr}Hz. Don't worry, train.py will downsample it for you.")
print("\n--- VOICE PROFILER ---")
print("I need 10 samples of your real voice.")
print("When you press ENTER, I will record for exactly 1 second.")
print("Say 'arch' naturally. Don't yell, don't whisper. Just speak.\n")

for i in range(1, 41):
    input(f"Sample {i}/40 - Press ENTER to record...")
    
    # Record exactly 1 second
    print("🔴 RECORDING...")
    recording = sd.rec(int(native_sr * 1), samplerate=native_sr, channels=1, device=device_id)
    sd.wait() # Block until 1 second is up
    print("✅ Got it.")
    
    # Convert numpy array to PyTorch Tensor [channels, frames]
    waveform = torch.FloatTensor(recording.T)
    # Grabs the exact millisecond, guaranteeing a unique name forever
    unique_id = int(time.time() * 1000)

    # ... (keep your normal saving logic, just use this filename)
    # Save the file into your data folder alongside the AI voices
    filename = os.path.join(SAVE_DIR, f"arch_{unique_id}.wav")
    torchaudio.save(filename, waveform, native_sr)
    time.sleep(0.5)

print(f"\nAll 10 real voice samples saved to {SAVE_DIR}!")