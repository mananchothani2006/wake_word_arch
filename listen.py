import sounddevice as sd
import numpy as np
import torch
import torchaudio
import torch.nn as nn
import os
import time
import datetime

CUSTOM_WORD = "arch"
THRESHOLD = 0.85 # 85% confidence required to trigger

print("Booting up audio drivers...")

# 1. THE EXACT SAME ARCHITECTURE (The Upgraded Dual-Layer Brain)
class WakeWordCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Block 1: Basic sounds
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        
        # Block 2: Shapes and syllables
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        
        # Block 3: The 4K Nuance Extractor (The new layer)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2)
        
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.3)
        
        # The new math shape for a 3-layer, 128-mel network
        self.fc1 = nn.Linear(64 * 16 * 10, 128) 
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.relu1(self.fc1(x)) 
        return self.fc2(x)
# 2. LOAD THE TRAINED BRAIN
device = "cuda" if torch.cuda.is_available() else "cpu"
model = WakeWordCNN().to(device)

# Ensure path is anchored
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "wakeword_model.pth")

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval() # CRITICAL: This turns off Dropout so the AI uses 100% of its brain during live testing

# 3. THE TRANSFORMER
mel_spectrogram = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_mels=128).to(device)
softmax = nn.Softmax(dim=1)

print(f"\nListening for '{CUSTOM_WORD}'... (Press Ctrl+C to stop)")

# If your room is loud, increase this number. If it's quiet, lower it.
VOLUME_THRESHOLD = 150

# 4. THE LIVE DIAGNOSTIC LOOP
device_id = 0
device_info = sd.query_devices(device_id, 'input')
native_sr = int(device_info['default_samplerate'])
print(f"Hardware native sample rate: {native_sr}Hz. AI requires 16000Hz.")
print("Setting up live downsampling pipeline...\n")

audio_buffer = np.zeros(native_sr, dtype=np.float32)
current_volume = 0.0 

live_resampler = torchaudio.transforms.Resample(orig_freq=native_sr, new_freq=16000).to(device)

def audio_callback(indata, frames, time_info, status):
    global audio_buffer, current_volume
    new_data = indata[:, 0]
    audio_buffer = np.roll(audio_buffer, -len(new_data))
    audio_buffer[-len(new_data):] = new_data
    current_volume = np.linalg.norm(new_data) * 10 

print("Microphone stream opened successfully. Staying awake...")
print("-" * 50)

try:
    with sd.InputStream(device=device_id, samplerate=native_sr, channels=1, callback=audio_callback):
        while True:
            vol = current_volume
            
            # THE GATEKEEPER
            if vol < VOLUME_THRESHOLD:
                vol_bar = int(min(vol / 5, 20)) * '|'
                print(f"\rVol: [{vol_bar:<20}] | (Too quiet, AI sleeping)           ", end="", flush=True)
            else:
                time.sleep(0.5)
                buffer_snapshot = audio_buffer.copy()
                
                # RUN THE HEAVY AI MATH
                waveform_high_res = torch.FloatTensor(buffer_snapshot).unsqueeze(0).to(device)
                waveform_16k = live_resampler(waveform_high_res)
                
                # CRITICAL: MATCH TRAINING NORMALIZATION 
                max_val = waveform_16k.abs().max()
                if max_val > 0:
                    waveform_16k = waveform_16k / max_val
                
                with torch.no_grad():
                    spec = mel_spectrogram(waveform_16k).unsqueeze(0) 
                    output = model(spec)
                    probabilities = softmax(output)
                    confidence = probabilities[0][1].item()
                
                vol_bar = int(min(vol / 5, 20)) * '|' 
                print(f"\rVol: [{vol_bar:<20}] | '{CUSTOM_WORD}' Confidence: {confidence*100:05.2f}% ", end="", flush=True)
                
                # --- THE UI FIX ---
                if confidence > THRESHOLD: 
                    print(f"\r{' ' * 60}\r", end="") 
                    
                    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
                    print(f"===================================================")
                    print(f"[{timestamp}] 🎯 WAKE WORD DETECTED! (Conf: {confidence*100:.1f}%)")
                    print(f"===================================================\n")
                    
                    time.sleep(1.5) # 1.5-second cooldown before listening again
            
            time.sleep(0.1) 

except KeyboardInterrupt:
    print("\nShutting down microphone.")
except Exception as e:
    print(f"\n[CRASH] The audio stream violently died: {e}")