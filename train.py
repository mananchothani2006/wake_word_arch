import torch
import torchaudio
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import os
import random

# --- CONFIG ---
CUSTOM_WORD = "arch" 
BATCH_SIZE = 32  
EPOCHS = 40 # Increased to allow the new, deeper brain to learn smoothly
# --------------

class WakeWordDataset(Dataset):
    def __init__(self, custom_word):
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        DATA_DIR = os.path.join(BASE_DIR, "data")
        
        self.google_data = torchaudio.datasets.SPEECHCOMMANDS(root=DATA_DIR, download=True)
        
        # 1. Count your actual recordings
        self.custom_dir = os.path.join(DATA_DIR, custom_word)
        self.custom_files = [os.path.join(self.custom_dir, f) for f in os.listdir(self.custom_dir) if f.endswith('.wav')]
        
        actual_count = len(self.custom_files)
        print(f"\n[SYSTEM] Found {actual_count} real recordings of '{custom_word}'.")
        
        if actual_count == 0:
            raise ValueError(f"CRASH: No custom recordings found in {self.custom_dir}. Go run record.py!")

        # --- THE DYNAMIC SCALING UPGRADE ---
        # 1. Multiply your real recordings by 4 to create the virtual augmented bucket
        self.virtual_custom_samples = actual_count * 4 
        
        # 2. Maintain the strict 4-to-1 ratio against background noises
        self.background_samples = self.virtual_custom_samples * 4 
        # -----------------------------------
        
        print(f"[SYSTEM] Augmenting {actual_count} files into {self.virtual_custom_samples} virtual samples.")
        print(f"[SYSTEM] Training against {self.background_samples} random Google words per Epoch.")
        
        self.neg_dir = os.path.join(DATA_DIR, "not_arch")
        self.neg_files = [os.path.join(self.neg_dir, f) for f in os.listdir(self.neg_dir) if f.endswith('.wav')]
        print(f"[SYSTEM] Found {len(self.neg_files)} custom NEGATIVE recordings to prevent cheating.")

    def __len__(self):
        return self.background_samples + self.virtual_custom_samples

    def __getitem__(self, idx):
        if idx < self.background_samples:
            
            rand_val = random.random()
            
            # 30% chance to feed it YOUR mic saying the WRONG word
            # 30% chance to feed it YOUR mic saying the WRONG word
            if rand_val < 0.30 and len(self.neg_files) > 0:
                neg_file = random.choice(self.neg_files)
                waveform, sample_rate = torchaudio.load(neg_file)
                if sample_rate != 16000:
                    waveform = torchaudio.functional.resample(waveform, orig_freq=sample_rate, new_freq=16000)
                
                # --- THE MISSING BUG FIX ---
                # Scramble the timeline of the negative words too!
                shift_amount = random.randint(-8000, 8000)
                waveform = torch.roll(waveform, shifts=shift_amount, dims=1)
                # ---------------------------
                    
            # 10% chance for pure silence
            elif rand_val < 0.40:
                waveform, sample_rate, _, _, _ = self.google_data[0] 
                waveform = torch.zeros_like(waveform) 
                
            # 20% chance for heavy static jump-scares
            elif rand_val < 0.60:
                waveform, sample_rate, _, _, _ = self.google_data[0] 
                noise_vol = random.uniform(0.1, 0.8) 
                waveform = torch.randn_like(waveform) * noise_vol
                
            # 40% chance for random Google dataset words
            else:
                real_idx = random.randint(0, len(self.google_data) - 1)
                waveform, sample_rate, label, _, _ = self.google_data[real_idx]
                if sample_rate != 16000:
                    waveform = torchaudio.functional.resample(waveform, orig_freq=sample_rate, new_freq=16000)
            
            return waveform, 0
            
        else:
            custom_index = idx - self.background_samples
            file_idx = custom_index % len(self.custom_files)
            
            waveform, sample_rate = torchaudio.load(self.custom_files[file_idx])
            
            if sample_rate != 16000:
                waveform = torchaudio.functional.resample(waveform, orig_freq=sample_rate, new_freq=16000)

            # Randomly shift your voice left or right
            shift_amount = random.randint(-8000, 8000) 
            waveform = torch.roll(waveform, shifts=shift_amount, dims=1)

            if random.random() > 0.5:
                n_steps = random.randint(-4, 4) 
                waveform = torchaudio.functional.pitch_shift(waveform, sample_rate=16000, n_steps=n_steps)

            return waveform, 1

# 2. THE PIPELINE
mel_spectrogram = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_mels=128)

def collate_fn(batch):
    tensors, targets = [], []
    for waveform, label in batch:
        if waveform.shape[1] < 16000:
            waveform = torch.nn.functional.pad(waveform, (0, 16000 - waveform.shape[1]))
        else:
            waveform = waveform[:, :16000]
            
        max_val = waveform.abs().max()
        if max_val > 0:
            waveform = waveform / max_val
            
        tensors.append(mel_spectrogram(waveform))
        targets.append(label)
    return torch.stack(tensors), torch.tensor(targets)

dataset = None
dataloader = None

# 3. ARCHITECTURE (The Upgraded Brain)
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


def main():
    print(f"Targeting Wake Word: {CUSTOM_WORD}")
    dataset = WakeWordDataset(CUSTOM_WORD)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WakeWordCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    # --- THE SCHEDULER ---
    # Every 10 Epochs, cut the learning rate in half to lock in precision
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    print(f"Training on {device}...")

    # 4. THE FIXED TRAINING LOOP
    for epoch in range(EPOCHS):
        epoch_loss = 0.0

        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()

            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Step the scheduler down after each epoch
        scheduler.step()

        average_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} | Average Loss: {average_loss:.4f}")

    # SAVE THE BRAIN
    torch.save(model.state_dict(), "wakeword_model.pth")
    print("\nModel saved to wakeword_model.pth. Training complete.")


if __name__ == "__main__":
    main()