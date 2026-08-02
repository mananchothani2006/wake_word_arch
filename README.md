# Edge-Native Wake Word Engine

A lightweight, live-streaming acoustic model built from scratch in PyTorch to detect a custom wake word ("Arch") in high-noise environments. 

This project discards traditional CNN spatial assumptions in favor of a dual-layer LSTM architecture. By analyzing the temporal sequence of human speech natively, the engine successfully differentiates between the target wake word and phonetically identical trap words (e.g., "March", "Parch").

## The Architecture
* **Core Model:** A 2-layer Long Short-Term Memory (LSTM) network processing 40-mel spectrograms. 
* **Temporal Max Pooling:** Instead of evaluating the audio sequence at a fixed final time step, the model applies 1D Global Max Pooling (`torch.max`) across the time dimension. This allows the network to identify the strongest phonetic sequence regardless of its position within the rolling 1-second live audio buffer.
* **Hybrid Data Pipeline:** Trained on a custom PyTorch `DataLoader` that dynamically fuses the Google Speech Commands dataset (for generalized background noise regularization) with targeted, custom-recorded phonetic edge cases.

## Solving the "Trap Word" Problem
Standard acoustic models often fail by triggering on the loudest syllable (the "A-R-CH") while ignoring quiet prefix consonants (the "M" in "March"). 

This engine addresses this via a **Weighted Cross-Entropy Loss** function. By mathematically penalizing False Positives at a 5:1 ratio, the network is forced into a strict phonetic validation protocol, ensuring it actively searches for and rejects trap prefixes.

## Local Execution

### 1. Requirements
* PyTorch & Torchaudio
* NumPy
* Sounddevice

### 2. Data Structure
Before training, the model expects a `data/` directory at the root of the project containing your custom recordings. Torchaudio will automatically download and extract the Google dataset into this folder when you run the training script.

Your `data/` directory should follow this structure:

```text
data/
├── arch/                           # Custom .wav target files
├── not_arch/                       # Custom .wav phonetic traps and ambient noise
├── SpeechCommands/                 # Extracted Google dataset (Auto-downloaded)
└── speech_commands_v0.02.tar.gz    # Google dataset archive (Auto-downloaded)
