import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio.transforms as T
import soundfile as sf
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
from sklearn.metrics import f1_score
import numpy as np

# 1. Define the Head (Same as your inference script)
class FrameLevelLID(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=256, num_classes=2):
        super(FrameLevelLID, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        logits = self.classifier(lstm_out)
        return logits

# 2. Setup
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-large-xlsr-53")
wav2vec2_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-xlsr-53")
for param in wav2vec2_model.parameters():
    param.requires_grad = False # Freeze base model

lid_head = FrameLevelLID()

# Setup Optimizer and Loss Function for training
optimizer = optim.Adam(lid_head.parameters(), lr=0.003)
criterion = nn.CrossEntropyLoss()

# 3. Load Audio (Use a short 30s-60s clip for training!)
audio_path = "Part_1_STT/final_ready_segment.wav" # Replace with a shorter training clip
waveform_np, sample_rate = sf.read(audio_path, dtype="float32")
waveform = torch.from_numpy(waveform_np)
if waveform.ndim == 1: waveform = waveform.unsqueeze(0)
elif waveform.ndim == 2: waveform = waveform.transpose(0, 1)
if waveform.shape[0] > 1: waveform = waveform.mean(dim=0, keepdim=True)
waveform = waveform.squeeze()

if sample_rate != 16000:
    resampler = T.Resample(orig_freq=sample_rate, new_freq=16000)
    waveform = resampler(waveform)

inputs = feature_extractor(waveform, sampling_rate=16000, return_tensors="pt", padding=True)

# 4. Extract Features (No gradients needed here to save RAM)
with torch.no_grad():
    features = wav2vec2_model(inputs.input_values).last_hidden_state

# --- FAKE LABELS FOR DEMONSTRATION ---
# You need to replace this with your actual frame labels (0 for Hindi, 1 for English)
# This creates a random array of 0s and 1s matching the number of frames
# --- REAL LABELS BASED ON TIMESTAMPS ---
num_frames = features.shape[1]

# Initialize an array of zeros (Default = 0 = Hindi)
ground_truth_labels = torch.zeros((num_frames,), dtype=torch.long)

def set_language_label(start_time, end_time, language_code, fps=50):
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)
    ground_truth_labels[start_frame:end_frame] = language_code

# 1 Second = 50 Frames
# Apply your new timestamps here!
# Verify these split-seconds in your audio player around the 1:42 mark!
set_language_label(start_time=100.0, end_time=102.5, language_code=0) # Modi (Hindi)
set_language_label(start_time=102.5, end_time=125.0, language_code=1) # Lex (English)
set_language_label(start_time=125.0, end_time=140.0, language_code=0) # Modi (Hindi)

# Set boundaries for the new training slice
start_train_seconds = 100.0
end_train_seconds = 140.0

# Slice features to drop the unannotated beginning and end of the audio
start_train_frames = int(start_train_seconds * 50)
end_train_frames = int(end_train_seconds * 50)

train_features = features[:, start_train_frames:end_train_frames, :]
train_labels = ground_truth_labels[start_train_frames:end_train_frames]

# ==========================================
# FIX 2: Better Class Weights
# ==========================================
num_hindi = (train_labels == 0).sum().item()
num_english = (train_labels == 1).sum().item()

# Balance weights relative to each other to prevent microscopic gradients
weight_hindi = 1.0
weight_english = float(num_hindi) / float(num_english) if num_english > 0 else 1.0

class_weights = torch.tensor([weight_hindi, weight_english], dtype=torch.float32)
criterion = nn.CrossEntropyLoss(weight=class_weights)

epochs = 300

# 5. Training Loop
print("Starting Training...")
for epoch in range(epochs):
    lid_head.train()
    optimizer.zero_grad()
    
    # Forward pass (USE THE SLICED FEATURES HERE!)
    logits = lid_head(train_features)
    
    logits_flat = logits.view(-1, 2)
    labels_flat = train_labels.view(-1) # USE THE SLICED LABELS HERE!
    
    loss = criterion(logits_flat, labels_flat)
    
    loss.backward()
    optimizer.step()
    
    lid_head.eval()
    with torch.no_grad():
        predictions = torch.argmax(logits_flat, dim=-1).cpu().numpy()
        true_labels = labels_flat.cpu().numpy()
        current_f1 = f1_score(true_labels, predictions, average='macro')
    
    print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f} | F1-Score: {current_f1:.4f}")

# Save it once F1 > 0.85
torch.save(lid_head.state_dict(), "custom_lid_weights.pth")
print("Saved custom_lid_weights.pth!")