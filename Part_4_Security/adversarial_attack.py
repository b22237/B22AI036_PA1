import torch
import torch.nn as nn
import soundfile as sf
import numpy as np
from transformers import Wav2Vec2Model
import torchaudio.transforms as T
import warnings
import matplotlib.pyplot as plt
import librosa.display
import librosa
warnings.filterwarnings("ignore")

class FrameLevelLID(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=256, num_classes=2):
        super(FrameLevelLID, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.classifier(lstm_out)

def calculate_snr(clean_audio, noisy_audio):
    noise = noisy_audio - clean_audio
    signal_power = np.sum(clean_audio ** 2)
    noise_power = np.sum(noise ** 2)
    if noise_power == 0: return float('inf')
    return 10 * np.log10(signal_power / noise_power)

def differentiable_normalize(x):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + 1e-7)

device = "cuda" if torch.cuda.is_available() else "cpu"

wav2vec2_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-xlsr-53").to(device)
wav2vec2_model.eval()

lid_head = FrameLevelLID().to(device)
lid_head.load_state_dict(torch.load("custom_lid_weights.pth", map_location=device, weights_only=True))

audio_path = "output_LRL_cloned.wav" 
waveform_np, sample_rate = librosa.load(audio_path, sr=16000, duration=5.0, offset=45.0)

if waveform_np.ndim > 1:
    waveform_np = waveform_np.mean(axis=1)

raw_waveform = torch.from_numpy(waveform_np).unsqueeze(0).to(device)

if sample_rate != 16000:
    resampler = T.Resample(orig_freq=sample_rate, new_freq=16000).to(device)
    raw_waveform = resampler(raw_waveform)

target_class = 1 
criterion = nn.CrossEntropyLoss()

lid_head.eval()
with torch.no_grad():
    input_values = differentiable_normalize(raw_waveform)
    logits = lid_head(wav2vec2_model(input_values).last_hidden_state)
    original_preds = torch.argmax(logits, dim=-1).squeeze()
    print(f"Original -> Hindi: {(original_preds == 0).sum().item()}, English: {(original_preds == 1).sum().item()}")

target_labels = torch.full((logits.shape[1],), target_class, dtype=torch.long).to(device)
clean_audio_np = raw_waveform.squeeze().detach().cpu().numpy()

epsilons = [0.0002, 0.0004, 0.0006, 0.0008, 0.001] 
iterations = 50 

best_epsilon = None
best_snr = 0
best_adv_audio = None

for epsilon in epsilons:
    alpha = epsilon / 10 
    perturbed_audio = raw_waveform.clone().detach()
    
    for i in range(iterations):
        perturbed_audio.requires_grad = True
        lid_head.train() 
        
        input_values = differentiable_normalize(perturbed_audio)
        features = wav2vec2_model(input_values).last_hidden_state
        logits = lid_head(features)
        
        loss = criterion(logits.squeeze(), target_labels)
        
        wav2vec2_model.zero_grad()
        lid_head.zero_grad()
        loss.backward()
        
        with torch.no_grad():
            adv_step = perturbed_audio - alpha * perturbed_audio.grad.sign()
            eta = torch.clamp(adv_step - raw_waveform, min=-epsilon, max=epsilon)
            perturbed_audio = torch.clamp(raw_waveform + eta, min=-1.0, max=1.0)
            
    lid_head.eval()
    with torch.no_grad():
        final_input = differentiable_normalize(perturbed_audio)
        final_logits = lid_head(wav2vec2_model(final_input).last_hidden_state)
        adv_preds = torch.argmax(final_logits, dim=-1).squeeze()
        
    adv_hindi = (adv_preds == 0).sum().item()
    adv_eng = (adv_preds == 1).sum().item()
    
    perturbed_audio_np = perturbed_audio.squeeze().detach().cpu().numpy()
    current_snr = calculate_snr(clean_audio_np, perturbed_audio_np)
    
    print(f"Epsilon: {epsilon:.4f} (PGD) | SNR: {current_snr:.2f}dB | Prediction -> Hindi: {adv_hindi}, English: {adv_eng}")
    
    if adv_eng > adv_hindi and current_snr > 40.0:
        if best_epsilon is None:
            best_epsilon = epsilon
            best_snr = current_snr
            best_adv_audio = perturbed_audio_np

def plot_adversarial_comparison(clean_audio, adv_audio):
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    S_clean = librosa.feature.melspectrogram(y=clean_audio, sr=16000)
    librosa.display.specshow(librosa.power_to_db(S_clean, ref=np.max), y_axis='mel', x_axis='time')
    plt.title('Bona Fide Audio (Clean)')
    plt.colorbar(format='%+2.0f dB')
    
    plt.subplot(1, 2, 2)
    S_adv = librosa.feature.melspectrogram(y=adv_audio, sr=16000)
    librosa.display.specshow(librosa.power_to_db(S_adv, ref=np.max), y_axis='mel', x_axis='time')
    plt.title(f'Poisoned Audio (SNR={best_snr:.2f}dB)')
    plt.colorbar(format='%+2.0f dB')
    
    plt.tight_layout()
    plt.savefig('Part_4_Security/figure_adversarial_spectrograms.png', dpi=300)
    print("Figure saved: Part_4_Security/figure_adversarial_spectrograms.png")

if best_epsilon is not None:
    print(f"\nATTACK SUCCESSFUL!")
    print(f"Minimum Epsilon required: {best_epsilon}")
    print(f"Final SNR: {best_snr:.2f} dB (Inaudible!)")
    sf.write("Part_4_Security/adversarial_audio_english.wav", best_adv_audio, 16000)
    
    plot_adversarial_comparison(clean_audio_np, best_adv_audio)
    
else:
    print("\nAttack failed to meet the SNR > 40dB constraint.")
    print("Try even smaller epsilons or check your LID model's sensitivity.")