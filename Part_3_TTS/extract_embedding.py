import torchaudio
import soundfile as sf
import torch
import huggingface_hub
import os

# --- PYTORCH 2.11 SURVIVAL PATCH ---
if not hasattr(torchaudio, 'list_audio_backends'):
    torchaudio.list_audio_backends = lambda: ["soundfile"]

# --- HUGGINGFACE HUB SURVIVAL PATCH (DOUBLE PATCH) ---
_orig_download = huggingface_hub.hf_hub_download
def _patched_download(*args, **kwargs):
    if 'use_auth_token' in kwargs:
        kwargs['token'] = kwargs.pop('use_auth_token')
    
    filename = kwargs.get('filename')
    if filename is None and len(args) >= 2:
        filename = args[1]
        
    if filename == 'custom.py':
        try:
            return _orig_download(*args, **kwargs)
        except Exception:
            os.makedirs("tmp_model", exist_ok=True)
            dummy_path = os.path.abspath("tmp_model/custom.py")
            with open(dummy_path, "w") as f:
                f.write("# Dummy file to satisfy SpeechBrain\n")
            return dummy_path
            
    return _orig_download(*args, **kwargs)

huggingface_hub.hf_hub_download = _patched_download

from speechbrain.inference.speaker import EncoderClassifier
# -----------------------------------

# 1. Load the pre-trained ECAPA-TDNN model
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb", 
    savedir="tmp_model"
)

# 2. Load voice recording
audio_path = "student_voice_ref.wav"
signal_np, fs = sf.read(audio_path, dtype="float32")

signal = torch.from_numpy(signal_np)
if signal.ndim > 1:
    signal = signal.mean(dim=1)
signal = signal.unsqueeze(0)

if fs != 16000:
    resampler = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)
    signal = resampler(signal)

# 3. Extract the embedding (x-vector)
with torch.no_grad():
    embeddings = classifier.encode_batch(signal)

print(f"Extracted X-Vector Shape: {embeddings.shape}")

# 4. Save the embedding
output_path = "Part_3_TTS/my_voice_embedding.pt"
torch.save(embeddings.squeeze(), output_path)
print(f"Saved embedding to {output_path}")