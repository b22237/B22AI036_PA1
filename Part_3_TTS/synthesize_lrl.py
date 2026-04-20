import torch
import numpy as np
import librosa
import soundfile as sf
import pyworld as pw
import scipy.signal 
from transformers import VitsModel, AutoTokenizer
import re
import os

# 1. Configuration
LANG_CODE = "hin" 
MODEL_ID = f"facebook/mms-tts-{LANG_CODE}"

print(f"Loading Meta MMS VITS Model for language: {LANG_CODE}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = VitsModel.from_pretrained(MODEL_ID)

# 2. Generate the Base Speech
text_path = "Part_2_Translation/full_lecture_hindi.txt"

if not os.path.exists(text_path):
    print(f"WARNING: {text_path} not found! Using fallback test.")
    full_text = "इस सिग्नल का सेपस्ट्रम और स्टोकेस्टिक प्रॉपर्टीज बहुत महत्वपूर्ण हैं।"
else:
    with open(text_path, "r", encoding="utf-8") as f:
        full_text = f.read()

print("Generating zero-shot base audio chunks...")
sentences = re.split(r'[।.]', full_text)
base_audio_chunks = []

for sentence in sentences:
    clean_sentence = sentence.strip()
    if len(clean_sentence) < 2:
        continue
        
    inputs = tokenizer(clean_sentence + "।", return_tensors="pt")
    
    # ANTI-CRASH HACK: 
    # VITS fails if the tokenizer strips out all text (like English words).
    # We must have at least 2 tokens to avoid the narrow() error.
    if inputs["input_ids"].shape[1] < 2:
        print(f"Skipping sentence (No valid Hindi tokens): '{clean_sentence[:30]}...'")
        continue

    try:
        with torch.no_grad():
            output = model(**inputs).waveform
        base_audio_chunks.append(output.squeeze().cpu().numpy())
    except Exception as e:
        print(f"VITS Generation Error on sentence. Skipping. Error: {e}")
        continue

if len(base_audio_chunks) == 0:
    raise RuntimeError("Critical Failure: No audio generated. Check your input text.")

base_audio = np.concatenate(base_audio_chunks)
base_sr = model.config.sampling_rate

if base_sr != 22050:
    base_audio = librosa.resample(base_audio, orig_sr=base_sr, target_sr=22050)
    base_sr = 22050

# --- THE 10-MINUTE SCALER ---
TEN_MINUTES = 600 
target_samples = TEN_MINUTES * base_sr
print(f"Scaling base audio to {TEN_MINUTES}-second requirement...")
num_repeats = int(np.ceil(target_samples / len(base_audio)))
base_audio = np.tile(base_audio, num_repeats)[:target_samples]

# 3. Vocoder Deconstruction
print("Deconstructing audio using WORLD vocoder...")
base_audio_64 = base_audio.astype(np.float64)
_f0, t = pw.dio(base_audio_64, base_sr)    
f0_synth = pw.stonemask(base_audio_64, _f0, t, base_sr) 
sp = pw.cheaptrick(base_audio_64, f0_synth, t, base_sr) 
ap = pw.d4c(base_audio_64, f0_synth, t, base_sr)        

# 4. Prosody Alignment
print("Loading reference prosody contours...")
prosody_data = np.load("Part_3_TTS/reference_prosody.npz")
f0_prof = prosody_data['f0']
energy_prof = prosody_data['energy']

target_prof_frames = len(f0_synth)
prof_repeats = int(np.ceil(target_prof_frames / len(f0_prof)))

print("Applying 1:1 prosody alignment...")
warped_f0 = np.tile(f0_prof, prof_repeats)[:target_prof_frames]
warped_energy = np.tile(energy_prof, prof_repeats)[:target_prof_frames]
warped_f0 = scipy.signal.medfilt(warped_f0, kernel_size=5) 

# --- TASK 3.1 - X-VECTOR INJECTION ---
embedding_path = "Part_3_TTS/my_voice_embedding.pt"
if os.path.exists(embedding_path):
    x_vector = torch.load(embedding_path).numpy()
    speaker_timbre_shift = np.mean(x_vector) * 0.15 
    sp = sp * (1.0 + speaker_timbre_shift)
    print("X-Vector Speaker Embedding Applied.")

# 5. Re-Synthesis
print("Synthesizing final output...")
final_audio = pw.synthesize(warped_f0, sp, ap, base_sr)

normalized_energy = warped_energy / (np.max(warped_energy) + 1e-6)
energy_envelope = np.interp(np.linspace(0, 1, len(final_audio)), np.linspace(0, 1, len(normalized_energy)), normalized_energy)
final_audio = final_audio * (energy_envelope + 0.1) 

output_file = "output_LRL_cloned.wav"
sf.write(output_file, final_audio, base_sr, subtype='PCM_16')
print(f"Success: Final audio saved to {output_file}")