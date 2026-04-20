import os
import torch
import soundfile as sf
import torchaudio.transforms as T

# --- TORCHAUDIO 2.1+ SURVIVAL PATCH ---
# DeepFilterNet tries to import a deprecated module from torchaudio.
# We catch the import, fake the missing module, and bypass it.
import sys
import types
if 'torchaudio.backend' not in sys.modules:
    sys.modules['torchaudio.backend'] = types.ModuleType('torchaudio.backend')
    sys.modules['torchaudio.backend.common'] = types.ModuleType('torchaudio.backend.common')
    class AudioMetaData: pass
    sys.modules['torchaudio.backend.common'].AudioMetaData = AudioMetaData
# ---------------------------------------

# Now we can safely import enhance and init_df without it crashing
from df.enhance import enhance, init_df

print("--- Task 1.3: Denoising & Normalization ---")

def clean_lecture_audio(input_path, output_path):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Cannot find {input_path}. Please ensure your raw audio is in the directory.")

    model, df_state, _ = init_df()
    
    # BYPASS: Use soundfile instead of the broken torchaudio/torchcodec backend
    audio_np, sample_rate = sf.read(input_path, dtype="float32")
    
    # Convert numpy array to PyTorch tensor [Channels, Time]
    if audio_np.ndim == 1:
        waveform = torch.from_numpy(audio_np).unsqueeze(0) # Mono
    else:
        waveform = torch.from_numpy(audio_np).transpose(0, 1) # Stereo

    # DeepFilterNet requires a specific sample rate (usually 48kHz)
    target_sr = df_state.sr()
    if sample_rate != target_sr:
        resampler = T.Resample(orig_freq=sample_rate, new_freq=target_sr)
        waveform = resampler(waveform)

    # Enhance the audio (Removes reverb, background chatter, and static)
    enhanced_audio = enhance(model, df_state, waveform)
    
    # Convert tensor back to numpy [Time, Channels] for soundfile
    enhanced_np = enhanced_audio.squeeze().cpu().numpy()
    if enhanced_np.ndim == 2:
        enhanced_np = enhanced_np.T
        
    sf.write(output_path, enhanced_np, target_sr, subtype='PCM_16')
    print("Denoising Complete!")

if __name__ == "__main__":
    # Your raw source file
    INPUT_FILE = "original_segment.wav" 
    
    # The clean file that Part I, Part II, and Part III will use!
    OUTPUT_FILE = "Part_1_STT/final_ready_segment.wav" 
    
    clean_lecture_audio(INPUT_FILE, OUTPUT_FILE)