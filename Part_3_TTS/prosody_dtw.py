import librosa
import numpy as np

class ProsodyManager:
    def __init__(self, sr=16000):
        self.sr = sr
        
    def extract_f0_energy(self, audio_path):
        y, sr = librosa.load(audio_path, sr=self.sr)
        
        # 1. Extract F0 (Pitch) using PYIN (High accuracy pitch tracker)
        # fmin/fmax capture typical human vocal ranges
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, 
            fmin=librosa.note_to_hz('C2'), 
            fmax=librosa.note_to_hz('C7')
        )
        
        # Unvoiced frames (like "sss" sounds or silence) return NaN. We zero them out.
        f0 = np.nan_to_num(f0)
        
        # 2. Extract Energy (Root Mean Square)
        energy = librosa.feature.rms(y=y)[0]
        
        return f0, energy, y

    def warp_prosody_dtw(self, source_feat, target_feat):
        """
        This function will be called in Task 3.3.
        It uses DTW to stretch/squish the professor's prosody to match your LRL speech length.
        """
        # DTW aligns the two sequences mathematically
        D, wp = librosa.sequence.dtw(source_feat.reshape(1, -1), target_feat.reshape(1, -1))
        
        warped_feat = np.zeros_like(target_feat)
        
        # Map the source values to the target timesteps using the DTW warping path
        for src_idx, tgt_idx in wp:
            warped_feat[tgt_idx] = source_feat[src_idx]
            
        return warped_feat

if __name__ == "__main__":
    manager = ProsodyManager()
    
    # Extract prosody from the clean lecture segment
    f0_src, energy_src, _ = manager.extract_f0_energy("Part_1_STT/final_ready_segment.wav")
    
    print(f"Original F0 Shape: {f0_src.shape}")
    print(f"Original Energy Shape: {energy_src.shape}")
    
    # Save the extracted contours so we can inject them into the TTS model
    np.savez("Part_3_TTS/reference_prosody.npz", f0=f0_src, energy=energy_src)
    print("Saved reference prosody to 'Part_3_TTS/reference_prosody.npz'!")