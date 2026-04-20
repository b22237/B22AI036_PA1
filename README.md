# End-to-End Multilingual Speech Processing & Security Pipeline

## Key Achievements & Metrics
* **Part I (STT):** Constrained beam-search decoding utilizing Whisper-v3 Logit Biasing for technical syllabus term prioritization.
* **Preprocessing:** Deployed DeepFilterNet3 AI for rigorous classroom noise and reverberation suppression (Task 1.3).
* **Part II (Translation):** Custom Regex-routed G2P phonetic mapping (Devanagari to IPA / Latin to IPA).
* **Part III (TTS):** Zero-shot LRL Voice Cloning using Meta MMS VITS, SpeechBrain ECAPA-TDNN x-vectors, and PyWorld vocoder Prosody Warping (DTW) at `22.05kHz`.
* **Part IV (Security):** * **Anti-Spoofing (LFCC/SVM):** Achieved an Equal Error Rate (EER) of **0.00%**.
  * **Adversarial Robustness:** Successfully executed an Iterative PGD (Projected Gradient Descent) attack, flipping Wav2Vec2 LID predictions while maintaining an inaudible Signal-to-Noise Ratio (SNR) of **42.97 dB** ($\epsilon$ = 0.001).

---

## Directory Structure

```text
.
├── pipeline.py                  # Master Orchestrator Script
├── requirements.txt             # Environment configurations
├── custom_lid_weights.pth       # Trained Language ID weights
├── student_voice_ref.wav        # Reference Voice (Task 3.1)
├── original_segment.wav         # Original Lecture Audio (Task 1.3)
├── output_LRL_cloned.wav        # Final Synthesized Audio (Task 3.3)
│
├── Part_1_STT/
│   ├── denoise.py               # DeepFilterNet3 classroom noise suppression
│   ├── train_lid.py             # Frame-level LID training (Wav2Vec2 + LSTM)
│   ├── transcribe_biased.py     # Whisper-v3 with custom Logit Biasing
│   ├── syllabus.txt             # Raw syllabus text
│   └── syllabus_terms.txt       # Extracted technical terms
│
├── Part_2_Translation/
│   ├── hinglish_to_ipa.py       # Custom G2P code-switching router
│   ├── semantic_translator.py   # JSON-based LRL corpus lookup
│   └── technical_corpus.json    # LRL Semantic Translation Dictionary
│
├── Part_3_TTS/
│   ├── extract_embedding.py     # SpeechBrain x-vector extraction
│   ├── prosody_dtw.py           # F0/Energy extraction via pyin & RMS
│   ├── synthesize_lrl.py        # Meta MMS VITS + PyWorld DTW Vocoder
│   ├── my_voice_embedding.pt    # Extracted x-vector tensor
│   └── reference_prosody.npz    # Extracted F0 and Energy contours
│
└── Part_4_Security/
    ├── antispoof_classifier.py  # LFCC feature extraction & SVM Classifier
    ├── adversarial_attack.py    # White-box Iterative PGD Attack on raw waveforms
    └── adversarial_audio_english.wav # Poisoned output audio
Installation & Setup
Clone the repository and navigate to the root directory.

Install the dependencies: Ensure you have Python 3.9+ installed. It is highly recommended to use a virtual environment or conda environment.

Bash

pip install -r requirements.txt
(Note: The pipeline utilizes torchaudio and HuggingFace transformers. A CUDA-enabled GPU is recommended for the Adversarial Attack and TTS Synthesis).

⚙️ How to Run
Option A: The Automated Pipeline (Recommended)
You can run the entire pipeline from end-to-end using the master orchestrator. This script will sequentially trigger transcription, translation, voice synthesis, and the security evaluations.

Bash

python pipeline.py
Option B: Manual Execution
If you wish to test individual components of the pipeline, you can run the scripts in the following logical sequence from the root directory:

1. Preprocessing, Transcription & Biasing:

Bash

python Part_1_STT/denoise.py
python Part_1_STT/transcribe_biased.py
2. Phonetic Mapping & Translation:

Bash

python Part_2_Translation/hinglish_to_ipa.py
python Part_2_Translation/semantic_translator.py
3. Voice Cloning & Synthesis:

Bash

python Part_3_TTS/extract_embedding.py
python Part_3_TTS/prosody_dtw.py
python Part_3_TTS/synthesize_lrl.py
4. Security Evaluation:

Bash

python Part_4_Security/antispoof_classifier.py
python Part_4_Security/adversarial_attack.py
🛠️ Pipeline Architecture Details
Language ID (LID): Utilizes facebook/wav2vec2-large-xlsr-53 with a custom Bi-LSTM classification head.

Vocoder: Uses the WORLD vocoder (pyworld) to decouple synthetic speech into pitch (F0), spectral envelope, and aperiodicity to allow mathematical injection of dynamic time-warped reference prosody.

Denoising Engine: Leverages the DeepFilterNet3 framework for perceptual speech enhancement, utilizing deep learning to isolate the primary speaker's voice from complex classroom acoustics.

Adversarial Attacker: Replaces standard feature extractors with a custom PyTorch differentiable normalizer to allow the PGD algorithm to calculate gradient descent directly onto the raw audio waveform, preventing amplitude clipping.