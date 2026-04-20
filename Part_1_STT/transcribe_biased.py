import torch
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration, LogitsProcessorList, LogitsProcessor

# 1. Load the pre-trained Whisper-v3 model
print("Loading Whisper-v3...")
processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3")

device = "cuda:0" if torch.cuda.is_available() else "cpu"
model.to(device)

# 2. Build the Smarter Logit Bias Processor
class SyllabusBiasProcessor(LogitsProcessor):
    def __init__(self, tokenizer, terms, bias_value=3.0): 
        self.bias_value = bias_value
        self.target_token_ids = []
        
        for term in terms:
            tokens = tokenizer.encode(" " + term, add_special_tokens=False) + \
                     tokenizer.encode(term, add_special_tokens=False)
            
            for t in tokens:
                if len(tokenizer.decode([t]).strip()) > 2:
                    self.target_token_ids.append(t)
        
        self.target_token_ids = list(set(self.target_token_ids))
        print(f"Tracking {len(self.target_token_ids)} safe technical tokens for bias.")

    def __call__(self, input_ids, scores):
        for token_id in self.target_token_ids:
            scores[:, token_id] += self.bias_value
        return scores

# List of terms from your Speech Course Syllabus
syllabus_terms = ["stochastic", "cepstrum", "spectrogram", "Markov", "Viterbi", "DTW"]
custom_bias = SyllabusBiasProcessor(processor.tokenizer, syllabus_terms, bias_value=3.0)
logits_processor = LogitsProcessorList([custom_bias])

# 3. Load your FULL 10-Minute Clean Audio
print("Loading audio file...")
audio_path = "Part_1_STT/final_ready_segment.wav"

# Removed offset and duration limit to load the entire file
speech_array, sampling_rate = librosa.load(audio_path, sr=16000)

# 4. Process in 30-Second Chunks (Whisper's Maximum Receptive Field)
print("Transcribing audio in 30-second chunks...")
chunk_duration_s = 30.0
chunk_samples = int(chunk_duration_s * sampling_rate)

full_transcript = ""

# Loop through the massive audio array
for i in range(0, len(speech_array), chunk_samples):
    chunk = speech_array[i:i + chunk_samples]
    
    # Process audio and cast to model's exact data type
    inputs = processor(chunk, sampling_rate=16000, return_tensors="pt")
    input_features = inputs.input_features.to(device, dtype=model.dtype)

    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,                    
            logits_processor=logits_processor, 
            num_beams=5,                       
            task="transcribe"
        )

    # Decode the tokens back to text
    chunk_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    full_transcript += chunk_text + " "
    
    current_chunk = (i // chunk_samples) + 1
    total_chunks = (len(speech_array) // chunk_samples) + 1
    print(f"Processed chunk {current_chunk}/{total_chunks}")

print("\n=== FINAL 10-MINUTE TRANSCRIPT ===")
print(full_transcript)

# Save the massive transcript to a file
with open("Part_1_STT/full_10min_transcript.txt", "w", encoding="utf-8") as f:
    f.write(full_transcript.strip())
print(f"\nSaved full transcript to 'Part_1_STT/full_10min_transcript.txt'")