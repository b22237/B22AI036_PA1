import subprocess
import sys
import time
import os

class SpeechPipelineOrchestrator:
    def __init__(self):
        self.pipeline_steps = [
            {"name": "Task 1.3: DeepFilterNet Denoising", "script": "Part_1_STT/denoise.py"},
            {"name": "Part I: Constrained Biased Transcription", "script": "Part_1_STT/transcribe_biased.py"},
            {"name": "Part II: Hinglish to IPA Mapping", "script": "Part_2_Translation/hinglish_to_ipa.py"},
            {"name": "Part II: LRL Semantic Translation", "script": "Part_2_Translation/semantic_translator.py"},
            {"name": "Part III: Voice Embedding Extraction", "script": "Part_3_TTS/extract_embedding.py"},
            {"name": "Part III: Prosody Contour Extraction", "script": "Part_3_TTS/prosody_dtw.py"},
            {"name": "Part III: Zero-Shot LRL Synthesis", "script": "Part_3_TTS/synthesize_lrl.py"},
            {"name": "Part IV: LFCC Anti-Spoofing Evaluation", "script": "Part_4_Security/antispoof_classifier.py"},
            {"name": "Part IV: Iterative PGD Adversarial Attack", "script": "Part_4_Security/adversarial_attack.py"}
        ]
        

    def run_step(self, step_name, script_name):
        print(f"\n{'='*60}")
        print(f"🚀 INITIATING: {step_name}")
        print(f"📄 Executing: python {script_name}")
        print(f"{'='*60}\n")
        
        if not os.path.exists(script_name):
            print(f"❌ ERROR: Cannot find '{script_name}'. Ensure all files are in the same directory.")
            sys.exit(1)

        try:
            # Run the script and stream the output to the terminal in real-time
            process = subprocess.Popen(
                [sys.executable, script_name],
                stdout=sys.stdout,
                stderr=sys.stderr,
                text=True
            )
            process.communicate() # Wait for the script to finish
            
            if process.returncode != 0:
                print(f"\n❌ ERROR: Pipeline halted. '{script_name}' crashed with exit code {process.returncode}.")
                sys.exit(1)
                
        except Exception as e:
            print(f"\n❌ FATAL ERROR running {script_name}: {e}")
            sys.exit(1)

    def execute_full_pipeline(self):
        print("\n" + "#"*60)
        print("🎙️ MULTILINGUAL SPEECH PROCESSING & SECURITY PIPELINE")
        print("#"*60)
        
        start_time = time.time()
        
        for step in self.pipeline_steps:
            self.run_step(step["name"], step["script"])
            
        end_time = time.time()
        elapsed_minutes = (end_time - start_time) / 60
        
        print(f"\n{'#'*60}")
        print(f"✅ PIPELINE SUCCESSFULLY COMPLETED IN {elapsed_minutes:.2f} MINUTES!")
        print("Files Generated: final_cloned_lecture.wav, adversarial_audio_english.wav")
        print(f"{'#'*60}\n")

if __name__ == "__main__":
    orchestrator = SpeechPipelineOrchestrator()
    orchestrator.execute_full_pipeline()