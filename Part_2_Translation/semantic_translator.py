import json
import re
import os

def translate_massive_transcript():
    corpus_path = "Part_2_Translation/lrl_corpus_500.json"
    input_transcript = "Part_1_STT/full_10min_transcript.txt"
    output_target = "Part_2_Translation/full_lecture_hindi.txt"

    if not os.path.exists(corpus_path):
        print("Dictionary not found. Run generate_500_corpus.py first.")
        return
    if not os.path.exists(input_transcript):
        print("Transcript not found. Run Part 1 first.")
        return

    with open(corpus_path, "r", encoding="utf-8") as f:
        lrl_dict = {k.lower(): v for k, v in json.load(f).items()}

    with open(input_transcript, "r", encoding="utf-8") as f:
        source_text = f.read()

    tokens = re.findall(r"[\w']+|[.,!?;।]", source_text)
    
    translated = []
    for token in tokens:
        if token.isalpha():
            low = token.lower()
            translated.append(lrl_dict.get(low, token))
        else:
            translated.append(token)

    final_text = re.sub(r'\s+([.,!?;।])', r'\1', " ".join(translated))

    with open(output_target, "w", encoding="utf-8") as f:
        f.write(final_text)
    print(f"Success! Target text saved to {output_target}")

if __name__ == "__main__":
    translate_massive_transcript()