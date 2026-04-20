import re
import eng_to_ipa as ipa
import epitran

class HinglishIPAMapper:
    def __init__(self):
        # Load the Hindi-Devanagari to IPA engine
        self.hindi_g2p = epitran.Epitran('hin-Deva')
        
        # TASK REQUIREMENT: Manual Mapping Layer
        # Standard tools often mispronounce highly technical terms.
        # We force the exact IPA pronunciation here.
        self.custom_technical_dict = {
            "stochastic": "stəˈkæstɪk",
            "cepstrum": "ˈsɛpstrəm",
            "spectrogram": "ˈspɛktrəˌgræm",
            "markov": "ˈmɑrkɔv",
            "viterbi": "vɪˈtɜrbi",
            "dtw": "di-ti-ˈdʌbəl-ju",
            "f0": "ɛf-zɪroʊ"
        }

    def convert_sentence(self, text):
        # Split the Whisper transcript into individual words
        words = text.split()
        ipa_sentence = []
        
        for word in words:
            # Strip punctuation for cleaner dictionary lookups
            clean_word = word.strip(".,!?()[]{}").lower()
            
            # RULE 1: Check the Custom Technical Dictionary
            if clean_word in self.custom_technical_dict:
                ipa_sentence.append(self.custom_technical_dict[clean_word])
                continue
                
            # RULE 2: Detect English (Latin characters)
            if re.search('[a-zA-Z]', word):
                english_ipa = ipa.convert(clean_word)
                # eng_to_ipa adds an asterisk * if it doesn't know the word.
                # We strip it out to keep the IPA string clean.
                ipa_sentence.append(english_ipa.replace('*', ''))
                
            # RULE 3: Detect Hindi (Devanagari characters)
            else:
                # We pass the original word (not clean_word) to preserve Hindi formatting
                hindi_ipa = self.hindi_g2p.transliterate(word)
                ipa_sentence.append(hindi_ipa)
                
        return " ".join(ipa_sentence)

# --- Test the Mapping Layer ---
if __name__ == "__main__":
    mapper = HinglishIPAMapper()
    
    # Let's test a hypothetical output from your Whisper model
    test_transcript = "इस signal का cepstrum और stochastic properties बहुत important हैं।"
    
    ipa_output = mapper.convert_sentence(test_transcript)
    print(f"IPA String: {ipa_output}")