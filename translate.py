# translate_full.py (improved)
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

EN_TO_HI = "Helsinki-NLP/opus-mt-en-hi"
HI_TO_EN = "Helsinki-NLP/opus-mt-hi-en"

def split_into_sentences(text):
    # simple sentence split on punctuation
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if s]

def make_chunks(sentences, max_chars=400):
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) + 1 <= max_chars:
            current = (current + " " + s).strip() if current else s
        else:
            chunks.append(current)
            current = s
    if current:
        chunks.append(current)
    return chunks

def translate_chunked(text, model, tokenizer, device):
    sentences = split_into_sentences(text)
    chunks = make_chunks(sentences, max_chars=400)
    translations = []
    for ch in chunks:
        inputs = tokenizer([ch], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_length=512, num_beams=4, early_stopping=True)
        translations.append(tokenizer.batch_decode(out, skip_special_tokens=True)[0])
    return " ".join(translations)

def load_models(direction, device):
    if direction == "en-hi":
        tokenizer = AutoTokenizer.from_pretrained(EN_TO_HI)
        model = AutoModelForSeq2SeqLM.from_pretrained(EN_TO_HI).to(device)
    else:
        tokenizer = AutoTokenizer.from_pretrained(HI_TO_EN)
        model = AutoModelForSeq2SeqLM.from_pretrained(HI_TO_EN).to(device)
    return model, tokenizer

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Choose mode: 1) English → Hindi    2) Hindi → English")
    mode = input("Enter 1 or 2 (default 1): ").strip() or "1"
    direction = "en-hi" if mode == "1" else "hi-en"
    print("Loading model... (will download weights first time)")
    model, tokenizer = load_models(direction, device)
    print("Ready. Type 'exit' to quit.\n")
    while True:
        text = input("Enter text: ").strip()
        if text.lower() in ("exit", "quit"):
            break
        if not text:
            continue
        try:
            output = translate_chunked(text, model, tokenizer, device)
            print("Translation:", output, "\n")
        except RuntimeError as e:
            # common runtime errors: OOM
            print("Runtime error (possibly OOM). Try shorter text, or run on CPU.")
            print(str(e))
        except Exception as e:
            print("Translation failed:", str(e))

if __name__ == "__main__":
    main()
