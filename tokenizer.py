"""Baseline tokenizer: raw UTF-8 bytes, vocab of 256. Simple, never fails on
unseen text — and treats a Devanagari character as 3 tokens. Think about
what that does to your model's context window and your token budget on the
Hindi part of the corpus.

You may replace this with anything you train ON THE PROVIDED CORPUS ONLY
(e.g., BPE), as long as:
  1. it can encode ARBITRARY UTF-8 text (byte-level fallback) and it is
     LOSSLESS: decode(encode(text)) == text, exactly. The scorer and the
     graders both verify this round-trip — a lossy tokenizer makes bpb
     meaningless and disqualifies the run.
  2. this file keeps exposing:  load() -> tokenizer object with
     .encode(str) -> list[int], .decode(list[int]) -> str, .vocab_size.
     train.py and evaluate.py call load() with NO arguments — keep any
     extra parameters optional.
  3. anything it needs is saved under your submission folder and loaded by
     load() with no internet. Grading runs with cwd = your folder; resolve
     saved files relative to __file__ to be safe.
"""
import json
import os

class CharTokenizer:
    def __init__(self):
        self.vocab_size = 256
        self.char_to_id = {}
        self.id_to_char = {}

    def train(self, text):
        # Find unique characters in the text
        unique_chars = sorted(list(set(text)))
        self.vocab_size = 256
        for ch in unique_chars:
            # Only assign new tokens to multi-byte characters (like Hindi)
            if len(ch.encode("utf-8")) > 1:
                self.char_to_id[ch] = self.vocab_size
                self.id_to_char[self.vocab_size] = ch
                self.vocab_size += 1

    def encode(self, text):
        ids = []
        for ch in text:
            if ch in self.char_to_id:
                ids.append(self.char_to_id[ch])
            else:
                # Fallback to standard bytes
                ids.extend(list(ch.encode("utf-8")))
        return ids

    def decode(self, ids):
        b_list = []
        for i in ids:
            if i in self.id_to_char:
                b_list.extend(list(self.id_to_char[i].encode("utf-8")))
            else:
                b_list.append(i)
        return bytes(b_list).decode("utf-8", errors="replace")

def load(path=None):
    """Return the tokenizer used by evaluate.py."""
    tok = CharTokenizer()
    # Resolve saved files relative to __file__ to be safe
    vocab_path = os.path.join(os.path.dirname(__file__), "char_vocab.json")
    
    if not os.path.exists(vocab_path):
        print("Training new Character Tokenizer on corpus...")
        corpus_path = os.path.join(os.path.dirname(__file__), "..", "data", "train_corpus.txt")
        text = open(corpus_path, encoding="utf-8").read()
        tok.train(text)
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump({"char_to_id": tok.char_to_id}, f)
    else:
        with open(vocab_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            tok.char_to_id = data["char_to_id"]
            tok.vocab_size = 256 + len(tok.char_to_id)
            # Rebuild reverse mapping
            tok.id_to_char = {int(v): k for k, v in tok.char_to_id.items()}
            
    return tok