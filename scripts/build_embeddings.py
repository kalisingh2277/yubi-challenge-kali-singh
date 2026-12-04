"""Build the compact word-embedding asset shipped in src/voiceguard/resources/.

Source : GloVe 6B 100-d (Wikipedia 2014 + Gigaword 5), Pennington et al., Stanford NLP,
         released under the Open Data Commons Public Domain Dedication and License (PDDL).
Mirror : https://github.com/RaRe-Technologies/gensim-data/releases/tag/glove-wiki-gigaword-100
Output : glove100_40k.npz  - the 40,000 most frequent purely alphabetic words (GloVe files are
         frequency-ordered) plus a fixed list of Indian-lending terms, float16 vectors, and a
         1,024-way k-means cluster id per word (used as generalising "concept" tokens).
Vocabulary is chosen by corpus frequency only, never from the evaluation templates.

Usage  : python scripts/build_embeddings.py /path/to/glove-wiki-gigaword-100.gz
"""

import gzip
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

TOP_N = 40_000
DOMAIN = ["otp", "cvv", "upi", "emi", "emis", "cibil", "aadhaar", "aadhar", "pan", "kyc", "nbfc", "rbi",
          "ombudsman", "neft", "imps", "rtgs", "fir", "nach", "ecs", "dpd", "npa", "lakh", "lakhs", "crore",
          "rupees", "rupee", "chatbot", "voicebot", "netbanking"]


def main(src: str) -> None:
    keep_words, keep_vecs = [], []
    domain = set(DOMAIN)
    with gzip.open(src, "rt", encoding="utf-8") as fh:
        next(fh)  # gensim header: "<n> <dim>"
        for line in fh:
            word, *vals = line.rstrip().split(" ")
            if (len(keep_words) < TOP_N and word.isalpha()) or word in domain:
                keep_words.append(word)
                keep_vecs.append(np.asarray(vals, dtype=np.float32))
                domain.discard(word)
            if len(keep_words) >= TOP_N and not domain:
                break
    vecs = np.vstack(keep_vecs)
    unit = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
    km = MiniBatchKMeans(n_clusters=1024, random_state=0, n_init=3, batch_size=4096).fit(unit)
    out = Path(__file__).resolve().parents[1] / "src" / "voiceguard" / "resources" / "glove100_40k.npz"
    np.savez_compressed(out, words=np.array(keep_words), vectors=vecs.astype(np.float16),
                        clusters=km.labels_.astype(np.int16))
    print(f"wrote {out} ({len(keep_words)} words, {out.stat().st_size / 1e6:.1f} MB); missing domain terms: {sorted(domain)}")


if __name__ == "__main__":
    main(sys.argv[1])
