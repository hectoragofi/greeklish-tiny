"""Pick the accent bonus for the constrained (Viterbi) decode, on words alone.

Plain argmax under-accents because most characters are unaccented; the DP
enforces at most one tonos per word and lets the accent land where the model
believes it belongs. ``tune_ctx.py`` does the same on sentence data.

    python tune_decode.py --checkpoint checkpoints/mono_ctx.pt
"""
import random, torch
from greeklish_tiny import phonology
from greeklish_tiny.data import load_lexicon, split_words
from greeklish_tiny.mono import load_mono, encode_mono_src, decode_constrained
from greeklish_tiny.vocab import strip_accents

import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", default="checkpoints/mono_ctx.pt")
cli = ap.parse_args()
model, lv = load_mono(cli.checkpoint)
model.eval()
_, val = split_words(load_lexicon())
rng = random.Random(11)
pairs = [(phonology.greeklish(w, rng, typos=False), w) for w in rng.sample(val, 3000)]

def plain(lp):
    t = ''.join(lv.labels[int(lp[i].argmax())] for i in range(lp.size(0)))
    return t[:-1] + 'ς' if t.endswith('σ') else t

lams = [None, 0.6, 1.0, 1.4, 1.8]
score = {l: 0 for l in lams}
letters = {l: 0 for l in lams}
with torch.no_grad():
    for sp, target in pairs:
        ids = encode_mono_src(sp)
        lp = torch.log_softmax(model(torch.tensor([ids])).float(), -1)[0, :len(ids)]
        for lam in lams:
            pred = plain(lp) if lam is None else decode_constrained(lp, lv, lam)[0]
            score[lam] += pred == target
            letters[lam] += strip_accents(pred) == strip_accents(target)
n = len(pairs)
for lam in lams:
    tag = 'plain argmax' if lam is None else f'viterbi λ={lam}'
    print(f'{tag:16s} exact {score[lam]/n:6.2%}  letters {letters[lam]/n:6.2%}')
