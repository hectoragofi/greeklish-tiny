"""Pick the accent bonus on sentence data.

Clitics (στις, της, τις, δεν, θα) carry no tonos, so an accent bonus that helps
ordinary words can actively hurt them. Tuned on held-out sentences.
"""
import random, torch
from greeklish_tiny.data import load_sentences
from greeklish_tiny.mono import load_mono, encode_ctx, decode_constrained
from greeklish_tiny.vocab import strip_accents
from greeklish_tiny import phonology

model, lv = load_mono('checkpoints/mono_ctx.pt')
model.eval()
held = [s for i, s in enumerate(load_sentences()) if i % 10 == 3]
rng = random.Random(17)
cases = []
while len(cases) < 1500:
    sent = held[rng.randrange(len(held))]
    i = rng.randrange(len(sent))
    left = [phonology.greeklish(w, rng, typos=False) for w in sent[max(0, i - 2):i]]
    word = phonology.greeklish(sent[i], rng, typos=False)
    right = [phonology.greeklish(w, rng, typos=False) for w in sent[i + 1:i + 3]]
    cases.append((left, word, right, sent[i]))

lam = [0.0, 0.3, 0.6, 1.0, 1.4]
hits = {l: 0 for l in lam}
amb = {l: 0 for l in lam}
CLITIC = {'στης','στις','της','τις','τον','την','δεν','θα','να','με','σε','για','και','που','ως','το','τη','τι','η','οι'}
n_amb = 0
with torch.no_grad():
    for left, word, right, target in cases:
        ids, start, end = encode_ctx(left, word, right)
        logits = model(torch.tensor([ids])).float()[0, start:end]
        lp = torch.log_softmax(logits, -1)
        is_amb = strip_accents(target) in CLITIC
        n_amb += is_amb
        for l in lam:
            pred = decode_constrained(lp, lv, l)[0]
            hits[l] += pred == target
            if is_amb:
                amb[l] += pred == target
n = len(cases)
for l in lam:
    print(f'bonus {l:4.1f}  exact {hits[l]/n:6.2%}   clitics {amb[l]/max(1,n_amb):6.2%}  (n={n_amb})')
