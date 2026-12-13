# Greeklish -> Greek: tiny models vs the lookup table

Word-level regimes use held-out words (n=3000); sentence numbers use 2500 words from 3605 sentences never seen in training.

## One word at a time

| regime | system | exact (tonos included) | letters only |
|---|---|---|---|
| clean spellings | dictionary (el.txt style) | 77.1% | 78.5% |
| clean spellings | model: mono | 86.0% | 91.5% |
| clean spellings | model: seq2seq | 85.1% | 90.9% |
| with typos | dictionary (el.txt style) | 71.1% | 73.1% |
| with typos | model: mono | 82.1% | 87.1% |
| with typos | model: seq2seq | 82.6% | 88.7% |

## Inside a sentence (same words, with and without neighbours)

| input given to the model | exact | letters only | ambiguous function words (τη/τι, στις/στης, πως/πώς …) |
|---|---|---|---|
| dictionary (no context) | 64.6% | 83.7% | 65% of 220 |
| no context | 85.8% | 96.4% | 86% of 220 |
| left context only (live typing) | 94.7% | 98.2% | 95% of 220 |
| left + right context | 96.8% | 98.7% | 97% of 220 |

## What the misses look like (clean spellings)

| model | accent placed wrong | wrong letters | wrong length |
|---|---|---|---|
| mono | 39% | 30% | 31% |
| seq2seq | 39% | 28% | 33% |

## Latency (CPU, one word at a time, Python wrapper)

| model | median | p95 |
|---|---|---|
| mono | 6.04 ms | 13.41 ms |
| seq2seq | 58.79 ms | 204.23 ms |

## Sample conversions (word alone)

| model | typed | expected | output |
|---|---|---|---|
| mono | `koton` | κοτών | κοτών |
| mono | `ypodhilonete` | υποδηλώνεται | υποδηλώνετε ✗ |
| mono | `ksanakyrieumenou` | ξανακυριευμένου | ξανακυριευμένου |
| mono | `yperagapagane` | υπεραγαπάγανε | υπεραγαπάγανε |
| mono | `psighma` | ψήγμα | ψίημα ✗ |
| mono | `stuftike` | στυφτικέ | στύφτηκε ✗ |
| mono | `kubernhtikou` | κυβερνητικού | κυβερνητικού |
| mono | `kosmokalogheroi` | κοσμοκαλόγεροι | κοσμοκαλόγεροι |
| seq2seq | `koton` | κοτών | κοτών |
| seq2seq | `ypodhilonete` | υποδηλώνεται | υποδηλώνετε ✗ |
| seq2seq | `ksanakyrieumenou` | ξανακυριευμένου | ξανακυριευμένου |
| seq2seq | `yperagapagane` | υπεραγαπάγανε | υπεραγαπάγανε |
| seq2seq | `psighma` | ψήγμα | ψύγμα ✗ |
| seq2seq | `stuftike` | στυφτικέ | στυφτικέ |
| seq2seq | `kubernhtikou` | κυβερνητικού | κυβερνητικού |
| seq2seq | `kosmokalogheroi` | κοσμοκαλόγεροι | κοσμοκαλόγεροι |
