# Data Card — Synthetic Contract Document Corpus

## Summary

`data/contracts.csv` is a deterministic, synthetic corpus of 3,000 contract documents across six document types built for NLP experiments. It contains no real contracts, no client data, no privileged material and no personally identifiable information.

## Generation

```bash
python scripts/build_dataset.py --train-per-document 400 --test-per-document 100 --seed 42
```

The generator in `src/generator.py` combines:

- Six document-specific sentence banks covering confidentiality, termination, indemnification, governing law, payment terms and limitation of liability
- Slot vocabularies for parties, defined terms, notice periods, interest rates, dollar amounts, states, counties and claim descriptions
- Three to four sentences per document, optional shared drafting tails and section numbering
- 3% random label noise across supported document types
- A shuffled final order with stable `E00000` document IDs

The split is fixed per document type before shuffling: 2,400 train / 600 test.

## Schema

| Column | Type | Description |
| --- | --- | --- |
| `document_id` | string | `E00000`-style identifier |
| `text` | string | contract document body |
| `word_count` | integer | word-like tokens |
| `sentence_count` | integer | non-empty segments split on `.`, `!`, `?` |
| `field_count` | integer | quoted defined terms such as `"Confidential Information"` |
| `amount_count` | integer | occurrences of `shall`, `must`, `agrees to`, `is required to`, `may not`, `will not` |
| `date_count` | integer | dollar amounts such as `$25,000` |
| `identifier_count` | integer | `Section`, `Article`, `Schedule` or `Exhibit` references |
| `document` | string | one of `confidentiality`, `termination`, `indemnification`, `governing_law`, `payment_terms`, `limitation_of_liability` |
| `split` | string | `train` or `test` |

## Validation

`src/data.py` rejects:

- missing file or missing columns
- splits other than `train` / `test`
- unsupported document codes
- missing feature values
- blank contract documents
- empty train or test partitions
- a split that misses any supported document type

## Privacy

No real contract, party name, signature, address, account number, client identifier or privileged communication is present. Templates and vocabulary banks were authored for this repository.

## Known biases

- Templates are repetitive and every document follows a similar structure, so messy formatting, exhibits and multi-document cross-references are absent.
- Document vocabularies are disjoint and strongly cue the label; real contracts mix document types and rely heavily on context and defined-term schedules.
- The 3% random noise is uniform; real ambiguity clusters around hybrid documents and negotiated compromises.
- Numeric signals are document-dependent by design and are derived from regex heuristics, not lawyer review.
- No governing-law variation beyond U.S. states, no civil-law jurisdictions and no non-English contracts are modelled.

## Appropriate use

Pipeline validation, regression testing, demos and teaching. Not suitable for estimating real contract-review accuracy, and not suitable for legal advice or contract execution decisions.
