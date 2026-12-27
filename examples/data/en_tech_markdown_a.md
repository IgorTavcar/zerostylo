---
title: Streaming Feature Pipeline
version: 1.0
---

# Overview

This guide summarizes a deterministic, zero-dependency pipeline for extracting stylometric features from raw text corpora.

## Key Design Goals

- Deterministic output across platforms and Python versions
- Zero external NLP taggers, parsers, or pretrained language models
- Parallel execution across CPU cores with predictable memory usage
- Built-in normalization for Markdown, RST, and noisy social text

```python
import zerostylo

clean = zerostylo.normalize_structured_text(raw_markdown)
track_a, track_b = zerostylo.extract_ai_distill_batch([clean])
```

## Notes

See the [API reference](https://example.org/docs) for parameter details, and keep `min_sents=5` when scoring short documents.
