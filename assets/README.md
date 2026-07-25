# Assets

## `tokenizer/`

A byte-pair-encoding vocabulary (`vocab.json`, `merges.txt`) trained on alloy descriptions
rather than on English.

**It is not used for any reported result.** Every number in
[`../docs/results.md`](../docs/results.md) comes from the stock `roberta-base` tokenizer,
because swapping the vocabulary discards the alignment between token ids and the pretrained
embedding matrix — which is the very thing the project is testing.

It is kept here for the ablation on the roadmap: a domain tokenizer paired with
masked-language-modelling pretraining from scratch, rather than fine-tuning from English
pretraining. To use it, point `paths.tokenizer` at this directory:

```yaml
paths:
  tokenizer: assets/tokenizer
```

Note that a fresh vocabulary means the embedding layer must be re-learned, so this only
makes sense in combination with the `pretrain` stage.
