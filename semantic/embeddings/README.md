# HiVES and Qwen constitution embeddings

Both encoders received each complete document in the same unprefixed format
containing title, summary, overview, criteria, and guidelines. A single
untruncated CPU float32 forward pass produced a last-content-token vector,
followed by L2 normalization. The distance is the arccosine of cosine
similarity divided by pi.

HiVES-2 is the VALUEFLOW value embedding checkpoint. The release lists a
pooling module and omits its configuration, so the same last-token pooling
specified by its Qwen3-Embedding parent is used for both encoders. Each
set's JSON files record the model revisions and token counts. CSVs contain
the pairwise angular distances and cosine similarities. NPZ files contain
the normalized document vectors.

To rerun an encoder, install PyTorch, NumPy, Transformers 4.57, and safetensors
in the local environment and run the following from the repository root.

```sh
PYTHONPATH=semantic/astra-anchors24-one-prompt python semantic/embeddings/embed.py hives /tmp/constitution-embeddings
PYTHONPATH=semantic/astra-anchors24-one-prompt python semantic/embeddings/embed.py qwen /tmp/constitution-embeddings
```
