# HiVES and Qwen constitution embeddings

Both embedding models received every complete document in the same format, without
a prefix. The document contains the title, summary, overview, criteria, and
guidelines. The vector of a document is the normalized output at the last token,
computed on a CPU in 32-bit precision without truncation. The distance is the
arccosine of the cosine similarity divided by pi.

HiVES-2 is the value embedding model of VALUEFLOW. The release lists a pooling
module without the configuration of the module. We therefore use for both models
the last-token pooling that the parent model Qwen3-Embedding specifies. The JSON
files record the model revisions and the token counts. The CSV files contain the
angular distances and cosine similarities of all pairs. The NPZ files contain the
normalized document vectors.

To repeat the computation, install PyTorch, NumPy, Transformers 4.57, and safetensors
in the local environment and run the following commands from the repository root.

```sh
PYTHONPATH=semantic/astra-anchors24-one-prompt python semantic/embeddings/embed.py hives /tmp/constitution-embeddings
PYTHONPATH=semantic/astra-anchors24-one-prompt python semantic/embeddings/embed.py qwen /tmp/constitution-embeddings
```
