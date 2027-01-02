# Third-party notices

This file is distributed with the container image of FastAPI Niche Assistant. It covers the
third-party material that the image includes in addition to its Python packages, and the
model weights that the service uses. The base image, `python:3.11-slim`, is not covered
here.

| Material | License | Where it is |
| --- | --- | --- |
| [llama.cpp and ggml](#llamacpp-and-ggml) | MIT | Compiled into the `llama-cpp-python` wheel |
| [FastAPI documentation](#fastapi-documentation) | MIT | `/models/rag_index` in the image, `data/fastapi_qa_train.jsonl` in the repository |
| [bge-small-en-v1.5](#bge-small-en-v15-embedding-model) | MIT | `/models/fastembed` in the image |
| [Qwen model weights](#qwen-model-weights) | Apache-2.0 | Only in an image built with `BAKE_MODEL=true` |
| [TinyLlama model weights](#tinyllama-model-weights-earlier-releases) | Apache-2.0 | Only in an image of an earlier release built with `BAKE_MODEL=true` |

Two kinds of software have their notices elsewhere:

- the Python packages installed from `requirements/serve.txt`, in the `dist-info` directory
  of each package;
- the npm packages in the web UI, in `THIRD_PARTY_NOTICES.txt`, which is generated at build
  time and served with it.

The full inventory, and how each license was verified, is in the [license
audit](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/blob/main/docs/legal/LICENSE_AUDIT.md)
(`docs/legal/LICENSE_AUDIT.md`).

## llama.cpp and ggml

Compiled into the `llama-cpp-python` wheel. Source: https://github.com/ggml-org/llama.cpp

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## FastAPI documentation

Source: https://github.com/fastapi/fastapi

- **In the image:** the documentation index (`/models/rag_index`) contains passages of it,
  at the tag named in `/models/rag_index/meta.json`.
- **In the repository:** the rows of `data/fastapi_qa_train.jsonl` were written from it at
  version 0.168.4. Their answers follow its examples, and the rows with documentation in
  `input` contain excerpts of it.

```text
The MIT License (MIT)

Copyright (c) 2018 Sebastián Ramírez

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## bge-small-en-v1.5 embedding model

`Qdrant/bge-small-en-v1.5-onnx-Q`, the quantized ONNX export of `BAAI/bge-small-en-v1.5` by
the Beijing Academy of Artificial Intelligence. It is in the image for the documentation
search (`/models/fastembed`).

Both model repositories declare the MIT license in their model cards and include no license
file, so the standard MIT text is reproduced:

```text
MIT License

Copyright (c) BAAI (Beijing Academy of Artificial Intelligence)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Qwen model weights

Licensed under the Apache License, Version 2.0: https://www.apache.org/licenses/LICENSE-2.0

| Weights | Origin |
| --- | --- |
| `model-Q4_K_M.gguf` from `syed-waleed-ahmed/fastapi-assistant-gguf`, the deployed release `v2026.11.14-72d6b37` | A LoRA fine-tune of `Qwen/Qwen2.5-Coder-1.5B-Instruct` by the Qwen team, Alibaba Cloud. The NOTICE in its Hub repositories attributes the base model and describes the modifications. |
| `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` from `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF`, used when no release is configured | By the Qwen team, Alibaba Cloud |

The image does not include them by default: the service downloads the file when it starts.
An image built with `BAKE_MODEL=true` redistributes the weights under that license, and must
carry the license text and the attribution.

## TinyLlama model weights (earlier releases)

Licensed under the Apache License, Version 2.0: https://www.apache.org/licenses/LICENSE-2.0

The releases up to `v2026.11.13-2b04940` were based on `TinyLlama/TinyLlama-1.1B-Chat-v1.0`:

- the base release served `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF`, a quantization of it;
- `v2026.11.13-2b04940` is a LoRA fine-tune of it.

The image does not include them by default. An image built with `BAKE_MODEL=true` for one of
these releases redistributes its weights under that license.
