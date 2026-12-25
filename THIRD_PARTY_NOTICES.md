# Third-party notices

## Qwenputer (MIT) — `src/circuit/`

`src/circuit/` (`graph.py`, `ir.py`, `prims.py`, `emit.py`, `dsl_lib.py`,
`gadgets.py`, `text.py`, `triton_exec.py`) is derived from
[Qwenputer](https://github.com/divagr18/qwenputer) at commit `0cab570`
(upstream `chipformer/q35/`, `chipformer/dsl/`, `chipformer/rv/`), with
RV32-specific logic removed.

```
MIT License

Copyright (c) 2026 Divyansh Agrawal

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

## Qwen3.5-0.8B

`work/qwen-base/config.json` and `tokenizer.json` come from the Qwen3.5-0.8B
release and are governed by its model license.  The base `model.safetensors`
is not redistributed; place it there to run the model-side paths.

## NeuroFabric

Everything else, including the compiled weights in `outputs/weights/`, is
NeuroFabric's own work under the Apache License 2.0 — see [LICENSE](LICENSE).
