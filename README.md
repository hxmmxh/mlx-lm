## MLX LM 

MLX LM is a Python package for generating text and fine-tuning large language
models on Apple silicon with MLX.

Some key features include:

* Integration with the Hugging Face Hub to easily use thousands of LLMs with a
  single command. 
* Support for quantizing and uploading models to the Hugging Face Hub.
* [Low-rank and full model
  fine-tuning](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
  with support for quantized models.
* Distributed inference and fine-tuning with `mx.distributed`

The easiest way to get started is to install the `mlx-lm` package:

**With `pip`**:

```sh
pip install mlx-lm
```

**With `conda`**:

```sh
conda install -c conda-forge mlx-lm
```

### Quick Start

To generate text with an LLM use:

```bash
mlx_lm.generate --prompt "How tall is Mt Everest?"
```

To chat with an LLM use:

```bash
mlx_lm.chat
```

This will give you a chat REPL that you can use to interact with the LLM. The
chat context is preserved during the lifetime of the REPL.

Commands in `mlx-lm` typically take command line options which let you specify
the model, sampling parameters, and more. Use `-h` to see a list of available
options for a command, e.g.:

```bash
mlx_lm.generate -h
```

The default model for generation and chat is
`mlx-community/Llama-3.2-3B-Instruct-4bit`.  You can specify any MLX-compatible
model with the `--model` flag. Thousands are available in the
[MLX Community](https://huggingface.co/mlx-community) Hugging Face
organization.

### Spark X3 CED prefill

Single-prompt generation defaults to `tail`. After the shared KV source, the
model rebuilds each sliding window from the last window of prompt tokens,
including the final prompt token. If the prefill step is smaller than the
window, the model processes all chunks in order.

For pretraining checkpoints, set `"ced_prefill_mode": "layerwise"` in the
model's `config.json` to process every prompt token through all layers.
Both modes share global KV and QSA index keys. Each sliding layer keeps
its own KV cache.

In Python, override the mode when loading the model with
`mlx_lm.load(path, model_config={"ced_prefill_mode": "layerwise"})`.

Spark X3 automatically uses fused sparse attention for eligible single-prompt
prefill chunks on supported GPUs. This requires at least 512 query rows and
more than 4,096 unquantized KV tokens. Other sparse prefill chunks use masked
attention. Differences in floating-point operation order can change generated
tokens.

#### Native Hulk2 4B QSA checkpoints

Load the original checkpoint directly. The loader uses each layer's weight
names to select the MLP and QSA projections independently. It does not need
`hulk2_config`. Text layers use FP32 residuals and tanh GELU. The loader
converts older QSA norm scales to FP32 offsets.

`vision_config` enables the vision tower, which uses exact GELU and a two-frame
projection. For 16×16 RGB patches, the projection requires 1536 input features.
For text-only inference with older 768-feature single-frame weights, use
`mlx_lm.load(path, model_config={"vision_config": None})` to skip the vision tower.

For a pretraining checkpoint, set `ced_prefill_mode` to `layerwise` in
`config.json`, use a completion prompt and disable the chat template.

```bash
python -m mlx_lm generate --model /path/to/4b_qsa_iter_100_1216 \
    --ignore-chat-template --temp 0 \
    --image /path/to/temple.jpg --max-tokens 24 \
    --prompt '<｜start▁of▁sentence｜><｜vision▁start｜><｜image▁pad｜><｜vision▁end｜>问题：图中所示建筑名称为？\n答案：'
```

For text, omit `--image` and the vision markers. For one or more still
images, install Pillow and use one image marker per image. If the prompt
contains no markers, the processor inserts them at the start, after the
optional beginning-of-sequence token. Image prompts need a fresh cache so
the image coordinates stay with their embeddings during prefill and decode.
The CLI applies EXIF orientation before processing images.

The Spark3 processor accepts grayscale files, PIL images, and NumPy or MLX
arrays with shape `[H, W]`, `[H, W, 1]` or `[1, H, W]`. It uses channels last
for ambiguous shapes. For a channels-first float image in [0, 1], call
`processor(text, images=image, images_kwargs={"input_data_format": "channels_first", "do_rescale": False})`.

During inference, the vision tower reuses absolute position and RoPE tables
for matching patch grids. It keeps up to 8 grids and 32 MiB per tower.
Image features are computed separately for each input. Call
`model.model.vision_tower.clear_position_cache()` to release the tables or after
in-place changes to the position weights.

Use `save_prompt_cache` and `load_prompt_cache` for text continuation.
Spark3 stores unfinished CED windows and image coordinates in a standard
`ArraysCache` entry. Ordinary text caches need no conversion.

To migrate a file saved with the earlier four-field `Spark3Cache` format,
write a new file before loading it. Rebuild image caches that never stored
three-axis positions from the original images and prompt.

```python
from mlx_lm.models.spark3.convert_cache import convert_prompt_cache

convert_prompt_cache("legacy.safetensors", "prompt.safetensors")
```

The default `mlx_lm.convert` quantization policy preserves the vision tower,
attention gates, and QSA projections at model precision. Native QSA norm
offsets stay in FP32. The converted model retains its vision configuration.

```python
import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.processors import load_processor

model, tokenizer, config = load(
    "/path/to/4b_qsa_iter_100_1216",
    model_config={"ced_prefill_mode": "layerwise"},
    return_config=True,
)
processor = load_processor(config)
prompt, media = processor(
    "<｜start▁of▁sentence｜>问题：图中所示建筑名称为？\n答案：",
    images=["/path/to/temple.jpg"],
)
ids = mx.array(tokenizer.encode(prompt, add_special_tokens=False))
inputs = model.prepare_image_prompt(ids, **media)
print(generate(model, tokenizer, ids, max_tokens=24, **inputs))
```

### Python API

You can use `mlx-lm` as a module:

```python
from mlx_lm import load, generate

model, tokenizer = load("mlx-community/Mistral-7B-Instruct-v0.3-4bit")

prompt = "Write a story about Einstein"

messages = [{"role": "user", "content": prompt}]
prompt = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True,
)

text = generate(model, tokenizer, prompt=prompt, verbose=True)
```

To see a description of all the arguments you can do:

```
>>> help(generate)
```

Check out the [generation
example](https://github.com/ml-explore/mlx-lm/tree/main/examples/generate_response.py)
to see how to use the API in more detail. Check out the [batch generation
example](https://github.com/ml-explore/mlx-lm/tree/main/examples/batch_generate_response.py)
to see how to efficiently generate continuations for a batch of prompts.

The `mlx-lm` package also comes with functionality to quantize and optionally
upload models to the Hugging Face Hub.

You can convert models using the Python API:

```python
from mlx_lm import convert

repo = "mistralai/Mistral-7B-Instruct-v0.3"
upload_repo = "mlx-community/My-Mistral-7B-Instruct-v0.3-4bit"

convert(repo, quantize=True, upload_repo=upload_repo)
```

This will generate a 4-bit quantized Mistral 7B and upload it to the repo
`mlx-community/My-Mistral-7B-Instruct-v0.3-4bit`. It will also save the
converted model in the path `mlx_model` by default.

To see a description of all the arguments you can do:

```
>>> help(convert)
```

#### Streaming

For streaming generation, use the `stream_generate` function. This yields
a generation response object.

For example,

```python
from mlx_lm import load, stream_generate

repo = "mlx-community/Mistral-7B-Instruct-v0.3-4bit"
model, tokenizer = load(repo)

prompt = "Write a story about Einstein"

messages = [{"role": "user", "content": prompt}]
prompt = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True,
)

for response in stream_generate(model, tokenizer, prompt, max_tokens=512):
    print(response.text, end="", flush=True)
print()
```

#### Sampling

The `generate` and `stream_generate` functions accept `sampler` and
`logits_processors` keyword arguments. A sampler is any callable which accepts
a possibly batched logits array and returns an array of sampled tokens.  The
`logits_processors` must be a list of callables which take the token history
and current logits as input and return the processed logits. The logits
processors are applied in order.

Some standard sampling functions and logits processors are provided in
`mlx_lm.sample_utils`.

### Command Line

You can also use `mlx-lm` from the command line with:

```
mlx_lm.generate --model mistralai/Mistral-7B-Instruct-v0.3 --prompt "hello"
```

This will download a Mistral 7B model from the Hugging Face Hub and generate
text using the given prompt.

For a full list of options run:

```
mlx_lm.generate --help
```

To quantize a model from the command line run:

```
mlx_lm.convert --model mistralai/Mistral-7B-Instruct-v0.3 -q
```

For more options run:

```
mlx_lm.convert --help
```

You can upload new models to Hugging Face by specifying `--upload-repo` to
`convert`. For example, to upload a quantized Mistral-7B model to the
[MLX Hugging Face community](https://huggingface.co/mlx-community) you can do:

```
mlx_lm.convert \
    --model mistralai/Mistral-7B-Instruct-v0.3 \
    -q \
    --upload-repo mlx-community/my-4bit-mistral
```

Models can also be converted and quantized directly in the
[mlx-my-repo](https://huggingface.co/spaces/mlx-community/mlx-my-repo) Hugging
Face Space.

### Long Prompts and Generations 

`mlx-lm` has some tools to scale efficiently to long prompts and generations:

- A rotating fixed-size key-value cache.
- Prompt caching
- A configurable prefill step size

To use the rotating key-value cache pass the argument `--max-kv-size n` where
`n` can be any integer. Smaller values like `512` will use very little RAM but
result in worse quality. Larger values like `4096` or higher will use more RAM
but have better quality.

Long prompts are read in steps, and the step size sets how many prompt tokens
are processed at once. Smaller steps use less peak memory while the prompt is
read, at some cost to prompt processing speed. To change it pass
`--prefill-step-size n`. The default is `2048`, and `mlx_lm.generate`,
`mlx_lm.chat`, `mlx_lm.server` and `mlx_lm.benchmark` all accept it.

Caching prompts can substantially speedup reusing the same long context with
different queries. To cache a prompt use `mlx_lm.cache_prompt`. For example:

```bash
cat prompt.txt | mlx_lm.cache_prompt \
  --model mistralai/Mistral-7B-Instruct-v0.3 \
  --prompt - \
  --prompt-cache-file mistral_prompt.safetensors
``` 

Then use the cached prompt with `mlx_lm.generate`:

```
mlx_lm.generate \
    --prompt-cache-file mistral_prompt.safetensors \
    --prompt "\nSummarize the above text."
```

The cached prompt is treated as a prefix to the supplied prompt. Also notice
when using a cached prompt, the model to use is read from the cache and need
not be supplied explicitly.

Prompt caching can also be used in the Python API in order to avoid
recomputing the prompt. This is useful in multi-turn dialogues or across
requests that use the same context. See the
[example](https://github.com/ml-explore/mlx-lm/blob/main/examples/chat.py)
for more usage details.

### Supported Models

`mlx-lm` supports thousands of LLMs available on the Hugging Face Hub. If the
model you want to run is not supported, file an
[issue](https://github.com/ml-explore/mlx-lm/issues/new) or better yet, submit
a pull request. Many supported models are available in various quantization
formats in the [MLX Community](https://huggingface.co/mlx-community) Hugging
Face organization.

For some models the tokenizer may require you to enable the `trust_remote_code`
option. You can do this by passing `--trust-remote-code` in the command line.
If you don't specify the flag explicitly, you will be prompted to trust remote
code in the terminal when running the model. 

Tokenizer options can also be set in the Python API. For example:

```python
model, tokenizer = load(
    "qwen/Qwen-7B",
    tokenizer_config={"eos_token": "<|endoftext|>", "trust_remote_code": True},
)
```

#### Models from Other Packages

> [!NOTE]
> Plug-ins are experimental. Their API can change from one release to the next.

An installed project can add models and tool parsers with entry points:

```toml
[project.entry-points."mlx_lm.models"]
my_model = "my_lm.model:Model"

[project.entry-points."mlx_lm.tool_parsers"]
my_parser = "my_lm.tool_parser:ToolParser"
```

The name is the `model_type` or `tool_parser_type`; built-in names win. A model
is an `nn.Module` like the built-in ones, with `model_args = ModelArgs` in the
class body, where `ModelArgs.from_dict(config)` makes its arguments from
`config.json`. A tool parser has `tool_call_start`, `tool_call_end` and
`parse_tool_call(text, tools)`, a `@staticmethod` in a class, which returns
`{"name": ..., "arguments": {...}}` or a list of them.

A checkpoint sets its tool parser and thinking markers in
`tokenizer_config.json` with `tool_parser_type`, `think_start` and `think_end`.

`mlx_lm plugin list` shows the plug-ins of each project, and an error under each
one that mlx-lm cannot use, for example because a built-in has the same name.

### Large Models

> [!NOTE]
    This requires macOS 15.0 or higher to work.

Models which are large relative to the total RAM available on the machine can
be slow. `mlx-lm` will attempt to make them faster by wiring the memory
occupied by the model and cache. This requires macOS 15 or higher to
work.

If you see the following warning message:

> [WARNING] Generating with a model that requires ...

then the model will likely be slow on the given machine. If the model fits in
RAM then it can often be sped up by increasing the system wired memory limit.
To increase the limit, set the following `sysctl`:

```bash
sudo sysctl iogpu.wired_limit_mb=N
```

The value `N` should be larger than the size of the model in megabytes but
smaller than the memory size of the machine.
