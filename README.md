# ComfyUI-VX-LLama

> [!WARNING]
> **Work in progress.** This is an early code drop: the code is rough, documentation is incomplete, and nodes, inputs and behaviour may change without notice. Expect breaking changes.

A lightweight ComfyUI node pack with tool support for low-level communication with a local [llama.cpp](https://github.com/ggml-org/llama.cpp) server in router mode. It aims to provide the minimal building blocks for LLM experimentation.

## Features

- **Automatic VRAM management:** no unload nodes needed. ComfyUI calls llama.cpp's `/unload` endpoint when it needs the memory.
- **Low-level message construction:** with support for reasoning and text prefill.
- **Native lists:** list inputs and outputs, so you can process messages and tools with native list nodes and map with native nodes.
- **Multimodal input:** currently supports multiple image and text content blocks.
- **Tool calling:** define Jinja tools in the graph, with parallel and sequential calls.
- **Stream preview:** a separate, optional node. Accumulates the response for native loops.

## Demo

https://github.com/user-attachments/assets/a2ab081d-5036-49ba-b040-7015d91078e0

## Getting started

1. Clone this repository into `ComfyUI/custom_nodes/`.
2. Start a llama.cpp server in router mode.
3. Restart ComfyUI.
