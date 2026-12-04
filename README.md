> The project documentation is still a work in progress, come back soon!
# ComfyUI-VX-LLama
This repository features a lightweight node pack designed for low level communication with a local Llama.cpp router server.

## Features
* Lightweight, the pack sets out to provide the minimal building blocks for LLM experimentation.
* Memory management integration. Does not require any explicit unload nodes to free up VRAM, ComfyUI will automatically call the Llama.cpp /unload endpoint when it needs the space.
* Low-level message construction with support for reasoning and text prefill.
* Integrates with ComfyUIs native lists for batch operations.
* Multi-modal support, currently supports multiple Image and Text content blocks. 
* Support for in-graph jinja Tool definitions. With parallel and sequential tool calling.

## Demonstration


> More information to come!