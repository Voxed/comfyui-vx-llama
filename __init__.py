import json
import logging
import time
import weakref
from dataclasses import dataclass, replace
import io as sys_io

import requests
import tiktoken
import torch
from comfy_api.latest import ComfyExtension, io
from PIL import Image
import base64
import numpy as np

import comfy.model_management as mm
from comfy.model_patcher import ModelPatcher
from server import PromptServer

WEB_DIRECTORY = "./web"

CATEGORY = "vx/llama"
MB = 1024 * 1024

log = logging.getLogger("vx-llama") 

def server_ok(r: requests.Response) -> requests.Response:
    if not r.ok:
        raise RuntimeError(
            f"llama-server {r.request.method} {r.url} -> {r.status_code}: {r.text}"
        )
    return r


# =====================================================================
# Llama.cpp Router API
# =====================================================================

def base_url(ip: str) -> str:
    ip = ip.strip().rstrip("/")
    return ip if ip.startswith(("http://", "https://")) else f"http://{ip}"


def llama_loaded(url: str, model_id: str) -> bool:
    r = requests.get(f"{url}/models", timeout=30)
    server_ok(r)
    return any(
        m.get("id") == model_id and m.get("status", {}).get("value") == "loaded"
        for m in r.json().get("data", [])
    )


def llama_unload(url: str, model_id: str) -> None:
    if not llama_loaded(url, model_id):
        return
    server_ok(requests.post(f"{url}/models/unload", json={"model": model_id}, timeout=120))
    deadline = time.monotonic() + 60
    while llama_loaded(url, model_id):
        if time.monotonic() > deadline:
            raise RuntimeError(f"llama router still reports '{model_id}' loaded after unload")
        time.sleep(0.25)


def _release_quiet(url: str, model_id: str, state: dict) -> None:
    if not state["active"]:
        return
    try:
        llama_unload(url, model_id)
    except Exception:
        log.exception("failed to unload '%s' from %s", model_id, url)


# =====================================================================
# Making ComfyUI's memory manager aware of the llama router model
# =====================================================================

class LlamaServer(torch.nn.Module):
    """Placeholder module; ComfyUI wants something to track and weakref."""

    def __init__(self, device):
        super().__init__()
        self.device = device
        self.model_loaded_weight_memory = 0
        self.lowvram_patch_counter = 0


_patchers = weakref.WeakValueDictionary()  # (url, model_id) -> patcher


class VxLlamaModelPatcher(ModelPatcher):
    def __init__(self, server_url, model_id, size):
        device = mm.get_torch_device()
        super().__init__(
            LlamaServer(device),
            load_device=device,
            offload_device=torch.device("cpu"),
            size=size,
        )
        self.server_url = server_url
        self.model_id = model_id
        self._size = size
        self._state = {"active": False}  # True while ComfyUI believes the model holds VRAM
        weakref.finalize(self, _release_quiet, server_url, model_id, self._state)

    @classmethod
    def get(cls, server_url, model_id, size):
        key = (server_url, model_id)
        patcher = _patchers.get(key)
        if patcher is None:
            patcher = _patchers[key] = cls(server_url, model_id, size)
        else:
            patcher._size = size
        return patcher

    def model_size(self):
        return self._size

    def loaded_size(self):
        return self._size if self._state["active"] else 0

    def lowvram_patch_counter(self):
        return 0

    def current_loaded_device(self):
        return self.load_device

    def model_dtype(self):
        return torch.float16

    def clone(self, *args, **kwargs):
        return self 

    def load(self, *args, **kwargs):
        self._state["active"] = True
        return self.model

    def partially_load(self, *args, **kwargs):
        self._state["active"] = True
        return 0


    def unload(self):
        if self._state["active"]:
            llama_unload(self.server_url, self.model_id)  # raises on failure, state stays active
            self._state["active"] = False

    def partially_unload(self, *args, **kwargs):
        freed = self.loaded_size()
        self.unload()
        return freed

    def detach(self, *args, **kwargs):
        self.unload()
        return self.model


    def ensure_loaded(self):
        if self._state["active"] and not llama_loaded(self.server_url, self.model_id):
            return
        self._state["active"] = False
        mm.load_models_gpu([self])
        self._state["active"] = True  # the request that follows makes the router load it


VxLlamaModel = io.Custom("VX_LLAMA_MODEL")


# =====================================================================
# LLM message structure
# =====================================================================


@dataclass(frozen=True)
class VxLlamaMessage:
    role: str
    content: tuple = ()  
    reasoning: str = ""
    tool_calls: tuple = ()  
    tool_call_id: str = "" 

    def add_content(self, data):
        match data:
            case str():
                return replace(self, content=(*self.content, {"type": "text", "text": data}))
            case torch.Tensor():
                print("Got image!")
                image = data[0].detach().cpu().numpy()
                image = (image * 255).round().clip(0, 255).astype(np.uint8)

                buffer = sys_io.BytesIO()
                Image.fromarray(image).save(buffer, format="JPEG", quality=85)

                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                return replace(self, content=(*self.content, {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{encoded}"
                }}))
            case _:
                raise TypeError(f"Unsupported content type: {type(data).__name__}")

    def to_dict(self): 
        msg = {"role": self.role, "content": list(self.content)}
        if self.reasoning:
            msg["reasoning_content"] = self.reasoning
        if self.tool_calls:
            msg["tool_calls"] = list(self.tool_calls)
        if self.tool_call_id:
            msg["tool_call_id"] = self.tool_call_id
        return msg

    def __str__(self):
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

@dataclass(frozen=True)
class VxLlamaMessages:
    items: tuple = ()

    def __str__(self):
        return json.dumps([m.to_dict() for m in self.items], indent=2, ensure_ascii=False)

VxLlamaMessageIO = io.Custom("VX_LLAMA_MESSAGE")
VxLlamaMessagesIO = io.Custom("VX_LLAMA_MESSAGES")


# =====================================================================
# Main Llama multi modal chat nodes
# =====================================================================

class VxLlamaNewMessage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaNewMessage",
            display_name="Llama New Message",
            category=CATEGORY,
            inputs=[
                io.Combo.Input("role", options=["user", "assistant", "system", "tool"]),
                io.String.Input("reasoning", optional=True, force_input=True),
                io.String.Input("tool_call_id", optional=True, force_input=True),
                io.Autogrow.Input(
                    "content",
                    optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        io.AnyType.Input("content"), prefix="content", min=0
                    ),
                ),
            ],
            outputs=[VxLlamaMessageIO.Output("message")],
        )

    @classmethod
    def execute(cls, role, reasoning="", tool_call_id="", content=None) -> io.NodeOutput:
        message = VxLlamaMessage(role, reasoning=reasoning, tool_call_id=tool_call_id)
        for c in (content or {}).values():
            message = message.add_content(c)
        return io.NodeOutput(message)
    

class VxLlamaSetReasoning(io.ComfyNode):  # normal node: maps over a list of messages
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaSetReasoning",
            display_name="Llama Set Reasoning",
            category=CATEGORY,
            inputs=[
                VxLlamaMessageIO.Input("message"),
                io.String.Input("reasoning", multiline=True),
            ],
            outputs=[VxLlamaMessageIO.Output("message")],
        )

    @classmethod
    def execute(cls, message, reasoning) -> io.NodeOutput:
        return io.NodeOutput(replace(message, reasoning=reasoning))


class VxLlamaJoinMessages(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaJoinMessages",
            display_name="Llama Join Messages",
            category=CATEGORY,
            is_input_list=True,  # each slot arrives whole instead of one item per call
            inputs=[
                io.Autogrow.Input(
                    "message",
                    template=io.Autogrow.TemplatePrefix(
                        VxLlamaMessageIO.Input("message"), prefix="message", min=1
                    ),
                ),
            ],
            outputs=[VxLlamaMessagesIO.Output("messages")],
        )

    @classmethod
    def execute(cls, message) -> io.NodeOutput:
        return io.NodeOutput(VxLlamaMessages((m for slot in message.values() for m in slot)))


class VxLlamaLoadModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaLoadModel",
            display_name="Llama Load Model",
            category=CATEGORY,
            inputs=[
                io.String.Input(
                    "ip",
                    default="127.0.0.1:8080",
                    tooltip="llama.cpp router address, host:port or a full URL.",
                ),
                io.String.Input(
                    "model",
                    default="",
                    tooltip="Model name exactly as the router lists it.",
                ),
                io.Int.Input(
                    "vram_mb",
                    default=8192,
                    min=1,
                    max=1024 * 1024,
                    tooltip="VRAM the router uses for this model once loaded: weights, "
                            "KV cache and compute buffers. ComfyUI uses this to decide "
                            "what to evict, so don't leave it too low.",
                ),
            ],
            outputs=[VxLlamaModel.Output("model")],
        )

    @classmethod
    def execute(cls, ip, model, vram_mb) -> io.NodeOutput:
        if not ip.strip() or not model.strip():
            raise ValueError("Llama Load Model needs both ip and model")
        return io.NodeOutput(
            VxLlamaModelPatcher.get(base_url(ip), model.strip(), vram_mb * MB)
        )


class VxLlamaChat(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaChat",
            display_name="Llama Chat",
            category=CATEGORY,
            is_input_list=True,
            inputs=[
                VxLlamaModel.Input("model"),
                VxLlamaMessageIO.Input("messages"),
                VxLlamaToolIO.Input("tools", optional=True),
                io.Int.Input("max_tokens", default=512, min=1, max=8192),
                io.String.Input("params", default="{}", multiline=True,
                                tooltip="JSON merged into the request, e.g. temperature, seed, "
                                        "chat_template_kwargs."),
            ],
            outputs=[
                VxLlamaMessageIO.Output("messages", is_output_list=True),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, messages, max_tokens, params, tools=None) -> io.NodeOutput:
        last = messages[-1]
        if last.role == "assistant":
            return io.NodeOutput(messages)

        model, max_tokens, params = model[0], max_tokens[0], params[0]
        node = cls.hidden.unique_id
        send = PromptServer.instance.send_sync
        send("llama.token", {"node": node, "reset": True})

        model.ensure_loaded()

        payload = {
            "model": model.model_id,
            "messages": [m.to_dict() for m in messages],
            "max_tokens": max_tokens,
            "stream": True,
            "reasoning_format": "auto",
            **({"tools": tools} if tools else {}),
            **json.loads(params or "{}"),
        }

        encoding = tiktoken.get_encoding("cl100k_base")
        answer = reasoning = ""
        calls = {}  # index -> tool call in API shape
        tokens = 0
        start = None

        def emit(event, text):
            nonlocal tokens
            nonlocal start
            if start is None:
                start = time.perf_counter()
            tokens += len(encoding.encode(text))
            tps = tokens / max(time.perf_counter() - start, 1e-6)
            send(event, {"node": node, "text": text, "tps": round(tps, 2), "tokens": tokens})

        with requests.post(
            f"{model.server_url}/v1/chat/completions", json=payload, stream=True, timeout=300
        ) as r:
            server_ok(r)
            for line in r.iter_lines():
                if not line.startswith(b"data: "):
                    continue
                data = line[6:]
                if data == b"[DONE]":
                    break
                choices = json.loads(data).get("choices")
                if not choices:  # e.g. the trailing usage chunk
                    continue
                delta = choices[0]["delta"]
                if think := delta.get("reasoning_content"):
                    reasoning += think
                    emit("llama.reasoning", think)
                if chunk := delta.get("content"):
                    answer += chunk
                    emit("llama.token", chunk)
                for tc in delta.get("tool_calls") or []:
                    call = calls.setdefault(tc["index"], {
                        "id": "", "type": "function", "function": {"name": "", "arguments": ""}
                    })
                    fn = tc.get("function", {})
                    call["id"] = tc.get("id") or call["id"]
                    call["function"]["name"] = fn.get("name") or call["function"]["name"]
                    if frag := fn.get("arguments"):
                        call["function"]["arguments"] += frag
                        tokens += len(encoding.encode(frag))
                        emit("llama.token", "")

        for c in calls.values():
            f = c["function"]
            args = ", ".join(
                f"{k}={json.dumps(v, ensure_ascii=False)}"
                for k, v in json.loads(f["arguments"] or "{}").items()
            )
            send("llama.call", {"node": node, "text": f"> {f['name']}({args})\n"})

        reply = VxLlamaMessage("assistant", reasoning=reasoning, tool_calls=tuple(calls.values()))
        if answer:
            reply = reply.add_content(answer)
        return io.NodeOutput([*messages, reply])

class VxLlamaStream(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaStream",
            display_name="Llama Stream",
            category=CATEGORY,
            is_input_list=True,
            inputs=[io.AnyType.Input("chat_node"), io.Boolean.Input("accumulate", default=False, socketless=True)],
            outputs=[],
        )

    @classmethod
    def execute(cls, text) -> io.NodeOutput:
        return io.NodeOutput(ui={"text": [text]})


class VxLlamaGetLastMessage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaGetLastMessage",
            display_name="Llama Get Last Message",
            category=CATEGORY,
            is_input_list=True,
            inputs=[VxLlamaMessageIO.Input("messages")],
            outputs=[VxLlamaMessageIO.Output("message")],
        )

    @classmethod
    def execute(cls, messages) -> io.NodeOutput:
        return io.NodeOutput(messages[-1])

class VxLlamaGetTextContent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaGetTextContent",
            display_name="Llama Get Text Content",
            category=CATEGORY,
            inputs=[VxLlamaMessageIO.Input("message")],
            outputs=[
                io.String.Output(
                    "text_content",
                    is_output_list=True
                ),
            ],
        )

    @classmethod
    def execute(cls, message) -> io.NodeOutput:
        return io.NodeOutput([c["text"] for c in message.content if c["type"] == "text"])

# =====================================================================
# Llama Tool Hooks, allowing the LLM to call arbitrary graph branches
# =====================================================================


TOOLS_CATEGORY = "vx/llama/tools"

VxLlamaToolIO = io.Custom("VX_LLAMA_TOOL")
VxLlamaToolCallIO = io.Custom("VX_LLAMA_TOOL_CALL")
VxLlamaToolParameterIO = io.Custom("VX_LLAMA_TOOL_PARAMETER")
VxLlamaToolArgumentsIO = io.Custom("VX_LLAMA_TOOL_ARGUMENTS")

JSON_TYPES = {"int": "integer", "float": "number", "string": "string"}
PY_TYPES = {"int": int, "float": float, "string": str}


class VxLlamaToolParameter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaToolParameter",
            display_name="Llama Tool Parameter",
            category=TOOLS_CATEGORY,
            inputs=[
                io.String.Input("name"),
                io.String.Input("description", default="", multiline=True),
                io.Combo.Input("type", options=list(JSON_TYPES)),
            ],
            outputs=[VxLlamaToolParameterIO.Output("parameter")],
        )

    @classmethod
    def execute(cls, name, description, type) -> io.NodeOutput:
        return io.NodeOutput({"name": name, "description": description, "type": type})


class VxLlamaTool(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaTool",
            display_name="Llama Tool",
            category=TOOLS_CATEGORY,
            is_input_list=True,
            inputs=[
                io.String.Input("name"),
                io.String.Input("description", default="", multiline=True),
                VxLlamaToolParameterIO.Input("parameters", optional=True),
            ],
            outputs=[VxLlamaToolIO.Output("tool")],
        )

    @classmethod
    def execute(cls, name, description, parameters=None) -> io.NodeOutput:
        parameters = parameters or []
        return io.NodeOutput({"type": "function", "function": {
            "name": name[0],
            "description": description[0],
            "parameters": {
                "type": "object",
                "properties": {
                    p["name"]: {"type": JSON_TYPES[p["type"]], "description": p["description"]}
                    for p in parameters
                },
                "required": [p["name"] for p in parameters],
            },
        }})


class VxLlamaToolParser(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaToolParser",
            display_name="Llama Tool Parser",
            category=TOOLS_CATEGORY,
            is_input_list=True,
            inputs=[
                VxLlamaToolIO.Input("tool"),
                VxLlamaToolCallIO.Input("tool_calls"),
            ],
            outputs=[
                VxLlamaToolArgumentsIO.Output("arguments"),
                io.Boolean.Output("was_called"),
                io.String.Output("tool_call_id")
            ],
        )

    @classmethod
    def execute(cls, tool, tool_calls) -> io.NodeOutput:
        tool = tool[0]
        name = tool["function"]["name"]
        call = next((c for c in tool_calls if c["function"]["name"] == name), None)
        arguments = list(json.loads(call["function"]["arguments"]).items()) if call else []
        return io.NodeOutput(arguments, call is not None, call["id"] if call is not None else "")


class VxLlamaToolParameterParser(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaToolParameterParser",
            display_name="Llama Tool Parameter Parser",
            category=TOOLS_CATEGORY,
            inputs=[
                VxLlamaToolParameterIO.Input("parameter"),
                VxLlamaToolArgumentsIO.Input("arguments"),
            ],
            outputs=[io.AnyType.Output("value")],
        )

    @classmethod
    def execute(cls, parameter, arguments) -> io.NodeOutput:
        value = dict(arguments)[parameter["name"]]
        return io.NodeOutput(PY_TYPES[parameter["type"]](value))


class VxLlamaGetToolCalls(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VxLlamaGetToolCalls",
            display_name="Llama Get Tool Calls",
            category=CATEGORY,
            inputs=[VxLlamaMessageIO.Input("message")],
            outputs=[
                VxLlamaToolCallIO.Output(
                    "tool_calls",
                    is_output_list=True
                ),
            ],
        )

    @classmethod
    def execute(cls, message) -> io.NodeOutput:
        return io.NodeOutput(message.tool_calls)


class VxExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            VxLlamaLoadModel, VxLlamaChat, VxLlamaStream,
            VxLlamaNewMessage, VxLlamaSetReasoning, VxLlamaJoinMessages, 
            VxLlamaTool, VxLlamaToolParameter, VxLlamaToolParser, VxLlamaToolParameterParser, 
            VxLlamaGetLastMessage, VxLlamaGetTextContent, VxLlamaGetToolCalls
        ]


async def comfy_entrypoint():
    return VxExtension()
