import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "VxLlamaStream";

const targets = (id) => {
    const full = String(id);
    return app.graph._nodes.filter((n) => {
        if (n.type !== NODE) return false;
        const src = n.getInputNode(0);
        if (!src) return false;
        const sid = String(src.id);
        return full === sid || [".", ":", "_"].some((s) => full.endsWith(s + sid));
    });
};

function append(node, text, thinking, tool) {
    const box = node.llamaBox;
    const stick = box.scrollTop + box.clientHeight >= box.scrollHeight - 8;
    let span = box.lastElementChild;
    if (!span || span.dataset.thinking !== String(thinking) || span.dataset.tool !== String(tool)) {
        span = document.createElement("div");
        span.dataset.thinking = String(thinking);
        span.dataset.tool = String(tool)
        span.style.marginBottom = "8px";
        if (thinking) span.style.color = "#888";
        if (tool) span.style.color = "#7d8"
        box.append(span);
    }
    span.textContent += text;
    if (stick) box.scrollTop = box.scrollHeight;
}

app.registerExtension({
    name: "llama.stream",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            const container = document.createElement("div");

            Object.assign(container.style, {
                display: "flex",
                flexDirection: "column",
                width: "100%",
                height: "100%",
                minWidth: "0",
                minHeight: "0",
                overflow: "hidden",
                boxSizing: "border-box",
            });

            const tpsLabel = document.createElement("div");
            Object.assign(tpsLabel.style, {
                flex: "0 0 auto",
                color: "var(--input-text)",
                font: "12px sans-serif",
                padding: "4px 2px",
            });
            tpsLabel.innerHTML = "<br>";

            const box = document.createElement("div");
            Object.assign(box.style, {
                flex: "1 1 0",
                minHeight: "0",
                minWidth: "0",
                width: "100%",
                overflowY: "auto",
                overflowX: "hidden",
                whiteSpace: "pre-wrap",
                overflowWrap: "anywhere",
                wordBreak: "break-word",
                padding: "8px",
                boxSizing: "border-box",
                background: "var(--comfy-input-bg)",
                color: "var(--input-text)",
                font: "12px monospace",
                lineHeight: "1.5",
                border: "1px solid var(--border-color)",
                borderRadius: "4px",
            });
            box.addEventListener("wheel", (e) => {
                if (box.scrollHeight > box.clientHeight) e.stopPropagation();
            });

            this.llamaTpsLabel = tpsLabel;
            this.llamaBox = box;

            container.appendChild(tpsLabel);
            container.appendChild(box);

            this.addDOMWidget("output", "llamastream", container, {
                serialize: false,
                getMinHeight: () => 180,
                hideInPanel: true,
            });
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            if (!this.llamaBox.hasChildNodes()) append(this, message.text.join(""), false, false);
        };
    },

    setup() {
        api.addEventListener("llama.token", ({ detail }) => {
            for (const node of targets(detail.node)) {
                if (detail.reset) {
                    if (!node.widgets.find(w => w.name === "accumulate").value) {
                        node.llamaBox.replaceChildren();
                        node.llamaTpsLabel.innerHTML = "<br>";
                    }else{
                        if (node.llamaBox.hasChildNodes())
                        node.llamaBox.appendChild(document.createElement("hr"))
                    }
                } else append(node, detail.text, false, false);
                if (detail.tps !== undefined) {
                    node.llamaTpsLabel.innerHTML = `${detail.tps.toFixed(2)} tokens/s`;
                }
            }
        });

        api.addEventListener("llama.reasoning", ({ detail }) => {
            for (const node of targets(detail.node)) {
                append(node, detail.text, true, false);
                if (detail.tps !== undefined) {
                    node.llamaTpsLabel.innerHTML = `${detail.tps.toFixed(2)} tokens/s`;
                }
            }
        });

        api.addEventListener("llama.call", ({ detail }) => {
            for (const node of targets(detail.node)) {
                append(node, detail.text, false, true);
            }
        });

        api.addEventListener(("execution_start"), () => {
            for (const node of app.graph._nodes.filter((n) => n.type === NODE)) {
                node.llamaBox.replaceChildren();
                node.llamaTpsLabel.innerHTML = "<br>";
            }
        });
    },
});