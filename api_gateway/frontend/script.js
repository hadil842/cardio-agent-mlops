const audioFile = document.getElementById("audioFile");
const fileName = document.getElementById("fileName");

const analyzeButton = document.getElementById("analyzeButton");
const healthButton = document.getElementById("healthButton");

const message = document.getElementById("message");
const result = document.getElementById("result");


// Display labels and display order of the result fields
const FIELD_LABELS = {
    status: "Status",
    assessment: "Assessment",
    audio_findings: "Audio findings",
    recommendations: "Recommendations",
    problems: "Problems",
    evidence: "Evidence"
};

const FIELD_ORDER = Object.keys(FIELD_LABELS);


function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
}

function makeCard(title) {
    const card = el("div", "result-card");
    card.appendChild(el("h3", null, title));
    return card;
}

// Converts a value into readable text
function toText(value) {
    if (value === null || value === undefined) return "";
    if (typeof value === "object") {
        return Object.entries(value)
            .map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`)
            .join(" · ");
    }
    return String(value);
}


// ===== Rendering of the different field types =====

function renderStatus(value) {
    // Keep only characters that are safe in a CSS class name
    const safe = String(value).replace(/[^a-zA-Z0-9_-]/g, "");
    return el("span", "result-status status-" + safe, String(value));
}

function renderList(items, variant, emptyText) {
    if (!Array.isArray(items) || items.length === 0) {
        return el("p", "result-empty", emptyText || "No items.");
    }

    const ul = el("ul", "result-list" + (variant ? " result-list--" + variant : ""));
    for (const item of items) {
        ul.appendChild(el("li", null, toText(item)));
    }
    return ul;
}

function renderKeyValues(obj) {
    const dl = el("dl", "result-kv");
    for (const [key, value] of Object.entries(obj)) {
        dl.appendChild(el("dt", null, key));
        dl.appendChild(el("dd", null, toText(value)));
    }
    return dl;
}

// Chooses the rendering according to the field
function renderField(key, value) {
    switch (key) {
        case "status":
            return renderStatus(value);

        case "recommendations":
            return renderList(value, "recommendations", "No recommendations.");

        case "problems":
            return renderList(value, "problems", "No problems reported.");

        case "evidence":
            return renderList(value, "evidence", "No evidence available.");

        default:
            if (Array.isArray(value)) {
                return renderList(value, null);
            }
            if (value && typeof value === "object") {
                return renderKeyValues(value);
            }
            return el("p", null, value === null || value === undefined || value === ""
                ? "Not provided."
                : String(value));
    }
}

// Displays the final result as cards
function renderResult(data) {
    result.replaceChildren();

    if (!data || typeof data !== "object") {
        result.appendChild(el("pre", null, String(data)));
        return;
    }

    // Known fields, in the defined order
    for (const key of FIELD_ORDER) {
        if (!(key in data)) continue;
        const card = makeCard(FIELD_LABELS[key]);
        card.appendChild(renderField(key, data[key]));
        result.appendChild(card);
    }

    // Unknown fields, added at the end
    for (const key of Object.keys(data)) {
        if (FIELD_ORDER.includes(key)) continue;
        const card = makeCard(key);
        card.appendChild(renderField(key, data[key]));
        result.appendChild(card);
    }
}


// File selection
audioFile.addEventListener("change", function () {
    const file = audioFile.files[0];

    if (!file) {
        fileName.textContent = "No file selected";
        return;
    }

    fileName.textContent = "Selected file: " + file.name;
});


// Reads an SSE (Server-Sent Events) stream
// onEvent(eventName, dataString) is called for each event received
async function readSSE(response, onEvent) {

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    function parseBlock(block) {
        let eventName = "message";
        const dataLines = [];

        for (const line of block.split("\n")) {
            if (line.startsWith("event:")) {
                eventName = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
                dataLines.push(line.slice(5).replace(/^ /, ""));
            }
        }

        if (dataLines.length > 0) {
            onEvent(eventName, dataLines.join("\n"));
        }
    }

    try {
        while (true) {
            const { value, done } = await reader.read();

            if (done) break;

            buffer += decoder.decode(value, { stream: true });

            // Normalize Windows line endings
            buffer = buffer.replace(/\r\n/g, "\n");

            // An SSE event ends with an empty line
            const blocks = buffer.split("\n\n");
            buffer = blocks.pop();

            for (const block of blocks) {
                if (block.trim()) parseBlock(block);
            }
        }

        // Processes the last event if it was not followed by an empty line
        buffer += decoder.decode();
        buffer = buffer.replace(/\r\n/g, "\n");
        if (buffer.trim()) parseBlock(buffer);

    } finally {
        // Releases the stream, even if onEvent threw an error
        reader.cancel().catch(() => {});
    }
}


// File analysis
analyzeButton.addEventListener("click", async function () {

    const file = audioFile.files[0];

    if (!file) {
        message.textContent = "Please select a WAV file.";
        return;
    }

    const formData = new FormData();
    formData.append("audio", file);

    result.replaceChildren();
    analyzeButton.disabled = true;

    try {
        message.textContent = "Uploading file...";

        const response = await fetch("/analyze_pcg", {
            method: "POST",
            body: formData,
            headers: { "Accept": "text/event-stream" }
        });

        if (!response.ok) {
            // Tries to get a readable error message from the server
            let detail = "";
            try {
                const body = await response.json();
                detail = body.detail || body.message || "";
            } catch {
                /* non-JSON response, ignored */
            }
            throw new Error(`HTTP ${response.status}${detail ? ": " + detail : ""}`);
        }

        let finalData = null;

        await readSSE(response, function (eventName, dataString) {

            let payload;
            try {
                payload = JSON.parse(dataString);
            } catch {
                payload = { raw: dataString };
            }

            // Error sent by the server, even with HTTP 200
            if (eventName === "error") {
                throw new Error(payload.message || "An error occurred during analysis");
            }

            if (eventName === "progress") {
                message.textContent = payload.message || "Processing...";
            } else if (eventName === "result") {
                finalData = payload;
            } else {
                // Unknown event: logged to the console, not shown in the interface
                console.debug("Unknown SSE event:", eventName, payload);
            }
        });

        if (finalData) {
            message.textContent = "Analysis complete.";
            renderResult(finalData);
        } else {
            message.textContent = "Stream ended without a result.";
        }

    } catch (error) {
        message.textContent = "Error: " + error.message;
    } finally {
        analyzeButton.disabled = false;
    }

});


// Service health check
healthButton.addEventListener("click", async function () {

    try {
        const response = await fetch("/health");

        if (!response.ok) {
            throw new Error("HTTP " + response.status);
        }

        const data = await response.json();
        message.textContent = "API available: " + data.status;

    } catch (error) {
        message.textContent = "API unreachable.";
    }

});