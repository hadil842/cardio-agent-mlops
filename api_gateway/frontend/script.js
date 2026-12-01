const audioFile = document.getElementById("audioFile");
const fileName = document.getElementById("fileName");

const analyzeButton = document.getElementById("analyzeButton");
const healthButton = document.getElementById("healthButton");

const message = document.getElementById("message");
const result = document.getElementById("result");


// Sélection du fichier
audioFile.addEventListener("change", function () {
    const file = audioFile.files[0];

    if (!file) {
        fileName.textContent = "Aucun fichier sélectionné";
        return;
    }

    fileName.textContent = "Fichier sélectionné : " + file.name;
});


// Lecture d'un flux SSE (Server-Sent Events)
// onEvent(eventName, dataString) est appelé pour chaque événement reçu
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

    while (true) {
        const { value, done } = await reader.read();

        if (done) break;

        buffer += decoder.decode(value, { stream: true });

        // Normalise les fins de ligne Windows
        buffer = buffer.replace(/\r\n/g, "\n");

        // Un événement SSE se termine par une ligne vide
        const blocks = buffer.split("\n\n");
        buffer = blocks.pop();

        for (const block of blocks) {
            if (block.trim()) parseBlock(block);
        }
    }

    // Traite le dernier événement s'il n'a pas été suivi d'une ligne vide
    buffer += decoder.decode();
    if (buffer.trim()) parseBlock(buffer);
}


// Analyse du fichier
analyzeButton.addEventListener("click", async function () {

    const file = audioFile.files[0];

    if (!file) {
        message.textContent = "Veuillez sélectionner un fichier WAV.";
        return;
    }

    const formData = new FormData();
    formData.append("audio", file);

    result.textContent = "";

    try {
        message.textContent = "Envoi du fichier...";

        const response = await fetch("/analyze_pcg", {
            method: "POST",
            body: formData,
            headers: { "Accept": "text/event-stream" }
        });

        if (!response.ok) {
            throw new Error("HTTP " + response.status);
        }

        let finalData = null;

        await readSSE(response, function (eventName, dataString) {

            let payload;
            try {
                payload = JSON.parse(dataString);
            } catch {
                payload = { raw: dataString };
            }

            // Erreur envoyée par le serveur, même avec HTTP 200
            if (eventName === "error") {
                throw new Error(payload.message || "Erreur lors de l'analyse");
            }

            // Adaptez les noms d'événements à ceux de votre serveur
            if (eventName === "progress") {
                message.textContent = payload.message || "En cours...";
            } else if (eventName === "result") {
                finalData = payload;
            } else {
                // Événement inconnu : affiché pour le débogage
                result.textContent += eventName + " : " + dataString + "\n";
            }
        });

        if (finalData) {
            message.textContent = "Analyse terminée.";
            result.textContent = JSON.stringify(finalData, null, 2);
        } else {
            message.textContent = "Flux terminé sans résultat.";
        }

    } catch (error) {
        message.textContent = "Erreur : " + error.message;
    }

});


// Vérification du service
healthButton.addEventListener("click", async function () {

    try {
        const response = await fetch("/health");
        const data = await response.json();

        message.textContent = "API disponible : " + data.status;

    } catch (error) {
        message.textContent = "API inaccessible.";
    }

});