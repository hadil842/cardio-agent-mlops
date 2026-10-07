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

        fileName.textContent =
            "Aucun fichier sélectionné";

        return;
    }

    fileName.textContent =
        "Fichier sélectionné : " + file.name;

});


// Analyse du fichier
analyzeButton.addEventListener("click", async function () {

    const file = audioFile.files[0];

    if (!file) {

        message.textContent =
            "Veuillez sélectionner un fichier WAV.";

        return;
    }

    const formData = new FormData();

    formData.append("audio", file);

    try {

        message.textContent =
            "Envoi du fichier...";

        const response = await fetch(
            "/analyze_pcg",
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.detail || "Erreur lors de l'analyse"
            );
        }

        message.textContent =
            "Fichier envoyé avec succès.";

        result.textContent =
            JSON.stringify(data, null, 2);

    } catch (error) {

        message.textContent =
            "Erreur : " + error.message;

    }

});


// Vérification du service
healthButton.addEventListener("click", async function () {

    try {

        const response =
            await fetch("/health");

        const data =
            await response.json();

        message.textContent =
            "API disponible : " + data.status;

    } catch (error) {

        message.textContent =
            "API inaccessible.";

    }

});