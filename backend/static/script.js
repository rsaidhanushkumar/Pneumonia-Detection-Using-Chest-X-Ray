const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");

imageInput.addEventListener("change", () => {
    const file = imageInput.files[0];
    if (file) {
        preview.src = URL.createObjectURL(file);
        preview.style.display = "block";
    }
});

// ---------- V1 BASE ----------
function predict() {
    const file = imageInput.files[0];
    if (!file) {
        alert("Please upload an X-ray image");
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    fetch("/predict", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        updateResult(data.prediction, data.confidence);
        document.getElementById("circleRow").style.display = "none";
    });
}

// ---------- V2 ADDITIVE ----------
function predictWithCircle() {
    const file = imageInput.files[0];
    if (!file) {
        alert("Please upload an X-ray image");
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    fetch("/predict_with_circle", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        updateResult(data.prediction, data.confidence);

        if (data.circled_image) {
            document.getElementById("circleImg").src =
                "/" + data.circled_image + "?t=" + new Date().getTime();
            document.getElementById("circleRow").style.display = "flex";
        }
    });
}

// ---------- COMMON ----------
function updateResult(prediction, confidence) {
    const predictionText = document.getElementById("prediction");
    const bar = document.getElementById("confidence-bar");

    predictionText.innerText = prediction;
    document.getElementById("confidence-text").innerText =
        `Confidence: ${confidence}%`;

    bar.style.width = confidence + "%";

    if (prediction === "Pneumonia") {
        predictionText.style.color = "red";
        bar.style.background = "#c62828";
    } else {
        predictionText.style.color = "green";
        bar.style.background = "#2e7d32";
    }
}
