const navToggle = document.getElementById("nav-toggle");
const navLinks = document.getElementById("nav-links");

if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
        const isOpen = navLinks.classList.toggle("open");
        navToggle.setAttribute("aria-expanded", String(isOpen));
    });
}

const checkBtn = document.getElementById("check-btn");
const newsInput = document.getElementById("news-input");
const resultBox = document.getElementById("result-box");
const errorBox = document.getElementById("error-box");
const loading = document.getElementById("loading");
const predictionText = document.getElementById("prediction-text");
const confidenceText = document.getElementById("confidence-text");
const fakeProb = document.getElementById("fake-prob");
const realProb = document.getElementById("real-prob");

const showError = (message) => {
    if (!errorBox || !resultBox) {
        return;
    }

    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
    resultBox.classList.add("hidden");
};

const clearError = () => {
    if (!errorBox) {
        return;
    }

    errorBox.textContent = "";
    errorBox.classList.add("hidden");
};

if (checkBtn && newsInput) {
    checkBtn.addEventListener("click", async () => {
        const text = newsInput.value.trim();
        clearError();

        if (resultBox) {
            resultBox.classList.add("hidden");
        }

        if (text.length < 20) {
            showError("Please enter at least 20 characters of news text.");
            return;
        }

        if (loading) {
            loading.classList.remove("hidden");
        }
        checkBtn.disabled = true;

        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ news_text: text })
            });

            const data = await response.json();
            if (!response.ok) {
                throw new Error(data.error || "Prediction request failed.");
            }

            if (predictionText) {
                predictionText.textContent = `Result: ${data.result}`;
                predictionText.className = data.result === "REAL" ? "result-real" : "result-fake";
            }
            if (confidenceText) {
                confidenceText.textContent = `Confidence: ${data.confidence}%`;
            }
            if (fakeProb) {
                fakeProb.textContent = `${data.class_probabilities.FAKE}%`;
            }
            if (realProb) {
                realProb.textContent = `${data.class_probabilities.REAL}%`;
            }
            if (resultBox) {
                resultBox.classList.remove("hidden");
            }
        } catch (error) {
            showError(error.message || "Something went wrong.");
        } finally {
            if (loading) {
                loading.classList.add("hidden");
            }
            checkBtn.disabled = false;
        }
    });
}

const dashboardData = document.getElementById("dashboard-data");
if (dashboardData && typeof Chart !== "undefined") {
    const fakeCount = Number(dashboardData.dataset.fake || 0);
    const realCount = Number(dashboardData.dataset.real || 0);
    const pieCtx = document.getElementById("pieChart");
    const barCtx = document.getElementById("barChart");

    if (pieCtx && fakeCount + realCount > 0) {
        new Chart(pieCtx, {
            type: "pie",
            data: {
                labels: ["Fake", "Real"],
                datasets: [{
                    data: [fakeCount, realCount],
                    backgroundColor: ["#f97066", "#32d583"],
                    borderColor: ["#b42318", "#027a48"],
                    borderWidth: 1
                }]
            },
            options: {
                plugins: {
                    legend: {
                        position: "bottom"
                    }
                }
            }
        });
    }

    if (barCtx && fakeCount + realCount > 0) {
        new Chart(barCtx, {
            type: "bar",
            data: {
                labels: ["Fake", "Real"],
                datasets: [{
                    label: "Predictions",
                    data: [fakeCount, realCount],
                    backgroundColor: ["#f97066", "#32d583"],
                    borderRadius: 10
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: {
                        display: false
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        ticks: {
                            precision: 0
                        }
                    }
                }
            }
        });
    }
}
