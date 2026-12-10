(function () {
    const form = document.getElementById("loginForm");
    const identEl = document.getElementById("loginIdentifier");
    const pwEl = document.getElementById("loginPassword");
    const remEl = document.getElementById("loginRememberMe");
    const toggleBtn = document.getElementById("togglePasswordBtn");
    const submitBtn = document.getElementById("loginSubmitBtn");
    const errBox = document.getElementById("loginErrorBox");

    function showError(msg) {
        if (!errBox) return;
        errBox.innerText = msg;
        errBox.style.display = "block";
    }

    function clearError() {
        if (!errBox) return;
        errBox.innerText = "";
        errBox.style.display = "none";
    }

    if (toggleBtn && pwEl) {
        toggleBtn.addEventListener("click", function () {
            const isHidden = pwEl.type === "password";
            pwEl.type = isHidden ? "text" : "password";
            toggleBtn.innerText = isHidden ? "Hide" : "Show";
            toggleBtn.setAttribute("aria-label", isHidden ? "Hide password" : "Show password");
        });
    }

    if (form) {
        form.addEventListener("submit", async function (ev) {
            ev.preventDefault();
            clearError();

            const identifier = (identEl && identEl.value ? identEl.value : "").trim();
            const password = pwEl ? pwEl.value : "";
            const remember_me = Boolean(remEl && remEl.checked);

            if (!identifier || !password) {
                showError("Please enter both your username/email and password.");
                return;
            }

            if (submitBtn) {
                submitBtn.disabled = true;
                submitBtn.innerText = "Signing in...";
            }

            try {
                const res = await fetch("/api/auth/login", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    credentials: "same-origin",
                    body: JSON.stringify({ identifier, password, remember_me }),
                });
                const data = await res.json().catch(() => ({}));
                if (!res.ok) {
                    showError(data.detail || "Authentication failed. Please check your credentials.");
                    return;
                }
                window.location.href = data.redirect || "/";
            } catch (err) {
                showError("Network error while contacting authentication server.");
            } finally {
                if (submitBtn) {
                    submitBtn.disabled = false;
                    submitBtn.innerText = "Sign In to Dashboard";
                }
            }
        });
    }
})();
