
const API_URL = "http://127.0.0.1:8000/predict";

// ---------- Limits ----------
const MAX_SIZE_BYTES = 10 * 1024 * 1024;
const MIN_DIMENSION = 100;
const REQUEST_TIMEOUT_MS = 200000;
const MIN_LOADING_MS = 2400;
const HIGH_CONFIDENCE = 90;
const LOW_CONFIDENCE = 70;
const ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png"];
const RING_LENGTH = 2 * Math.PI * 34;

const LOADING_MESSAGES = [
    "Opening your image...",
    "Looking at the bone structure...",
    "Checking for signs of a fracture...",
    "Putting your result together..."
];

// ---------- Icons ----------
const ICON_ALERT = '<path d="m21.7 18-8-14a2 2 0 0 0-3.4 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>';

const ICON_CHECK = '<path d="M22 11.1V12a10 10 0 1 1-5.9-9.1"/><path d="m9 11 3 3L22 4"/>';

const ICON_SCAN = '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M7 12h10"/>';

const ICON_REFRESH = '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>';

// ---------- Elements ----------
const $ = id => document.getElementById(id);

const fileInput = $("fileInput");
const uploadPanel = $("uploadPanel");
const dropArea = $("dropArea");
const previewContainer = $("previewContainer");
const previewImage = $("previewImage");
const imageWrap = $("imageWrap");
const fileName = $("fileName");
const analyzeButton = $("analyzeButton");
const buttonText = $("buttonText");
const buttonIcon = $("buttonIcon");
const removeButton = $("removeButton");
const statusMessage = $("statusMessage");

const reveal = $("reveal");
const loadingResult = $("loadingResult");
const loadingText = $("loadingText");
const resultContent = $("resultContent");

// ---------- State ----------
let selectedFile = null;
let previewUrl = null;
let analyzed = false;
let busy = false;
let selectionToken = 0;
let dragDepth = 0;
let loadingTimer = null;
let hideTimer = null;
let countFrame = null;

// ---------- UI Helpers ----------
function setStatus(text, isError = false) {
    statusMessage.textContent = text;
    statusMessage.classList.remove("error");

    if (text && isError) {
        void statusMessage.offsetWidth;
        statusMessage.classList.add("error");
    }
}

function showStage(name) {
    clearTimeout(hideTimer);

    if (name === "none") {
        reveal.classList.remove("open");

        hideTimer = setTimeout(() => {
            loadingResult.hidden = true;
            resultContent.hidden = true;
        }, 750);

        return;
    }

    loadingResult.hidden = name !== "loading";
    resultContent.hidden = name !== "result";

    reveal.classList.add("open");
}

function startLoadingMessages() {
    let i = 0;

    loadingText.textContent = LOADING_MESSAGES[0];

    loadingTimer = setInterval(() => {
        i = Math.min(i + 1, LOADING_MESSAGES.length - 1);

        loadingText.style.animation = "none";
        void loadingText.offsetWidth;
        loadingText.style.animation = "";

        loadingText.textContent = LOADING_MESSAGES[i];

    }, 700);
}

function stopLoadingMessages() {
    clearInterval(loadingTimer);
    loadingTimer = null;
}

function setButtonMode(mode) {
    analyzed = mode === "again";

    analyzeButton.classList.toggle("again", analyzed);

    buttonText.textContent = analyzed
        ? "Analyze again"
        : "Analyze image";

    buttonIcon.innerHTML = analyzed
        ? ICON_REFRESH
        : ICON_SCAN;

    analyzeButton.disabled = !selectedFile;
}

function setLoading(isLoading) {
    busy = isLoading;

    analyzeButton.disabled = isLoading;
    analyzeButton.classList.toggle("loading", isLoading);

    removeButton.disabled = isLoading;

    imageWrap.classList.toggle("scanning", isLoading);

    if (isLoading) {
        buttonText.textContent = "Analyzing...";
    } else {
        setButtonMode(analyzed ? "again" : "analyze");
    }
}

function formatSize(bytes) {
    return bytes >= 1024 * 1024
        ? (bytes / 1024 / 1024).toFixed(1) + " MB"
        : Math.max(1, Math.round(bytes / 1024)) + " KB";
}

// ---------- File Validation ----------
function getExtension(name) {
    const i = name.lastIndexOf(".");
    return i > -1 ? name.slice(i + 1).toLowerCase() : "";
}

function readHeader(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();

        reader.onload = () => resolve(new Uint8Array(reader.result));
        reader.onerror = () => reject(reader.error);

        reader.readAsArrayBuffer(file.slice(0, 12));
    });
}

function detectFormat(bytes) {
    if (
        bytes.length >= 3 &&
        bytes[0] === 0xff &&
        bytes[1] === 0xd8 &&
        bytes[2] === 0xff
    ) {
        return "jpeg";
    }

    if (
        bytes.length >= 8 &&
        bytes[0] === 0x89 &&
        bytes[1] === 0x50 &&
        bytes[2] === 0x4e &&
        bytes[3] === 0x47 &&
        bytes[4] === 0x0d &&
        bytes[5] === 0x0a &&
        bytes[6] === 0x1a &&
        bytes[7] === 0x0a
    ) {
        return "png";
    }

    return null;
}

function loadImageSize(url) {
    return new Promise((resolve, reject) => {
        const img = new Image();

        img.onload = () => resolve({
            width: img.naturalWidth,
            height: img.naturalHeight
        });

        img.onerror = () => reject(new Error("decode"));

        img.src = url;
    });
}

async function validateFile(file, url) {

    if (!file || typeof file.size !== "number") {
        return {
            error: "That doesn't look like a file. Please choose an image from your device."
        };
    }

    const ext = getExtension(file.name);

    if (!ALLOWED_EXTENSIONS.includes(ext)) {
        return {
            error: ext
                ? `".${ext}" files aren't supported. Please upload a JPG, JPEG or PNG image.`
                : "This file has no type. Please upload a JPG, JPEG or PNG image."
        };
    }

    if (file.type && !["image/jpeg", "image/png"].includes(file.type)) {
        return {
            error: "This file isn't a JPG or PNG image. Please choose a different file."
        };
    }

    if (file.size === 0) {
        return {
            error: "This file is empty. Please choose a different image."
        };
    }

    if (file.size > MAX_SIZE_BYTES) {
        return {
            error: `This image is ${formatSize(file.size)}. Please choose one under 10 MB.`
        };
    }

    let header;

    try {
        header = await readHeader(file);
    } catch {
        return {
            error: "We couldn't read this file. Please try again."
        };
    }

    if (!detectFormat(header)) {
        return {
            error: "This file isn't a real JPG or PNG image. Please choose another file."
        };
    }

    let size;

    try {
        size = await loadImageSize(url);
    } catch {
        return {
            error: "This image looks damaged and can't be opened."
        };
    }

    if (size.width < MIN_DIMENSION || size.height < MIN_DIMENSION) {
        return {
            error: `This image is too small (${size.width} × ${size.height}px).`
        };
    }

    return { size };
}

// ---------- Selecting a File ----------
async function handleFile(file) {

    if (busy) return;

    const token = ++selectionToken;

    busy = true;
    setStatus("Checking image...");

    const url = URL.createObjectURL(file);

    let outcome;

    try {
        outcome = await validateFile(file, url);
    } catch {
        outcome = {
            error: "Something went wrong while checking this file."
        };
    }

    if (token !== selectionToken) {
        URL.revokeObjectURL(url);
        return;
    }

    busy = false;

    if (outcome.error) {
        URL.revokeObjectURL(url);
        fileInput.value = "";
        setStatus(outcome.error, true);
        return;
    }

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
    }

    previewUrl = url;
    selectedFile = file;

    previewImage.src = previewUrl;

    fileName.textContent = file.name;
    fileName.title = file.name;

    dropArea.hidden = true;
    previewContainer.hidden = false;

    showStage("none");
    setButtonMode("analyze");
    setStatus("");
}

function handleFileList(files) {

    if (busy) return;
    if (!files || files.length === 0) return;

    if (files.length > 1) {
        fileInput.value = "";

        setStatus(
            `You selected ${files.length} files. Please choose one image at a time.`,
            true
        );

        return;
    }

    handleFile(files[0]);
}

fileInput.addEventListener("change", () => {

    const files = fileInput.files;

    handleFileList(files);

    if (!files || files.length === 0) {
        fileInput.value = "";
    }
});

// ---------- Keyboard Access ----------
dropArea.addEventListener("keydown", e => {

    if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
    }
});

// ---------- Drag and Drop ----------
["dragover", "drop"].forEach(evt => {

    window.addEventListener(evt, e => {

        if (
            e.dataTransfer &&
            Array.from(e.dataTransfer.types || []).includes("Files")
        ) {
            e.preventDefault();
        }

    });

});

uploadPanel.addEventListener("dragenter", e => {

    e.preventDefault();
    dragDepth++;

    if (!busy) {
        uploadPanel.classList.add("dragover");
    }

});

uploadPanel.addEventListener("dragover", e => {

    e.preventDefault();

    if (e.dataTransfer) {
        e.dataTransfer.dropEffect = busy ? "none" : "copy";
    }

});

uploadPanel.addEventListener("dragleave", e => {

    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);

    if (dragDepth === 0) {
        uploadPanel.classList.remove("dragover");
    }

});

uploadPanel.addEventListener("drop", e => {

    e.preventDefault();

    dragDepth = 0;
    uploadPanel.classList.remove("dragover");

    if (busy) return;

    const dt = e.dataTransfer;
    if (!dt) return;

    const items = Array.from(dt.items || []);

    const hasFolder = items.some(item => {
        const entry = item.kind === "file" && item.webkitGetAsEntry
            ? item.webkitGetAsEntry()
            : null;

        return entry && entry.isDirectory;
    });

    if (hasFolder) {
        setStatus(
            "Folders can't be uploaded. Please choose a single image file.",
            true
        );
        return;
    }

    if (!dt.files || dt.files.length === 0) {
        setStatus(
            "That isn't a file from your device. Save the image first.",
            true
        );
        return;
    }

    handleFileList(dt.files);

});

// ---------- Reset ----------
removeButton.addEventListener("click", resetSelection);

function resetSelection() {

    selectionToken++;
    busy = false;

    selectedFile = null;
    fileInput.value = "";

    stopLoadingMessages();
    cancelAnimationFrame(countFrame);

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = null;
    }

    previewImage.removeAttribute("src");
    fileName.textContent = "";

    dropArea.hidden = false;
    previewContainer.hidden = true;

    showStage("none");

    setLoading(false);
    setButtonMode("analyze");
    setStatus("");
}

// ---------- Analyze ----------
function messageForStatus(status) {

    if (status === 413) {
        return "This image is too large for the server.";
    }

    if ([400, 415, 422].includes(status)) {
        return "We couldn't read this image. Please try another X-ray image.";
    }

    if (status === 429) {
        return "Too many requests. Please wait a moment.";
    }

    if (status >= 500) {
        return "Something went wrong on our side. Please try again.";
    }

    if (status === 404) {
        return "The analysis service wasn't found.";
    }

    return "The analysis failed. Please try again.";
}

class ApiError extends Error {}

analyzeButton.addEventListener("click", async () => {

    if (busy) return;

    if (analyzed) {
        showStage("none");
        analyzed = false;
    }

    if (!selectedFile) {
        setStatus("Please choose an image first.", true);
        return;
    }

    if (!navigator.onLine) {
        setStatus(
            "You appear to be offline. Check your internet connection.",
            true
        );
        return;
    }

    const formData = new FormData();

    // Only the image is sent. The backend always uses EfficientNetB0.
    formData.append("file", selectedFile);

    const controller = new AbortController();

    const timeout = setTimeout(
        () => controller.abort(),
        REQUEST_TIMEOUT_MS
    );

    const token = selectionToken;

    setLoading(true);
    setStatus("");
    showStage("loading");
    startLoadingMessages();

    try {

        const [response] = await Promise.all([

            fetch(API_URL, {
                method: "POST",
                body: formData,
                signal: controller.signal
            }),

            new Promise(resolve => setTimeout(resolve, MIN_LOADING_MS))

        ]);

        let data = null;

        try {
            data = await response.json();
        } catch {
            // Response was not JSON.
        }

        if (!response.ok) {
            throw new ApiError(messageForStatus(response.status));
        }

        if (!isValidResult(data)) {
            throw new ApiError(
                "We got an unexpected answer from the server."
            );
        }

        if (token !== selectionToken) return;

        stopLoadingMessages();

        displayResult(data);

        setLoading(false);
        setButtonMode("again");

    } catch (error) {

        if (token !== selectionToken) return;

        stopLoadingMessages();

        let message;

        if (error instanceof ApiError) {
            message = error.message;
        } else if (error && error.name === "AbortError") {
            message = "The analysis took too long. Please try again.";
        } else if (error instanceof TypeError) {
            message = "We couldn't reach the analysis service. Make sure it is running.";
        } else {
            message = "Something went wrong. Please try again.";
        }

        setStatus(message, true);
        showStage("none");

        setLoading(false);
        setButtonMode("analyze");

    } finally {
        clearTimeout(timeout);
    }

});

// ---------- Validate API Result ----------
function isValidResult(data) {

    if (!data || typeof data !== "object") {
        return false;
    }

    if (typeof data.predicted_class !== "string") {
        return false;
    }

    const confidence = Number(data.confidence);

    if (!Number.isFinite(confidence) || confidence < 0 || confidence > 100) {
        return false;
    }

    const label = data.predicted_class.trim().toLowerCase();

    return label === "fractured" || label === "not fractured";
}

// ---------- Result ----------
function countUp(el, target, duration = 1400, decimals = 1, delay = 300) {

    const begin = performance.now() + delay;

    function tick(now) {

        const t = Math.min(
            Math.max((now - begin) / duration, 0),
            1
        );

        const eased = 1 - Math.pow(1 - t, 3);

        el.textContent = (target * eased).toFixed(decimals) + "%";

        if (t < 1) {
            countFrame = requestAnimationFrame(tick);
        }

    }

    countFrame = requestAnimationFrame(tick);
}

function confidenceLabel(c) {

    if (c >= HIGH_CONFIDENCE) {
        return "Very sure";
    }

    if (c >= LOW_CONFIDENCE) {
        return "Fairly sure";
    }

    return "Not very sure";
}

function displayResult(data) {

    const isFractured =
        data.predicted_class.trim().toLowerCase() === "fractured";

    const confidence = Math.min(
        100,
        Math.max(0, Number(data.confidence))
    );

    resultContent.classList.toggle("fractured", isFractured);

    $("classIcon").innerHTML = isFractured
        ? ICON_ALERT
        : ICON_CHECK;

    $("verdictTitle").textContent = isFractured
        ? "Fractured"
        : "Not fractured";

    $("confLabel").textContent = confidenceLabel(confidence);

    showStage("result");

    const ring = $("ringFg");

    ring.style.strokeDashoffset = RING_LENGTH;

    requestAnimationFrame(() => requestAnimationFrame(() => {

        ring.style.strokeDashoffset =
            RING_LENGTH * (1 - confidence / 100);

    }));

    countUp($("confidence"), confidence, 1400, 0);

    setTimeout(() => {
        resultContent.scrollIntoView({
            behavior: "smooth",
            block: "nearest"
        });
    }, 400);

}

// ---------- Theme ----------
const themeToggle = $("themeToggle");
const rootEl = document.documentElement;
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");

function currentTheme() {
    return rootEl.dataset.theme === "dark" ? "dark" : "light";
}

function paintTheme(theme) {

    rootEl.dataset.theme = theme;

    themeToggle.setAttribute(
        "aria-checked",
        String(theme === "dark")
    );

    themeToggle.setAttribute(
        "aria-label",
        theme === "dark"
            ? "Switch to light mode"
            : "Switch to dark mode"
    );

}

paintTheme(currentTheme());

themeToggle.addEventListener("click", () => {

    const next = currentTheme() === "dark"
        ? "light"
        : "dark";

    try {
        localStorage.setItem("theme", next);
    } catch {}

    if (!document.startViewTransition || reduceMotion.matches) {

        rootEl.classList.add("theme-anim");

        paintTheme(next);

        setTimeout(() => {
            rootEl.classList.remove("theme-anim");
        }, 500);

        return;
    }

    const rect = themeToggle.getBoundingClientRect();

    const x = rect.left + rect.width / 2;
    const y = rect.top + rect.height / 2;

    const radius = Math.hypot(
        Math.max(x, innerWidth - x),
        Math.max(y, innerHeight - y)
    );

    const transition = document.startViewTransition(
        () => paintTheme(next)
    );

    transition.ready.then(() => {

        rootEl.animate(
            {
                clipPath: [
                    `circle(0px at ${x}px ${y}px)`,
                    `circle(${radius}px at ${x}px ${y}px)`
                ]
            },
            {
                duration: 750,
                easing: "cubic-bezier(.2, .7, .2, 1)",
                pseudoElement: "::view-transition-new(root)"
            }
        );

    }).catch(() => {});

});

// Follow system theme until user selects a preference.
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", e => {

    try {
        if (localStorage.getItem("theme")) return;
    } catch {}

    paintTheme(e.matches ? "dark" : "light");

});
