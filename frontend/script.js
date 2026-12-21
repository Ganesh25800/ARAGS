// ==================================================
// APPLICATION STATE
// ==================================================

let currentSession = null;

let selectedDocuments = [];

let isProcessing = false;

let processingMessage = null;

let processingTimer = null;

let processingStartedAt = null;

const MAX_DOCUMENTS = 2;

const MAX_FILE_SIZE = 65 * 1024 * 1024;

const LOGO_PATH = "/static/logo.webp";


// ==================================================
// DOM ELEMENTS
// ==================================================

const chatForm = document.getElementById(
    "chat-form"
);

const chatMessages = document.getElementById(
    "chat-messages"
);

const messageInput = document.getElementById(
    "message-input"
);

const sendButton = document.getElementById(
    "send-btn"
);

const chatStatus = document.getElementById(
    "chat-status"
);

const attachButton = document.getElementById(
    "attach-btn"
);

const documentInput = document.getElementById(
    "document-input"
);

const attachedDocuments = document.getElementById(
    "attached-documents"
);


// ==================================================
// SCROLL MANAGEMENT
// ==================================================

function scrollToLatestMessage() {

    requestAnimationFrame(() => {

        chatMessages.scrollTop =
            chatMessages.scrollHeight;
    });
}


// ==================================================
// SCREEN NAVIGATION
// ==================================================

function showScreen(screenId) {

    const targetScreen = document.getElementById(
        screenId
    );

    if (!targetScreen) {

        console.error(
            "Screen not found:",
            screenId
        );

        return;
    }

    document.querySelectorAll(".screen").forEach(
        screen => screen.classList.remove("active")
    );

    targetScreen.classList.add("active");

    window.scrollTo(0, 0);

    if (screenId === "chat-page") {

        scrollToLatestMessage();
    }
}


// ==================================================
// LANDING PAGE
// ==================================================

document.getElementById("get-started-btn")
    .addEventListener("click", () => {

        showScreen("privacy-page");
    });


// ==================================================
// CREATE GUEST SESSION
// ==================================================

async function createGuestSession() {

    const response = await fetch(
        "/api/session/start",
        {
            method: "POST",
            credentials: "same-origin"
        }
    );

    const result = await response.json();

    if (!response.ok) {

        throw new Error(
            result.detail ||
            "Unable to create session."
        );
    }

    return result;
}


// ==================================================
// PRIVACY PAGE
// ==================================================

document.getElementById("got-it-btn")
    .addEventListener("click", async () => {

        const button = document.getElementById(
            "got-it-btn"
        );

        const originalContent = button.innerHTML;

        button.disabled = true;

        button.textContent = "Starting session...";

        try {

            currentSession =
                await createGuestSession();

            showScreen("chat-page");

            messageInput.focus();

        } catch (error) {

            alert(error.message);

        } finally {

            button.disabled = false;

            button.innerHTML = originalContent;
        }
    });


// ==================================================
// NAVIGATION BUTTONS
// ==================================================

document.getElementById("chat-home-btn")
    .addEventListener("click", () => {

        showScreen("chat-page");
    });

document.getElementById("about-btn")
    .addEventListener("click", () => {

        showScreen("about-page");
    });

document.getElementById("about-back-btn")
    .addEventListener("click", () => {

        showScreen("chat-page");
    });

document.getElementById("browse-btn")
    .addEventListener("click", () => {

        showScreen("browse-page");
    });

document.getElementById("browse-back-btn")
    .addEventListener("click", () => {

        showScreen("chat-page");
    });


// ==================================================
// SEND BUTTON STATE
// ==================================================

function updateSendButton() {

    const hasQuery =
        messageInput.value.trim().length > 0;

    const hasDocuments =
        selectedDocuments.length > 0;

    sendButton.disabled = (
        isProcessing ||
        (!hasQuery && !hasDocuments)
    );
}


// ==================================================
// MESSAGE INPUT
// ==================================================

function resizeMessageInput() {

    messageInput.style.height = "auto";

    messageInput.style.height = Math.min(
        messageInput.scrollHeight,
        160
    ) + "px";
}

messageInput.addEventListener("input", () => {

    resizeMessageInput();

    updateSendButton();
});

messageInput.addEventListener("keydown", event => {

    if (
        event.key === "Enter" &&
        !event.shiftKey &&
        !event.isComposing
    ) {

        event.preventDefault();

        if (!sendButton.disabled) {

            chatForm.requestSubmit();
        }
    }
});


// ==================================================
// CREATE ASSISTANT AVATAR
// ==================================================

function createAssistantAvatar() {

    const avatar = document.createElement("img");

    avatar.src = LOGO_PATH;

    avatar.alt = "";

    avatar.className = "assistant-avatar";

    avatar.width = 36;

    avatar.height = 36;

    return avatar;
}


// ==================================================
// REMOVE WELCOME MESSAGE
// ==================================================

function removeWelcomeMessage() {

    const welcome = document.getElementById(
        "chat-welcome"
    );

    if (welcome) {

        welcome.remove();
    }
}


// ==================================================
// ADD CHAT MESSAGE
// ==================================================

function addMessage(role, text) {

    removeWelcomeMessage();

    const message = document.createElement("div");

    message.classList.add("message");

    if (role === "user") {

        message.classList.add("user-message");

        message.textContent = text;

        chatMessages.appendChild(message);

        scrollToLatestMessage();

        return message;
    }

    message.classList.add("assistant-message");

    const avatar = createAssistantAvatar();

    const content = document.createElement("div");

    content.className = "assistant-message-content";

    content.textContent = text;

    message.appendChild(avatar);

    message.appendChild(content);

    chatMessages.appendChild(message);

    scrollToLatestMessage();

    return content;
}


// ==================================================
// PROCESSING LABEL
// ==================================================

function getProcessingInformation(query, documents) {

    if (documents.length > 0 && query) {

        return {
            label: "Processing documents and question",
            description:
                "Large or scanned documents may take longer."
        };
    }

    if (documents.length > 0) {

        return {
            label: "Processing your documents",
            description:
                "Preparing your documents for retrieval."
        };
    }

    return {
        label: "Thinking",
        description:
            "Working on your response."
    };
}


// ==================================================
// FORMAT ELAPSED TIME
// ==================================================

function formatElapsedTime(seconds) {

    if (seconds < 60) {

        return `${seconds}s`;
    }

    const minutes = Math.floor(seconds / 60);

    const remainingSeconds = seconds % 60;

    return `${minutes}m ${remainingSeconds}s`;
}


// ==================================================
// SHOW PROCESSING INDICATOR
// ==================================================

function showProcessingIndicator(query, documents) {

    removeProcessingIndicator();

    removeWelcomeMessage();

    const information = getProcessingInformation(
        query,
        documents
    );

    const message = document.createElement("div");

    message.className =
        "message assistant-message processing-message";

    message.setAttribute("role", "status");

    const avatar = createAssistantAvatar();

    const content = document.createElement("div");

    content.className =
        "assistant-message-content processing-content";

    const header = document.createElement("div");

    header.className = "processing-header";

    const label = document.createElement("span");

    label.className = "processing-label";

    label.textContent = information.label;

    const dots = document.createElement("span");

    dots.className = "thinking-dots";

    dots.setAttribute("aria-hidden", "true");

    for (let index = 0; index < 3; index++) {

        const dot = document.createElement("span");

        dot.className = "thinking-dot";

        dots.appendChild(dot);
    }

    header.appendChild(label);

    header.appendChild(dots);

    const description = document.createElement("div");

    description.className =
        "processing-description";

    description.textContent =
        information.description;

    const elapsed = document.createElement("div");

    elapsed.className = "processing-elapsed";

    elapsed.textContent = "Elapsed: 0s";

    elapsed.setAttribute("aria-hidden", "true");

    content.appendChild(header);

    content.appendChild(description);

    content.appendChild(elapsed);

    message.appendChild(avatar);

    message.appendChild(content);

    chatMessages.appendChild(message);

    processingMessage = message;

    processingStartedAt = performance.now();

    processingTimer = window.setInterval(() => {

        const seconds = Math.floor(
            (
                performance.now() -
                processingStartedAt
            ) / 1000
        );

        elapsed.textContent =
            `Elapsed: ${formatElapsedTime(seconds)}`;

    }, 1000);

    scrollToLatestMessage();
}


// ==================================================
// REMOVE PROCESSING INDICATOR
// ==================================================

function removeProcessingIndicator() {

    if (processingTimer !== null) {

        window.clearInterval(processingTimer);

        processingTimer = null;
    }

    if (processingMessage) {

        processingMessage.remove();

        processingMessage = null;
    }

    processingStartedAt = null;
}


// ==================================================
// SET PROCESSING STATE
// ==================================================

function setProcessingState(processing) {

    isProcessing = processing;

    attachButton.disabled = processing;

    documentInput.disabled = processing;

    messageInput.disabled = processing;

    chatForm.classList.toggle(
        "is-processing",
        processing
    );

    sendButton.classList.toggle(
        "is-processing",
        processing
    );

    messageInput.placeholder = processing
        ? "Please wait..."
        : "Ask anything...";

    sendButton.setAttribute(
        "aria-label",
        processing ? "Processing request" : "Send message"
    );

    chatForm.setAttribute(
        "aria-busy",
        String(processing)
    );

    updateSendButton();
}


// ==================================================
// CLEAR MESSAGE COMPOSER
// ==================================================

function clearComposer() {

    messageInput.value = "";

    messageInput.style.height = "auto";

    selectedDocuments = [];

    documentInput.value = "";

    renderAttachedDocuments();
}


// ==================================================
// RESTORE MESSAGE COMPOSER
// ==================================================

function restoreComposer(query, documents) {

    messageInput.value = query;

    selectedDocuments = [...documents];

    resizeMessageInput();

    renderAttachedDocuments();
}


// ==================================================
// DOCUMENT ATTACHMENT
// ==================================================

attachButton.addEventListener("click", () => {

    if (!isProcessing) {

        documentInput.click();
    }
});

documentInput.addEventListener("change", () => {

    if (isProcessing) {

        return;
    }

    const files = Array.from(
        documentInput.files
    );

    for (const file of files) {

        if (
            selectedDocuments.length >=
            MAX_DOCUMENTS
        ) {

            alert(
                "Maximum 2 documents per upload."
            );

            break;
        }

        const extension = file.name
            .split(".")
            .pop()
            .toLowerCase();

        if (!["pdf", "txt"].includes(extension)) {

            alert(
                "Only PDF and TXT files are supported."
            );

            continue;
        }

        if (extension === "txt") {

            alert("TXT ingestion is coming soon.");

            continue;
        }

        if (file.size === 0) {

            alert(
                "Empty documents are not supported."
            );

            continue;
        }

        if (file.size > MAX_FILE_SIZE) {

            alert(
                "Maximum document size is 65 MB."
            );

            continue;
        }

        const duplicate = selectedDocuments.some(
            existing =>
                existing.name === file.name &&
                existing.size === file.size &&
                existing.lastModified === file.lastModified
        );

        if (duplicate) {

            continue;
        }

        selectedDocuments.push(file);
    }

    renderAttachedDocuments();

    documentInput.value = "";
});


// ==================================================
// RENDER ATTACHED DOCUMENTS
// ==================================================

function renderAttachedDocuments() {

    attachedDocuments.replaceChildren();

    selectedDocuments.forEach((file, index) => {

        const chip = document.createElement("div");

        chip.className = "document-chip";

        const name = document.createElement("span");

        name.textContent = file.name;

        const removeButton = document.createElement(
            "button"
        );

        removeButton.type = "button";

        removeButton.className = "remove-document";

        removeButton.textContent = "×";

        removeButton.disabled = isProcessing;

        removeButton.setAttribute(
            "aria-label",
            `Remove ${file.name}`
        );

        removeButton.addEventListener("click", () => {

            if (isProcessing) {

                return;
            }

            selectedDocuments.splice(index, 1);

            renderAttachedDocuments();
        });

        chip.appendChild(name);

        chip.appendChild(removeButton);

        attachedDocuments.appendChild(chip);
    });

    if (!isProcessing) {

        if (selectedDocuments.length > 0) {

            chatStatus.textContent =
                `Temporary guest session · ` +
                `${selectedDocuments.length}/2 documents selected`;

        } else {

            chatStatus.textContent =
                "Temporary guest session · Maximum 2 documents";
        }
    }

    updateSendButton();
}


// ==================================================
// SEND REQUEST TO API
// ==================================================

async function sendChatRequest(query, documents) {

    const formData = new FormData();

    formData.append("query", query);

    documents.forEach(file => {

        formData.append("files", file);
    });

    let response;

    try {

        response = await fetch(
            "/api/chat",
            {
                method: "POST",
                credentials: "same-origin",
                body: formData
            }
        );

    } catch (error) {

        throw new Error(
            "Unable to connect to ARAGS. " +
            "Please check your connection and server."
        );
    }

    if (response.status === 401) {

        currentSession = null;
    }

    let result;

    try {

        result = await response.json();

    } catch (error) {

        throw new Error(
            "The server returned an invalid response."
        );
    }

    if (!response.ok) {

        throw new Error(
            typeof result.detail === "string"
                ? result.detail
                : "Unable to process request."
        );
    }

    return result;
}


// ==================================================
// RENDER INDEXING RESPONSE
// ==================================================

function renderIndexingResponse(indexingResult) {

    const documents =
        indexingResult.documents || [];

    const lines = [
        "Your documents have been processed successfully."
    ];

    documents.forEach(document => {

        lines.push(
            `\n📄 ${document.document_name}`
        );

        lines.push(
            `Indexed chunks: ${document.indexed_points}`
        );

        if (
            document.quality_status ===
            "needs_review"
        ) {

            lines.push(
                "Extraction quality: Needs review"
            );
        }
    });

    lines.push(
        "\nYou can now ask questions about your documents."
    );

    addMessage(
        "assistant",
        lines.join("\n")
    );
}



// ==================================================
// FRONTEND TEXT STREAMING
// ==================================================

async function streamText(element, text) {

    const characters = Array.from(text);

    const charactersPerFrame = 3;

    const delay = 35;

    element.textContent = "";

    const textNode = document.createTextNode("");

    element.appendChild(textNode);

    for (
        let index = 0;
        index < characters.length;
        index += charactersPerFrame
    ) {

        textNode.appendData(
            characters.slice(
                index,
                index + charactersPerFrame
            ).join("")
        );

        scrollToLatestMessage();

        await new Promise(resolve => {
            setTimeout(resolve, delay);
        });
    }
}

// ==================================================
// RENDER GENERATION RESPONSE
// ==================================================

async function renderGenerationResponse(generationResult) {

    const answer =
        generationResult.response ||
        "No response was generated.";

    const status = generationResult.status;

    const proof = generationResult.proof || {};

    const message = addMessage(
        "assistant",
        ""
    );

    // Stream the completed backend response.

    await streamText(message, answer);

    // Display supporting evidence after streaming.

    const proofEntries = Object.entries(proof);

    if (
        status === "completed" &&
        proofEntries.length > 0
    ) {

        const details = document.createElement(
            "details"
        );

        details.style.marginTop = "16px";

        const summary = document.createElement(
            "summary"
        );

        summary.textContent =
            `Supporting evidence (${proofEntries.length}) — unverified`;

        summary.style.cursor = "pointer";

        summary.style.fontSize = "13px";

        details.appendChild(summary);

        proofEntries.forEach(([key, value]) => {

            const evidence = document.createElement(
                "p"
            );

            evidence.textContent = `${key}: ${value}`;

            evidence.style.fontSize = "13px";

            evidence.style.marginTop = "12px";

            details.appendChild(evidence);
        });

        message.appendChild(details);
    }

    scrollToLatestMessage();
}

// ==================================================
// IDENTIFY AND RENDER API RESPONSE
// ==================================================

async function renderChatResponse(apiResponse) {

    const task = apiResponse.task;

    const result = apiResponse.result;

    if (!result) {

        throw new Error(
            "Invalid response from ARAGS."
        );
    }

    if (task === "document") {

        renderIndexingResponse(result);

    } else if (task === "question") {

        await renderGenerationResponse(result);

    } else if (task === "document+question") {

        renderIndexingResponse(
            result.indexing_result
        );

        await renderGenerationResponse(
            result.generation_result
        );

    } else {

        throw new Error(
            "Unknown response type."
        );
    }
}


// ==================================================
// RENDER REQUEST ERROR
// ==================================================

function renderRequestError(error) {

    const content = addMessage(
        "assistant",
        `Request failed: ${error.message}`
    );

    content.parentElement.classList.add(
        "request-error"
    );
}


// ==================================================
// CHAT FORM SUBMISSION
// ==================================================

chatForm.addEventListener("submit", async event => {

    event.preventDefault();

    if (isProcessing) {

        return;
    }

    if (!currentSession) {

        alert(
            "Your session has expired. " +
            "Start a new session."
        );

        window.location.reload();

        return;
    }

    // Preserve submitted data before clearing
    // the composer.

    const query = messageInput.value.trim();

    const documents = [...selectedDocuments];

    if (!query && documents.length === 0) {

        return;
    }

    // Prevent simultaneous requests.

    setProcessingState(true);

    // Display the submitted user message.

    const messageParts = [];

    documents.forEach(file => {

        messageParts.push(
            `📄 ${file.name}`
        );
    });

    if (query) {

        messageParts.push(query);
    }

    addMessage(
        "user",
        messageParts.join("\n\n")
    );

    // Immediately clear the composer.
    // Do not wait for the backend response.

    clearComposer();

    // Immediately show animated feedback.

    showProcessingIndicator(
        query,
        documents
    );

    chatStatus.textContent =
        "Request in progress...";

    try {

        // Send preserved query and documents
        // to the existing backend API.

        const result = await sendChatRequest(
            query,
            documents
        );

        // Remove loading animation.

        removeProcessingIndicator();

        // Display actual response.

        renderChatResponse(result);

    } catch (error) {

        removeProcessingIndicator();

        renderRequestError(error);

        // Restore submitted input so the user
        // does not lose their message or files.

        restoreComposer(
            query,
            documents
        );

    } finally {

        // Ensure no loading indicator or timer
        // remains after the request finishes.

        removeProcessingIndicator();

        setProcessingState(false);

        renderAttachedDocuments();

        updateSendButton();

        scrollToLatestMessage();

        if (
            document.getElementById("chat-page")
                .classList.contains("active")
        ) {

            messageInput.focus();
        }
    }
});


// ==================================================
// INITIALIZATION
// ==================================================

updateSendButton();