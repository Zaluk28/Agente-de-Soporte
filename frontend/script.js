const chatWidget = document.querySelector("#chatWidget");
const chatToggle = document.querySelector("#chatToggle");
const closeChat = document.querySelector("#closeChat");
const form = document.querySelector("#chatForm");
const input = document.querySelector("#messageInput");
const messages = document.querySelector("#messages");

const sessionId =
  localStorage.getItem("cmsd_session_id") || crypto.randomUUID();
localStorage.setItem("cmsd_session_id", sessionId);

chatToggle.addEventListener("click", () => {
  chatWidget.classList.add("open");
  input.focus();
});

closeChat.addEventListener("click", () => {
  chatWidget.classList.remove("open");
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text) return;

  addMessage(text, "user");
  input.value = "";
  const loading = addMessage("Consultando la base de conocimiento...", "bot");

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: text }),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || "No se pudo contactar al agente.");
    }

    const data = await response.json();
    loading.remove();
    const sources =
      data.sources && data.sources.length
        ? `<span class="sources">Fuentes: ${data.sources.join(", ")}</span>`
        : "";
    addMessage(`${escapeHtml(data.answer)}${sources}`, "bot", true);
  } catch (error) {
    loading.remove();
    addMessage(error.message, "bot error");
  }
});

function addMessage(content, type, html = false) {
  const bubble = document.createElement("div");
  bubble.className = `message ${type}`;
  if (html) {
    bubble.innerHTML = content;
  } else {
    bubble.textContent = content;
  }
  messages.appendChild(bubble);
  messages.scrollTop = messages.scrollHeight;
  return bubble;
}

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = value;
  return div.innerHTML;
}
