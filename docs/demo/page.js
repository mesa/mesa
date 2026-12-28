// Connect Solara's page to the Python server in worker.js, instead of to a WebSocket.

const worker = new Worker("worker.js", { type: "module" });
let socket;

const status = document.createElement("div");
status.id = "demo-status";
status.style =
  "position:fixed; top:60%; width:100%; padding:1em; text-align:center; font-family:sans-serif; background:#fff; color:#222; z-index:9999";
document.addEventListener("DOMContentLoaded", () => document.body.append(status));

// Solara's sidebar is at least 400px wide, which covers a phone's whole screen
const style = document.createElement("style");
style.textContent =
  "@media (max-width: 600px) { .v-navigation-drawer { min-width: 0 !important; width: 90vw !important; } }";
document.head.append(style);

window.WebSocket = class extends EventTarget {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;
  readyState = 0;
  bufferedAmount = 0;
  protocol = "";

  constructor(url) {
    super();
    socket = this;
    const { pathname, searchParams } = new URL(url, location.href);
    const kernel = pathname.split("/").at(-2);
    worker.postMessage({ connect: [kernel, searchParams.get("session_id")] });
  }
  send(data) {
    worker.postMessage({ data });
  }
  close() {
    this.readyState = WebSocket.CLOSED;
    this.emit(new CloseEvent("close", { code: 1000 }));
  }
  emit(event) {
    this["on" + event.type]?.(event);
    this.dispatchEvent(event);
  }
};

worker.onmessage = ({ data: message }) => {
  if ("status" in message) {
    status.textContent = message.status;
    status.hidden = !message.status;
  } else if ("connected" in message) {
    socket.readyState = WebSocket.OPEN;
    socket.emit(new Event("open"));
  } else {
    socket.emit(new MessageEvent("message", { data: message.data }));
  }
};
