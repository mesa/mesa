// Run Solara's server and Mesa in the browser, with Pyodide.
const showStatus = (status) => postMessage({ status });

async function start() {
  showStatus("Loading Python. This takes about half a minute.");
  const config = await (await fetch("config.json")).json();
  const files = fetch("python.zip");
  const { loadPyodide } = await import(`${config.pyodide}pyodide.mjs`);
  const python = await loadPyodide({ packages: config.packages });
  showStatus("Loading Mesa…");
  python.unpackArchive(await (await files).arrayBuffer(), "zip");
  const server = python.pyimport("server");
  showStatus("");
  return server;
}

const started = start().catch((error) => {
  showStatus(`The demo could not start: ${error.message}`);
  throw error;
});

const send = (data) =>
  // Bytes from Python are only valid during this call, so copy them
  postMessage({ data: typeof data === "string" ? data : data.slice().buffer });

let receive;

// Awaiting the same promise keeps the messages in order
onmessage = async ({ data: message }) => {
  const server = await started;
  if (message.connect) {
    receive = server.connect(...message.connect, send);
    postMessage({ connected: true });
  } else {
    receive(message.data);
  }
};
