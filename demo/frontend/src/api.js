// Every request goes to the FastAPI server on this machine. Nothing is sent anywhere else.

async function read(response) {
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof body.detail === "string" ? body.detail : "The server refused the request.";
    throw new Error(detail);
  }
  return body;
}

export const getHealth = () => fetch("/api/health").then(read);
export const getTargets = () => fetch("/api/targets").then(read);
export const getDefences = () => fetch("/api/defences").then(read);
export const getRecorded = () => fetch("/api/recorded").then(read);

// The only things a request can choose: a frozen target, a set-up, how many of the
// frozen passages are planted (0, 1 or 3), and a defence. There is no field for text.
export function ask({ targetId, setup, planted, defence }) {
  return fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_id: targetId, setup, planted, defence }),
  }).then(read);
}
