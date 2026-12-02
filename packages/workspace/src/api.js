// Seul point d'échange avec le serveur. Le jeton reste dans l'onglet (sessionStorage).

const KEY = "ea-token";

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

export const session = {
  get token() {
    return sessionStorage.getItem(KEY) || "";
  },
  set token(value) {
    if (value) sessionStorage.setItem(KEY, value);
    else sessionStorage.removeItem(KEY);
  },
};

function explain(status, detail) {
  if (status === 401) return "Jeton absent ou invalide.";
  if (status === 403) return "Votre rôle ne permet pas cette action.";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join(" ; ");
  return `Erreur du serveur (${status}).`;
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, {
      ...options,
      headers: { Authorization: `Bearer ${session.token}`, ...options.headers },
    });
  } catch {
    throw new ApiError(0, "Serveur injoignable. Est-il démarré ?");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(response.status, explain(response.status, body?.detail));
  return body;
}

export const getContext = () => request("/v1/context");

export async function callTool(name, args = {}, { confirm = false } = {}) {
  const headers = { "Content-Type": "application/json" };
  if (confirm) headers["X-Confirm"] = "yes";
  // Les champs vides ne sont pas envoyés : le serveur applique ses valeurs par défaut.
  const filled = Object.fromEntries(
    Object.entries(args).filter(([, v]) => v !== "" && v !== null && v !== undefined),
  );
  const result = await request(`/v1/${name}`, {
    method: "POST",
    headers,
    body: JSON.stringify(filled),
  });
  return result.data;
}
