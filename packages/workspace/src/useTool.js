import { reactive } from "vue";

import { callTool } from "./api.js";

// État d'un appel d'outil : en cours, résultat ou message d'erreur.
export function useTool(name) {
  const state = reactive({ loading: false, data: null, error: "" });
  let latest = 0;
  async function run(args, options) {
    const mine = ++latest;
    state.loading = true;
    state.error = "";
    try {
      const data = await callTool(name, args, options);
      if (mine === latest) state.data = data;
    } catch (error) {
      if (mine === latest) {
        state.error = error.message;
        state.data = null;
      }
    } finally {
      if (mine === latest) state.loading = false;
    }
  }
  return { state, run };
}
