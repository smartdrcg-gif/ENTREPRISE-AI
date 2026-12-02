import tailwindcss from "@tailwindcss/vite";
import vue from "@vitejs/plugin-vue";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [vue(), tailwindcss()],
  server: {
    host: "127.0.0.1",
    // En développement, les appels d'API sont relayés au serveur local.
    proxy: { "/v1": "http://127.0.0.1:8000" },
  },
});
