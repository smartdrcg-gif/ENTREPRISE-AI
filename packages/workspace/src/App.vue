<script setup>
import { computed, onMounted, onUnmounted, ref } from "vue";

import { getContext, session } from "./api.js";
import { day } from "./format.js";
import Alerts from "./pages/Alerts.vue";
import Forecasts from "./pages/Forecasts.vue";
import Overview from "./pages/Overview.vue";
import Planning from "./pages/Planning.vue";
import Replenishment from "./pages/Replenishment.vue";
import Scenarios from "./pages/Scenarios.vue";

// Une page n'apparaît que si le rôle a au moins un de ses outils. Le serveur contrôle
// de toute façon chaque appel.
const PAGES = [
  { id: "bord", label: "Tableau de bord", view: Overview, tools: ["get_business_kpis"] },
  {
    id: "previsions",
    label: "Prévisions",
    view: Forecasts,
    tools: ["forecast_sales", "forecast_cashflow", "forecast_workload"],
  },
  { id: "alertes", label: "Alertes", view: Alerts, tools: ["detect_anomalies"] },
  { id: "planning", label: "Planning", view: Planning, tools: ["optimize_staff_schedule"] },
  {
    id: "reappro",
    label: "Réappro",
    view: Replenishment,
    tools: ["optimize_replenishment"],
  },
  { id: "scenarios", label: "Scénarios", view: Scenarios, tools: ["simulate_scenario"] },
];

const context = ref(null);
const token = ref("");
const error = ref("");
const busy = ref(false);
const route = ref(window.location.hash.slice(1));

const pages = computed(() =>
  PAGES.filter((p) => p.tools.some((t) => context.value?.tools.includes(t))),
);
const current = computed(
  () => pages.value.find((p) => p.id === route.value) ?? pages.value[0] ?? null,
);

const follow = () => (route.value = window.location.hash.slice(1));
const go = (id) => {
  window.location.hash = id;
  route.value = id;
};

async function open() {
  busy.value = true;
  error.value = "";
  try {
    context.value = await getContext();
  } catch (problem) {
    error.value = problem.message;
    if (problem.status === 401) session.token = "";
  } finally {
    busy.value = false;
  }
}

function login() {
  session.token = token.value.trim();
  token.value = "";
  open();
}

function logout() {
  session.token = "";
  context.value = null;
}

onMounted(() => {
  window.addEventListener("hashchange", follow);
  if (session.token) open();
});
onUnmounted(() => window.removeEventListener("hashchange", follow));
</script>

<template>
  <main v-if="!context" class="mx-auto max-w-md p-6">
    <h1 class="mb-1 text-2xl font-semibold">Enterprise AI</h1>
    <p class="muted mb-4">Entrez le jeton d'accès affiché au démarrage du serveur.</p>
    <form class="card space-y-3" @submit.prevent="login">
      <label class="block text-sm">
        Jeton d'accès
        <input
          v-model="token"
          type="password"
          autocomplete="off"
          required
          class="mt-1 block w-full"
        />
      </label>
      <button class="primary" :disabled="busy">Ouvrir</button>
      <p v-if="error" class="notice" role="alert">{{ error }}</p>
    </form>
  </main>

  <div v-else class="mx-auto max-w-6xl p-4">
    <header class="mb-3 flex flex-wrap items-center justify-between gap-2">
      <div>
        <h1 class="text-2xl font-semibold">Enterprise AI</h1>
        <p class="muted text-sm">
          {{ context.tenant_id }} · rôle {{ context.role }} · données au
          {{ day(context.last_day) }}
        </p>
      </div>
      <button type="button" @click="logout">Fermer la session</button>
    </header>
    <p v-if="context.synthetic" class="notice mb-3">
      <strong>Données synthétiques :</strong> elles ne décrivent aucune entreprise réelle.
    </p>
    <nav class="mb-4 flex flex-wrap gap-2" aria-label="Pages">
      <button
        v-for="page in pages"
        :key="page.id"
        type="button"
        :aria-current="current?.id === page.id ? 'page' : undefined"
        @click="go(page.id)"
      >
        {{ page.label }}
      </button>
    </nav>
    <!-- Les pages restent en mémoire : un calcul long n'est pas perdu en changeant d'onglet. -->
    <KeepAlive>
      <component :is="current.view" v-if="current" :key="current.id" :context="context" />
    </KeepAlive>
    <p v-if="!current" class="notice">Aucune page n'est disponible pour votre rôle.</p>
  </div>
</template>
