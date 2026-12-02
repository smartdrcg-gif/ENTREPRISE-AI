<script setup>
import { reactive } from "vue";

import { callTool } from "../api.js";
import Status from "../components/Status.vue";
import { day, number } from "../format.js";
import { useTool } from "../useTool.js";

const props = defineProps({ context: { type: Object, required: true } });
const canAnswer = props.context.tools.includes("submit_recommendation_feedback");

const FAMILIES = {
  expense: "Dépenses",
  site_activity: "Activité d'un site",
  absence: "Absences",
  stock: "Stocks",
  supplier: "Fournisseurs",
  churn: "Clients",
};
// L'icône accompagne toujours le mot : la couleur seule ne porte aucune information.
const LEVELS = { élevée: "▲", moyenne: "◆", faible: "●" };

const filters = reactive({ min_severity: 0 });
const alerts = useTool("detect_anomalies");
const answers = reactive({});
const refresh = () => alerts.run({ min_severity: filters.min_severity, limit: 50 });
refresh();

async function answer(alert, verdict, label) {
  // L'écriture n'a lieu qu'après une confirmation explicite de la personne.
  if (!window.confirm(`Enregistrer « ${label} » pour l'alerte ${alert.alert_id} ?`)) return;
  try {
    await callTool(
      "submit_recommendation_feedback",
      { recommendation_id: alert.alert_id, verdict },
      { confirm: true },
    );
    answers[alert.alert_id] = `Enregistré : ${label}`;
  } catch (error) {
    answers[alert.alert_id] = error.message;
  }
}
</script>

<template>
  <section class="space-y-4">
    <h2 class="text-xl font-semibold">Alertes</h2>
    <form class="flex flex-wrap items-end gap-3" @submit.prevent="refresh">
      <label class="text-sm">
        Gravité minimale
        <select v-model.number="filters.min_severity" class="block">
          <option :value="0">Toutes</option>
          <option :value="40">Moyenne et élevée</option>
          <option :value="70">Élevée</option>
        </select>
      </label>
      <button class="primary" :disabled="alerts.state.loading">Actualiser</button>
    </form>
    <Status :state="alerts.state" wait="La première analyse peut prendre une minute.">
      <template #default="{ data }">
        <p class="notice">{{ data.note }}</p>
        <p class="muted text-sm">
          {{ data.total }} alerte(s) du {{ day(data.start) }} au {{ day(data.end) }}.
        </p>
        <article v-for="alert in data.alerts" :key="alert.alert_id" class="card">
          <p class="text-sm">
            <strong>{{ LEVELS[alert.severity_label] }} Gravité {{ alert.severity_label }}</strong>
            ({{ alert.severity }}/100) · {{ FAMILIES[alert.family] ?? alert.family }} · depuis le
            {{ day(alert.start_date) }} · {{ alert.incident_id }}
          </p>
          <p class="my-1">{{ alert.message }}</p>
          <p class="muted text-sm">
            Impact estimé : {{ number(alert.estimated_impact_usd) }} USD
          </p>
          <div v-if="canAnswer" class="mt-2 flex flex-wrap items-center gap-2 text-sm">
            <template v-if="!answers[alert.alert_id]">
              <button type="button" @click="answer(alert, 'relevant', 'Pertinente')">
                Pertinente
              </button>
              <button type="button" @click="answer(alert, 'false_positive', 'Fausse alerte')">
                Fausse alerte
              </button>
            </template>
            <span v-else role="status">{{ answers[alert.alert_id] }}</span>
          </div>
        </article>
      </template>
    </Status>
  </section>
</template>
