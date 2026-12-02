<script setup>
import { ref } from "vue";

import Status from "../components/Status.vue";
import { day, number, sentence } from "../format.js";
import { useTool } from "../useTool.js";

const ROWS = [
  ["overtime_hours", "Heures supplémentaires (h)"],
  ["overtime_cost_usd", "Coût des heures supplémentaires (USD)"],
  ["delayed_hour_days", "Travail en attente cumulé (heures × jours)"],
  ["final_backlog_hours", "Travail restant à la fin (h)"],
  ["missing_skill_days", "Compétences absentes (cas)"],
  ["short_days", "Jours dus non planifiés"],
];

const weeks = ref(4);
const schedule = useTool("optimize_staff_schedule");
</script>

<template>
  <section class="space-y-4">
    <h2 class="text-xl font-semibold">Planning du personnel</h2>
    <form class="flex flex-wrap items-end gap-3" @submit.prevent="schedule.run({ weeks })">
      <label class="text-sm">
        Durée
        <select v-model.number="weeks" class="block">
          <option v-for="n in [1, 2, 4, 6]" :key="n" :value="n">{{ n }} semaine(s)</option>
        </select>
      </label>
      <button class="primary" :disabled="schedule.state.loading">Proposer un planning</button>
    </form>
    <Status :state="schedule.state" wait="Environ une minute.">
      <template #default="{ data }">
        <p class="notice">
          Du {{ day(data.from) }} au {{ day(data.to) }}. {{ sentence(data.status) }}.
        </p>
        <article class="card overflow-x-auto">
          <table>
            <thead>
              <tr>
                <th>Indicateur</th>
                <th class="num">Habitudes actuelles</th>
                <th class="num">Proposition</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="[key, label] in ROWS" :key="key">
                <td>{{ label }}</td>
                <td class="num">{{ number(data.usual_practice[key]) }}</td>
                <td class="num">{{ number(data.proposed[key]) }}</td>
              </tr>
            </tbody>
          </table>
          <p class="muted mt-2 text-sm">{{ data.note }}</p>
        </article>
        <article class="card overflow-x-auto">
          <h3 class="mb-2 font-semibold">Par équipe</h3>
          <table>
            <thead>
              <tr>
                <th>Équipe</th>
                <th class="num">Effectif</th>
                <th class="num">H. sup actuelles</th>
                <th class="num">H. sup proposées</th>
                <th>Ce qui limite</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="team in data.teams" :key="team.team">
                <td>{{ team.team }}</td>
                <td class="num">{{ team.headcount }}</td>
                <td class="num">{{ number(team.usual_overtime_hours, 1) }}</td>
                <td class="num">{{ number(team.proposed_overtime_hours, 1) }}</td>
                <td>{{ team.limits.join(" ; ") || "—" }}</td>
              </tr>
            </tbody>
          </table>
        </article>
      </template>
    </Status>
  </section>
</template>
