<script setup>
defineProps({ state: { type: Object, required: true }, wait: { type: String, default: "" } });
</script>

<template>
  <p v-if="state.loading" class="muted" role="status">Calcul en cours… {{ wait }}</p>
  <p v-else-if="state.error" class="notice" role="alert">{{ state.error }}</p>
  <template v-else-if="state.data">
    <ul v-if="state.data.model?.warnings?.length" class="notice">
      <li v-for="text in state.data.model.warnings" :key="text">Prudence : {{ text }}.</li>
    </ul>
    <slot :data="state.data" />
  </template>
</template>
