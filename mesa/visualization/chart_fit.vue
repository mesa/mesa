<template>
  <div style="display: none"></div>
</template>

<script>
module.exports = {
  mounted() {
    // The class of the card in Vue 3 and in Vue 2
    this.card = this.$el.closest(".vgl-item, .vue-grid-item");
    if (!this.card) {
      return;
    }
    this.timer = null;
    this.observer = new ResizeObserver(() => this.schedule());
    this.observer.observe(this.card);
    this.mutations = new MutationObserver(() => this.schedule());
    this.mutations.observe(this.card, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["width", "height", "style"],
    });
    this.schedule();
  },
  destroyed() {
    if (this.observer) this.observer.disconnect();
    if (this.mutations) this.mutations.disconnect();
    clearTimeout(this.timer);
  },
  unmounted() {
    this.$options.destroyed.call(this);
  },
  methods: {
    schedule() {
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.report(), 150);
    },
    report() {
      const canvas = this.card.querySelector(".vega-embed canvas, .vega-embed svg");
      if (!canvas) return;
      const style = getComputedStyle(this.card);
      const card = [
        this.card.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight),
        this.card.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom),
      ];
      const box = canvas.getBoundingClientRect();
      this.measured({ card: card, chart: [box.width, box.height] });
    },
  },
};
</script>
