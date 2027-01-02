<template>
  <div>
    <div ref="plotElement"></div>
  </div>
</template>

<script>
// Loading Vega follows Solara's own vegalite.vue. Drawing doesn't: Solara makes a new
// chart each time, and waits until no other one came in for 100 ms.
module.exports = {
  async mounted() {
    [this.vega, this.vegaEmbed] = await this.loadVega();
    this.draw();
  },
  destroyed() {
    if (this.chart) this.chart.finalize();
  },
  unmounted() {
    this.$options.destroyed.call(this);
  },
  watch: {
    spec() {
      this.draw();
    },
  },
  methods: {
    async draw() {
      // One chart at a time. When they come in faster, only the last one is drawn.
      if (this.busy || !this.vega) return;
      this.busy = true;
      try {
        for (let drawn; drawn !== this.spec; ) {
          drawn = this.spec;
          await this.show(JSON.parse(JSON.stringify(drawn)));
        }
      } finally {
        this.busy = false;
      }
    },
    async show({ datasets = {}, ...spec }) {
      // Another size doesn't need a new chart, which would undo zooming in
      const size = {};
      for (const side of ["width", "height"]) {
        if (typeof spec[side] !== "number") continue;
        size[side] = spec[side];
        delete spec[side];
      }

      // Altair makes up new names for the datasets, parameters and views of every
      // chart. Number them instead, so that equal charts are equal.
      let text = JSON.stringify(spec);
      const generated = /"name":"(data-[0-9a-f]+|param_\d+|view_[0-9a-f_]+)"/g;
      const names = [...new Set([...text.matchAll(generated)].map((match) => match[1]))];
      names.forEach((name, i) => {
        text = text.replace(new RegExp(`\\b${name}\\b`, "g"), `name_${i}`);
      });

      if (text !== this.shown) {
        // view.finalize() isn't enough, the page would keep listening to clicks for the old chart
        if (this.chart) this.chart.finalize();
        const chart = { ...JSON.parse(text), ...size };
        this.chart = await this.vegaEmbed(this.$refs.plotElement, chart);
        this.shown = text;
      }
      const { view } = this.chart;
      Object.entries(size).forEach(([side, pixels]) => view[side](pixels));
      Object.entries(datasets).forEach(([name, values]) => {
        const rows = this.vega.changeset().remove(this.vega.truthy).insert(values);
        // A dataset that the user gave a name still has it
        view.change(names.includes(name) ? `name_${names.indexOf(name)}` : name, rows);
      });
      // resize, because the labels of the axes can get wider
      await view.resize().runAsync();
    },
    async loadVega() {
      await this.loadRequire();
      const names = ["vega", "vega-lite", "vega-embed"];
      names.forEach((name) => requirejs.undef(name));
      const cdn = this.getCdn();
      require.config({
        map: {
          "*": {
            vega: `${cdn}/vega@5/build/vega.min.js`,
            "vega-lite": `${cdn}/vega-lite@5/build/vega-lite.min.js`,
            "vega-embed": `${cdn}/vega-embed@6/build/vega-embed.min.js`,
          },
        },
      });
      return new Promise((resolve, reject) => {
        require(["vega", "vega-embed"], (...modules) => resolve(modules), reject);
      });
    },
    loadRequire() {
      if (window.requirejs) return Promise.resolve();
      return new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = `${this.getCdn()}/requirejs@2.3.6/require.js`;
        script.onload = resolve;
        script.onerror = reject;
        document.head.appendChild(script);
      });
    },
    getCdn() {
      if (this.cdn || window.solara) return this.cdn || window.solara.cdn;
      const lab = document.getElementById("jupyter-config-data");
      const base = lab ? JSON.parse(lab.textContent).baseUrl : document.body.dataset.baseUrl;
      return `${(base || document.baseURI).replace(/\/$/, "")}/_solara/cdn`;
    },
  },
};
</script>
