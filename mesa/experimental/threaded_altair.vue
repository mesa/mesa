<template>
    <div>
        <div ref="plotElement"></div>
    </div>
</template>
<script>
// Embeds the chart in a message, and then only changes the rows of its dataset.
// Loading Vega follows Solara's own vegalite.vue.
module.exports = {
    created() {
        this.view = null;
        this.number = 0;
        this.asked = 0;
        this.busy = false;
        this.pending = [this.message];
    },
    async mounted() {
        [this.vega, this.vegaEmbed] = await this.loadVega();
        this.applyPending();
    },
    destroyed() {
        if (this.view) {
            this.view.finalize();
        }
    },
    unmounted() {
        // Vue 3 has its own name for this
        this.$options.destroyed.call(this);
    },
    watch: {
        message(value) {
            this.pending.push(value);
            this.applyPending();
        },
    },
    methods: {
        async applyPending() {
            // One at a time, because embedding a chart takes a while
            if (this.busy || !this.vega) {
                return;
            }
            this.busy = true;
            while (this.pending.length) {
                await this.apply(this.pending.shift());
            }
            this.busy = false;
        },
        async apply(message) {
            if (message.number <= this.number) {
                return;
            }
            if (!message.spec && message.number !== this.number + 1) {
                // An update was missed, or this element was created again. More updates
                // can come in before the answer, so don't ask again for each of them
                if (Date.now() - this.asked > 1000) {
                    this.asked = Date.now();
                    this.resend();
                }
                return;
            }
            this.number = message.number;
            if (message.spec) {
                await this.embed(JSON.parse(JSON.stringify(message.spec)));
            }
            if (!message.remove.length && !message.add.length) {
                return;  // a space without agents has no rows
            }
            const removed = new Set(message.remove);
            const changes = this.vega.changeset()
                .remove((row) => removed.has(row.key))
                // Vega changes the rows it gets, so give it copies and not Vue's
                .insert(JSON.parse(JSON.stringify(message.add)));
            // resize, because the labels of the axes can get wider
            this.view.change('rows', changes).resize().run();
        },
        async embed(spec) {
            if (this.view) {
                this.view.finalize();
            }
            const options = {};
            if (spec.usermeta) {
                // Vega-Lite can sort points by one field only, and Vega by several
                const field = spec.usermeta.sort.map((name) => `datum["${name}"]`);
                options.patch = (chart) => {
                    chart.marks.filter((mark) => mark.sort)
                        .forEach((mark) => { mark.sort = { field }; });
                    return chart;
                };
            }
            this.view = (await this.vegaEmbed(this.$refs.plotElement, spec, options)).view;
        },
        async loadVega() {
            await this.loadRequire();
            requirejs.undef('vega');
            requirejs.undef('vega-lite');
            requirejs.undef('vega-embed');
            require.config({
                map: {
                    '*': {
                        'vega': `${this.getCdn()}/vega@5/build/vega.min.js`,
                        'vega-lite': `${this.getCdn()}/vega-lite@5/build/vega-lite.min.js`,
                        'vega-embed': `${this.getCdn()}/vega-embed@6/build/vega-embed.min.js`,
                    }
                }
            });
            return new Promise((resolve, reject) => {
                require(['vega', 'vega-embed'], (...modules) => resolve(modules), reject);
            });
        },
        loadRequire() {
            if (window.requirejs) {
                return Promise.resolve();
            }
            return new Promise((resolve, reject) => {
                const script = document.createElement('script');
                script.src = `${this.getCdn()}/requirejs@2.3.6/require.js`;
                script.onload = resolve;
                script.onerror = reject;
                document.head.appendChild(script);
            });
        },
        getJupyterBaseUrl() {
            if (document.getElementsByTagName('base').length) {
                return './';
            }
            const labConfigData = document.getElementById('jupyter-config-data');
            if (labConfigData) {
                return JSON.parse(labConfigData.textContent).baseUrl;
            }
            const base = document.body.dataset.baseUrl || document.baseURI;
            return base.endsWith('/') ? base : `${base}/`;
        },
        getCdn() {
            return window.solara ? window.solara.cdn : `${this.getJupyterBaseUrl()}_solara/cdn`;
        },
    },
};
</script>
