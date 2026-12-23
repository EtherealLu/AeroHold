(() => {
    const original = window.AeroEvaluation;
    const assets = "operations-assets/";

    const airports = ["EGLL", "EGLC", "EIDW", "LFPG"];

    const models = [
        "Original-RF",
        "Single-RF",
        "Multi-RF",
        "Balanced-RF",
        "Balanced-RF-KNN"
    ];

    const names = {
        "Original-RF": "单源 RF",
        "Single-RF": "单源 RF（统一验证）",
        "Multi-RF": "多源 RF",
        "Balanced-RF": "机场平衡 RF",
        "Balanced-RF-KNN": "平衡 RF + KNN",
        "RF-KNN-All": "全量融合",
        "RF-KNN-Adaptive": "选择性融合",
        "KNN-Fallback": "KNN + RF"
    };

    const metrics = {
        f1: "窗口 F1",
        AP: "AP",
        event_f1: "事件 F1",
        temporal_iou: "时间 IoU"
    };

    const pct = v => (Number(v)*100).toFixed(2) + "%";
    const num = v => Number(v).toLocaleString("en-US");

    async function load(name) {
        const r = await fetch(assets + "multisource_" + name + ".json");
        if (!r.ok) throw Error(name + ": " + r.status);
        return r.json();
    }

    function panel(title, body) {
        return `<section class="ms-panel">
            <h3>${title}</h3>${body}
        </section>`;
    }

    function table(headers, rows) {
        return `<table class="ms-table">
            <thead><tr>${headers.map(v => `<th>${v}</th>`).join("")}</tr></thead>
            <tbody>${rows.map(r => `<tr>${r.map(v =>
                `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody>
        </table>`;
    }

    async function render(root) {
        const [data, macro, budget] = await Promise.all([
            load("coldstart_metrics"),
            load("source_test_macro"),
            load("retrieval_summary")
        ]);

        if (!root.isConnected) return;

        const target = data.filter(r => r.airport === "LFPG");
        const best = data.find(r =>
            r.airport === "LFPG" &&
            r.model === "Balanced-RF-KNN"
        );

        const matrix = `<div class="ms-matrix-tools">
            <span>指标</span>
            <select id="ms-metric">
                ${Object.entries(metrics).map(([k,v]) =>
                    `<option value="${k}">${v}</option>`).join("")}
            </select>
        </div><div id="ms-matrix"></div>`;

        const targetTable = table(
            ["模型","TP","FP","FN","Precision","Recall","F1","AP"],
            models.map(m => {
                const r = target.find(v => v.model === m);
                return [
                    names[m], r.TP, r.FP, r.FN,
                    pct(r.precision), pct(r.recall),
                    pct(r.f1), pct(r.AP)
                ];
            })
        );

        const eventTable = table(
            ["模型","参考","预测","匹配","事件 F1","时间 IoU"],
            models.map(m => {
                const r = target.find(v => v.model === m);
                return [
                    names[m], r.reference_events,
                    r.predicted_events, r.matched_events,
                    pct(r.event_f1), pct(r.temporal_iou)
                ];
            })
        );

        const macroTable = table(
            ["模型","F1","AP","事件 F1","时间 IoU"],
            macro.map(r => [
                names[r.model] || r.model,
                pct(r.f1), pct(r.AP),
                pct(r.event_f1), pct(r.temporal_iou)
            ])
        );

        const budgetTable = table(
            ["模型","查询次数","宏 F1"],
            budget.map(r => [
                names[r.model] || r.model,
                num(r.queries), pct(r.macro_f1)
            ])
        );

        root.innerHTML = `
            <div class="ms-dashboard">
                <header class="ms-heading">
                    <h2>多源机场泛化评价</h2>
                    <span>LFPG 留出机场</span>
                </header>
                <div class="ms-kpis">
                    ${[
                        ["LFPG 评价窗口",(best.TP+best.FP+best.FN+best.TN).toLocaleString("zh-CN")],
                        ["LFPG 融合模型 F1",pct(best.f1)]
                    ].map(([k,v]) =>
                        `<div><span>${k}</span><strong>${v}</strong></div>`
                    ).join("")}
                </div>
                <div class="ms-grid">
                    ${panel("跨机场性能矩阵",matrix)}
                    ${panel("源机场测试集 · 宏平均",macroTable)}
                    ${panel("LFPG · 窗口级评价",targetTable)}
                    ${panel("LFPG · 事件级评价",eventTable)}
                    ${panel("源机场验证集 · 检索预算",budgetTable)}
                </div>
            </div>`;

        function update() {
            const key = root.querySelector("#ms-metric").value;

            const rows = models.map(m => [
                names[m],
                ...airports.map(a => {
                    const r = data.find(v =>
                        v.airport === a && v.model === m
                    );

                    const v = Number(r[key]);

                    return `<span class="ms-heat"
                        style="--heat:${v.toFixed(4)};
                        color:${v > .65 ? "#fff" : "#243b49"}"
                        >${pct(v)}</span>`;
                })
            ]);

            root.querySelector("#ms-matrix").innerHTML =
                table(["模型", ...airports], rows) +
                `<div class="ms-legend">
                    <span>0%</span><i></i><span>100%</span>
                </div>`;
        }

        root.querySelector("#ms-metric")
            .addEventListener("change", update);

        update();
    }

    window.AeroEvaluation = {
        ...original,
        async render(root, alive) {
            root.innerHTML = `
                <div class="ms-tabs">
                    <button data-view="original">模型与算法评价</button>
                    <button data-view="multisource">跨机场泛化</button>
                </div>
                <div class="ms-content"></div>`;

            const body = root.querySelector(".ms-content");
            const buttons = root.querySelectorAll(".ms-tabs button");

            async function show(view) {
                buttons.forEach(b => b.classList.toggle(
                    "active", b.dataset.view === view
                ));

                const section = document.createElement("div");
                body.replaceChildren(section);

                try {
                    if (view === "original") {
                        await original.render(section, () =>
                            section.isConnected &&
                            (!alive || alive())
                        );
                    } else {
                        await render(section);
                    }
                } catch (err) {
                    section.textContent = err.message;
                }
            }

            buttons.forEach(b => b.onclick =
                () => show(b.dataset.view));

            await show("original");
        }
    };
})();
