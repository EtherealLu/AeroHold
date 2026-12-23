window.AeroEvaluation = (() => {
    const esc = s => String(s ?? "").replace(/[&<>"']/g,c=>({
        "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"
    }[c]));

    const pct = v => v == null || !Number.isFinite(Number(v))
        ? "—" : (Number(v)*100).toFixed(2)+"%";

    const num = v => v == null
        ? "—" : Number(v).toLocaleString("en-US");

    const dec = v => v == null ? "—" : Number(v).toFixed(3);

    async function load(name) {
        const r = await fetch(`operations-assets/${name}.json`);
        if(!r.ok) throw Error(`${name}: HTTP ${r.status}`);
        return r.json();
    }

    function table(headers,rows) {
        return `<div class="op-scroll"><table>
            <thead><tr>${headers.map(x=>`<th>${esc(x)}</th>`).join("")}</tr></thead>
            <tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody>
            </table></div>`;
    }

    function panel(title,body) {
        return `<div class="op-panel" style="margin-bottom:15px">
            <div class="op-head"><h2>${title}</h2></div>${body}</div>`;
    }

    function bars(rows,key) {
        return `<div class="op-body">${rows.map(r=>`
            <div style="display:grid;grid-template-columns:145px 1fr 65px;
                gap:12px;align-items:center;margin:12px 0">
                <span>${esc(r.model||r.method)}</span>
                <div style="background:#eaf0f0;height:17px">
                    <div style="height:100%;width:${Math.max(0,Math.min(100,Number(r[key])*100))}%;
                    background:${(r.model||r.method)==="RF-KNN-Adaptive"?"#217c79":"#88a9af"}"></div>
                </div>
                <span style="text-align:right">${pct(r[key])}</span>
            </div>`).join("")}</div>`;
    }

    async function render(root,alive) {
        const [validation,final,events,retrieval,runtime] = await Promise.all(
            ["validation_metrics","final_metrics","event_metrics",
             "retrieval_summary","retrieval_runtime"].map(load)
        );

        if(!alive())return;

        root.innerHTML=`<h1>算法实验与性能评价</h1>

        <div class="op-panel" style="margin-bottom:15px">
            <div class="op-head">
                <h2>独立测试与跨机场验证</h2>
                <select id="eval-dataset">
                    <option value="egll_test">EGLL 独立测试集</option>
                    <option value="eglc_transfer">EGLC 跨机场验证</option>
                </select>
            </div>
            <div id="eval-final"></div>
        </div>

        <div class="op-grid op-equal">
            ${panel("窗口级 F1 对比",'<div id="eval-f1"></div>')}
            ${panel("事件级时间 IoU",'<div id="eval-iou"></div>')}
        </div>

        ${panel("连续等待事件重建",'<div id="eval-events"></div>')}

        ${panel("EGLL 分类模型验证实验",table(
            ["模型","Precision","Recall","F1","AUPR","FP","FN"],
            validation.map(r=>[
                r.model,pct(r.precision),pct(r.recall),
                pct(r.f1),pct(r.aupr??r.AUPR),num(r.FP),num(r.FN)
            ])
        ))}

        ${panel("Milvus 检索增强消融实验",table(
            ["方法","检索次数","Precision","Recall","F1","AP"],
            retrieval.map(r=>[
                r.model,num(r.queries),pct(r.precision),
                pct(r.recall),pct(r.f1),pct(r.AP)
            ])
        ))}

        ${panel("自适应检索运行开销",table(
            ["数据集","窗口数","检索次数","触发率","检索与融合耗时 s"],
            runtime.map(r=>[
                r.dataset==="egll_test"?"EGLL 独立测试":"EGLC 跨机场",
                num(r.windows),num(r.queries),
                pct(r.trigger_rate),dec(r.retrieval_seconds)
            ])
        ))}`;

        function update() {
            if(!alive())return;

            const name=document.getElementById("eval-dataset").value;
            const a=final.filter(r=>r.dataset===name);
            const b=events.filter(r=>r.dataset===name);

            document.getElementById("eval-final").innerHTML=table(
                ["模型","Precision","Recall","F1","AP","TP","FP","FN","TN"],
                a.map(r=>[
                    r.model,pct(r.precision),pct(r.recall),
                    pct(r.f1),pct(r.AP),num(r.TP),
                    num(r.FP),num(r.FN),num(r.TN)
                ])
            );

            document.getElementById("eval-f1").innerHTML=bars(a,"f1");

            document.getElementById("eval-iou").innerHTML=
                bars(b,"temporal_iou");

            document.getElementById("eval-events").innerHTML=table(
                ["模型","参考事件","预测事件","匹配事件",
                 "事件Precision","事件Recall","事件F1","时间IoU"],
                b.map(r=>[
                    r.method,num(r.reference_events),
                    num(r.predicted_events),num(r.matched_events),
                    pct(r.event_precision),pct(r.event_recall),
                    pct(r.event_f1),pct(r.temporal_iou)
                ])
            );
        }

        document.getElementById("eval-dataset").onchange=update;
        update();
    }

    return {render};
})();
