const byId = id => document.getElementById(id);
const tracks = echarts.init(byId("tracks"));
const inputs = echarts.init(byId("inputs"));
const axis = {
    axisLine: {lineStyle: {color: "#cbd7da"}},
    axisLabel: {color: "#536e78"},
    splitLine: {lineStyle: {color: "#e4ebed"}},
};
const time = (s, short = false) => Number.isFinite(s)
    ? new Date(s * 1000).toISOString().slice(short ? 11 : 0, 19).replace("T", " ")
    : "—";
const text = (id, value) => { byId(id).textContent = value; };
const fmt = value => Number.isFinite(value) ? value.toLocaleString("zh-CN") : "—";
const requestedSource = new URLSearchParams(location.search).get("source");
const source = ["archive", "replay"].includes(requestedSource) ? requestedSource : "current";
document.querySelector(`[data-stream-source="${source}"]`).setAttribute("aria-current", "page");
let currentSnapshot;
let selectedAircraft;
let selectedAlert;

function normalize(snapshot) {
    if (snapshot.state === "waiting") return {};
    return {
        ...snapshot,
        aircraft: snapshot.active_count ?? snapshot.aircraft,
        event_time_s: snapshot.event_time_s ?? snapshot.event_time,
        batches: snapshot.batches ?? snapshot.trend?.map(batch => ({
            ...batch, event_time_s: batch.event_time
        })),
        tracks: (snapshot.tracks || []).map(track => ({
            ...track,
            points: track.points ?? track.trail?.map(([t, lat, lon, alt]) => [lon, lat, t, alt])
        })),
        mode: snapshot.mode || ({
            live: "updating", replay: "recorded", stale: "last"
        }[snapshot.state]),
    };
}

function emptyChart(chart, message) {
    chart.setOption({title: {text: message, left: "center", top: "middle",
        textStyle: {fontSize: 13, fontWeight: 400, color: "#536e78"}}}, true);
}

function renderTracks(snapshot) {
    const airport = snapshot.airport;
    const lines = (snapshot.tracks || []).filter(t => t.points?.length);
    const alertPosition = selectedAlert && Number.isFinite(selectedAlert.lon) && Number.isFinite(selectedAlert.lat);
    if (!lines.length && !alertPosition) return emptyChart(tracks, "暂无航迹");
    const series = [];
    const aircraft = new Map();
    for (const track of lines) {
        const end = track.points.at(-1);
        const previous = aircraft.get(track.hex);
        if (!previous || previous.value[2] < end[2]) {
            aircraft.set(track.hex, {
                hex: track.hex, heading: track.track, name: track.callsign, value: end,
                symbolSize: track.hex === selectedAircraft ? 9 : 5
            });
        }
        const alerts = (snapshot.alerts || []).filter(a => a.hex === track.hex);
        const make = (name, data, color, width) => ({
            name, type: "line", data, showSymbol: false, symbol: "none",
            lineStyle: {color, width}, itemStyle: {color}
        });
        series.push(make(track.callsign, track.points, "#177c7c", track.hex === selectedAircraft ? 3 : 1.4));
        for (const alert of alerts) {
            const segment = track.points.filter(p => p[2] >= alert.window_start && p[2] <= alert.window_end);
            if (segment.length > 1) series.push(make(track.callsign, segment, "#b46b36", 2.8));
        }
    }
    series.push({name: "飞机位置", type: "scatter", data: [...aircraft.values()],
        itemStyle: {color: "#177c7c"}});
    if (alertPosition) {
        series.push({name: selectedAlert.callsign, type: "scatter",
            data: [[selectedAlert.lon, selectedAlert.lat]], symbolSize: 11,
            itemStyle: {color: "#b46b36"}});
    }
    if (airport && Number.isFinite(airport.lon) && Number.isFinite(airport.lat)) {
        series.push({name: airport.code, type: "scatter", data: [[airport.lon, airport.lat]],
            symbol: "triangle", symbolSize: 10, itemStyle: {color: "#203942"},
            label: {show: true, position: "bottom", formatter: airport.code}});
    }
    tracks.setOption({
        animation: false, grid: {left: 55, right: 26, top: 22, bottom: 44},
        tooltip: {renderMode: "richText", valueFormatter: v => Array.isArray(v)
            ? `${v[0].toFixed(3)}°, ${v[1].toFixed(3)}° · ${time(v[2], true)} UTC · ${fmt(v[3])} ft` : v},
        xAxis: {...axis, type: "value", scale: true, name: "经度 °", nameLocation: "middle", nameGap: 27},
        yAxis: {...axis, type: "value", scale: true, name: "纬度 °", nameGap: 8},
        series,
    }, true);
}

tracks.on("click", event => {
    if (event.seriesName !== "飞机位置" || !event.data?.hex || !currentSnapshot) return;
    selectedAircraft = event.data.hex;
    selectedAlert = null;
    const heading = Number.isFinite(event.data.heading) ? ` · 航向 ${Math.round(event.data.heading)}°` : "";
    text("track-selection", `${event.data.name || selectedAircraft} · ${fmt(event.data.value[3])} ft${heading}`);
    renderTracks(currentSnapshot);
});

function renderInputs(batches) {
    if (!batches.length) return emptyChart(inputs, "暂无微批");
    inputs.setOption({
        animation: false, grid: {left: 49, right: 12, top: 12, bottom: 30},
        tooltip: {trigger: "axis", renderMode: "richText"},
        xAxis: {...axis, type: "category", data: batches.map(b => b.event_time_s ? time(b.event_time_s, true) : `#${b.batch}`)},
        yAxis: {...axis, type: "value", minInterval: 1},
        series: [{type: "bar", name: "有效位置", data: batches.map(b => b.rows),
            itemStyle: {color: "#177c7c"}}],
    }, true);
}

function renderAlerts(alerts) {
    const target = byId("alerts");
    target.replaceChildren();
    if (!alerts.length) {
        const empty = document.createElement("p");
        empty.textContent = "暂无告警";
        target.append(empty);
        return;
    }
    const table = document.createElement("table");
    const head = table.createTHead().insertRow();
    for (const title of ["航班", "UTC", "净转角", "闭合度", "高度（ft）"]) {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = title;
        head.append(th);
    }
    const body = table.createTBody();
    for (const a of [...alerts].sort((a, b) => b.window_end - a.window_end)) {
        const row = body.insertRow();
        const values = [a.callsign || a.hex, a.alert_utc || time(a.window_end, true),
            Number.isFinite(a.net_turn) ? a.net_turn + "°" : "—", fmt(a.closure), fmt(a.alt_ft)];
        const button = document.createElement("button");
        button.type = "button";
        button.className = "alert-flight";
        button.textContent = values[0] ?? "—";
        button.onclick = () => {
            selectedAircraft = a.hex;
            selectedAlert = a;
            text("track-selection", `${button.textContent} · 告警 ${values[1]} UTC · ${fmt(a.alt_ft)} ft`);
            renderTracks(currentSnapshot);
        };
        row.insertCell().append(button);
        values.slice(1).forEach(v => { row.insertCell().textContent = v ?? "—"; });
    }
    target.append(table);
}

function render(snapshot) {
    if (currentSnapshot?.app_id !== snapshot.app_id || !Object.keys(snapshot).length) {
        selectedAircraft = null;
        selectedAlert = null;
        text("track-selection", "");
    }
    currentSnapshot = snapshot;
    const fields = ["batch", "rows", "aircraft", "batch_ms", "alerts_total"];
    fields.forEach(key => text(key, fmt(snapshot[key])));
    text("airport", snapshot.airport ? `${snapshot.airport.code} · ${snapshot.airport.name || ""}` : "");
    text("window", snapshot.window_s ? `最近 ${snapshot.window_s / 60} 分钟` : "");
    text("event-time", snapshot.event_time_s ? time(snapshot.event_time_s) + " UTC"
        : snapshot.event_time_utc ? snapshot.event_time_utc + " UTC" : "");
    text("status", {recorded: "留存回放", "archived-online": "在线实采留档", updating: "正在更新", last: "最后一批结果"}[snapshot.mode] || "流式结果");
    text("method", snapshot.provenance?.kind === "detector_replay"
        ? "ADS-B 留存快照 · 规则回放"
        : snapshot.app_id?.startsWith("local-") ? "Spark local[2] 实验 · 规则候选告警" : "");
    renderTracks(snapshot);
    renderInputs(snapshot.batches || (Number.isFinite(snapshot.rows) ? [snapshot] : []));
    renderAlerts(snapshot.alerts || []);
}

let lastSnapshot = "";
let readFailed = false;
async function refresh() {
    try {
        const path = source === "current" ? "/api/stream" : "/api/stream/" + source;
        const response = await fetch(path, {cache: "no-store", signal: AbortSignal.timeout(8000)});
        if (response.status === 404) {
            lastSnapshot = "";
            readFailed = false;
            render({});
            text("status", "暂无流式运行结果");
            return;
        }
        if (!response.ok) throw new Error(response.status);
        const data = await response.json();
        delete data.age_s;
        const snapshot = normalize(data);
        const body = JSON.stringify(snapshot);
        if (body !== lastSnapshot || readFailed) {
            render(snapshot);
            if (data.state === "waiting") text("status", "等待首批结果");
        }
        readFailed = false;
        lastSnapshot = body;
    } catch (error) {
        if (!lastSnapshot) render({});
        text("status", lastSnapshot ? "读取中断 · 显示上次结果" : "流式结果读取失败");
        readFailed = true;
    } finally {
        if(source==="current"||readFailed) setTimeout(refresh, 5000);
    }
}

new ResizeObserver(() => tracks.resize()).observe(byId("tracks"));
new ResizeObserver(() => inputs.resize()).observe(byId("inputs"));
refresh();
