window.AeroOperations = (() => {
    const $ = id => document.getElementById(id);
    const fmt = n => Number(n).toLocaleString("en-US");
    const dec = (n,d=2) => Number(n).toFixed(d);
    const utc = t => new Date(t*1000).toISOString().replace("T"," ").slice(0,19);
    const esc = s => String(s ?? "").replace(/[&<>"']/g,c=>({
        "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"
    }[c]));

    let root, map, timer, page=0, state={}, generation=0;
    let airport = {}, library;

    async function get(path) {
        const r = await fetch(path);
        if(!r.ok) {
            const error=await r.json().catch(()=>({}));
            throw Error(error.error || "结果暂不可用");
        }
        return r.json();
    }

    async function asset(name) {
        if(name==="summary") return get("/api/summary");
        const response=await fetch("/api/history/"+name);
        if(response.status===404) return [];
        if(!response.ok) throw Error("历史结果读取失败");
        return response.json();
    }

    function stop() {
        clearInterval(timer);
        timer = null;
        if(map) {
            map.remove();
            map = null;
        }
    }

    function panel(title,content,extra="") {
        return `<div class="op-panel">
            <div class="op-head"><h2>${title}</h2>${extra}</div>
            ${content}</div>`;
    }

    function table(headers,rows) {
        return `<table><thead><tr>${headers.map(x=>`<th>${x}</th>`).join("")}
            </tr></thead><tbody>${rows.join("")}</tbody></table>`;
    }

    async function loadMap() {
        if(window.maplibregl) return;
        if(!library) library = new Promise((resolve,reject)=>{
            const css=document.createElement("link");
            css.rel="stylesheet";
            css.href="https://cdn.jsdelivr.net/npm/maplibre-gl@5.6.0/dist/maplibre-gl.css";
            document.head.appendChild(css);
            const script=document.createElement("script");
            script.src="https://cdn.jsdelivr.net/npm/maplibre-gl@5.6.0/dist/maplibre-gl.js";
            const timeout=setTimeout(()=>reject(Error("地图组件加载超时")),5000);
            script.onload=()=>{clearTimeout(timeout);resolve()};
            script.onerror=()=>{clearTimeout(timeout);reject(Error("地图组件加载失败"))};
            document.head.appendChild(script);
        });
        return library;
    }

    const fc = features => ({type:"FeatureCollection",features});

    function feature(type,coordinates,properties={}) {
        return {type:"Feature",geometry:{type,coordinates},properties};
    }

    async function createMap(id,token) {
        try { await loadMap(); }
        catch {
            if(token===generation&&$(id)) $(id).textContent="底图暂不可用";
            return null;
        }
        if(token!==generation || !$(id)) return null;

        let m;
        try { m = new maplibregl.Map({
            container:id,
            center:[airport.lon ?? 0,airport.lat ?? 0],
            zoom:9,
            style:{
                version:8,
                sources:{
                    osm:{
                        type:"raster",
                        tiles:["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
                        tileSize:256,
                        attribution:"© OpenStreetMap contributors"
                    }
                },
                layers:[
                    {id:"background",type:"background",
                     paint:{"background-color":"#e7eeee"}},
                    {id:"basemap",type:"raster",source:"osm",
                     paint:{"raster-opacity":0.75,"raster-saturation":-0.8}}
                ]
            }
        }); } catch {
            $(id).textContent="底图暂不可用";
            return null;
        }

        map=m;
        m.addControl(new maplibregl.NavigationControl(),"top-right");
        m.addControl(new maplibregl.ScaleControl({unit:"metric"}));

        return new Promise(resolve=>{
            const timeout=setTimeout(()=>{
                if(token===generation&&map===m) {
                    m.remove();
                    map=null;
                    $(id).textContent="底图暂不可用";
                }
                resolve(null);
            },6000);
            m.once("load",()=>{clearTimeout(timeout);resolve(token===generation?m:null)});
        });
    }

    function fit(m,coords) {
        if(!coords.length) return;
        const b=new maplibregl.LngLatBounds();
        coords.forEach(p=>b.extend(p));
        m.fitBounds(b,{padding:45,maxZoom:13,duration:0});
    }

    function drawTrackFallback(points, index) {
        const lon=points.map(p=>p.longitude),lat=points.map(p=>p.latitude);
        const left=Math.min(...lon), bottom=Math.min(...lat);
        const width=Math.max(...lon)-left, height=Math.max(...lat)-bottom;
        const k=Math.cos((bottom+height/2)*Math.PI/180);
        const scale=1/Math.max(width*k/540,height/320,0.00001);
        const coords=points.map(p=>[
            300+(p.longitude-left-width/2)*k*scale,
            190-(p.latitude-bottom-height/2)*scale
        ]);
        const [x,y]=coords[index];
        $("op-map").innerHTML=`<svg viewBox="0 0 600 380" width="100%" height="100%"
          aria-label="航迹坐标图"><text x="16" y="24" fill="#536e78">航迹坐标 · 底图暂不可用</text>
          <polyline points="${coords.map(p=>p.join(",")).join(" ")}" fill="none" stroke="#b56e36" stroke-width="3"/>
          <circle cx="${x}" cy="${y}" r="5" fill="#176f73"/></svg>`;
    }

    function gridFeatures(rows,lookup) {
        const grid=airport.grid;
        if(!grid)return fc([]);
        const dy=grid.cell_m/(6371000*Math.PI/180);
        const dx=dy/Math.cos(grid.origin_lat*Math.PI/180);
        return fc(rows.map(r=>{
            const x=grid.origin_lon+r.grid_x*dx;
            const y=grid.origin_lat+r.grid_y*dy;
            const k=`${r.grid_x},${r.grid_y}`;
            const sec=lookup?lookup.get(k)||0:r.observed_seconds;
            return feature("Polygon",[[[x,y],[x+dx,y],[x+dx,y+dy],
                [x,y+dy],[x,y]]],{
                seconds:sec,
                hours:sec/3600,
                events:r.events,
                region:r.region_id||"",
                grid:k
            });
        }));
    }

    function addGrid(m,id,data,core=false) {
        m.addSource(id,{type:"geojson",data});
        m.addLayer({
            id,type:"fill",source:id,
            paint:{
                "fill-color":["interpolate",["linear"],["get","hours"],
                    0,"#e7efeb",1,"#c4ded7",10,"#79b4aa",
                    40,"#37877e",100,"#135c59"],
                "fill-opacity":["case",["==",["get","seconds"],0],0,core?0.82:0.62]
            }
        });
        if(core) m.addLayer({
            id:id+"-outline",type:"line",source:id,
            paint:{"line-color":"#215c61","line-width":1.2}
        });
        m.on("click",id,e=>{
            const p=e.features[0].properties;
            new maplibregl.Popup()
                .setLngLat(e.lngLat)
                .setText(`${p.region||p.grid} · ${dec(p.hours)} h`)
                .addTo(m);
        });
    }

    function chart(id,rows,xkey,ykey,bars=false) {
        const W=600,H=210,L=48,R=14,T=15,B=38;
        const values=rows.map(r=>Number(r[ykey])||0);
        const max=Math.max(...values,1);
        const step=(W-L-R)/Math.max(rows.length,1);
        const x=i=>L+step*(i+0.5);
        const y=v=>T+(H-T-B)*(1-v/max);
        let s=`<svg viewBox="0 0 ${W} ${H}" width="100%" height="100%">`;

        for(let j=0;j<=4;j++){
            const v=max*j/4, yy=y(v);
            s+=`<path d="M${L} ${yy}H${W-R}" stroke="#dbe5e7"/>
                <text x="${L-8}" y="${yy+4}" text-anchor="end"
                font-size="10" fill="#607984">${dec(v,max<10?1:0)}</text>`;
        }

        if(bars){
            values.forEach((v,i)=>{
                s+=`<rect x="${x(i)-step*.36}" y="${y(v)}"
                width="${step*.72}" height="${y(0)-y(v)}" fill="#478f8c"/>`;
            });
        } else {
            s+=`<polyline points="${values.map((v,i)=>`${x(i)},${y(v)}`).join(" ")}"
                fill="none" stroke="#217d7a" stroke-width="2.2"/>`;
        }

        rows.forEach((r,i)=>{
            if(i%Math.max(1,Math.ceil(rows.length/8))===0){
                let label=String(r[xkey]);
                if(/^\d{4}-\d{2}-\d{2}/.test(label)) label=label.slice(5,10);
                s+=`<text x="${x(i)}" y="${H-14}" text-anchor="middle"
                    font-size="10" fill="#607984">${esc(label)}</text>`;
            }
        });

        $(id).innerHTML=s+"</svg>";
    }

    function kpis(s) {
        return `<div class="op-kpis">${[
            ["预测等待事件",fmt(s.events)],
            ["涉及航班",fmt(s.holding_flights)],
            ["平均等待时长",dec(s.mean_duration_min)+" min"],
            ["并发等待峰值",s.peak_concurrent+" 架"]
        ].map(([k,v])=>`<div class="op-kpi">${k}<strong>${v}</strong></div>`).join("")}</div>`;
    }

    async function overview(token) {
        const [s,grid,regions,daily,hour,hist]=await Promise.all(
            ["summary","spatial_grid","region_cells","egll_daily",
            "egll_hour_of_day","egll_duration_histogram"].map(asset)
        );
        if(token!==generation)return;

        root.innerHTML=`<h1>${esc(s.airport)} 历史等待态势</h1><p>结果批次 ${esc(s.history_run || "随包导出")}</p>${kpis(s)}
            <div class="op-grid">
                ${panel("等待空域分布",'<div id="op-map" class="op-map"></div><div class="ar-map-legend"><span>网格驻留时长（h）</span><span style="background:#e7efeb">0</span><span style="background:#c4ded7">1</span><span style="background:#79b4aa">10</span><span style="background:#37877e;color:white">40</span><span style="background:#135c59;color:white">100+</span><span>深色边界：核心热点</span></div>',
                    '<button id="op-peak">并发峰值复盘</button>')}
                <div>
                    ${panel("小时平均并发等待（架，UTC）",'<div class="op-body"><div class="op-chart" id="op-hour"></div></div>')}
                    ${panel("事件时长分布（min / 事件数）",'<div class="op-body"><div class="op-chart" id="op-hist"></div></div>')}
                </div>
            </div>
            ${panel("每日等待时长（累计小时）",
                '<div class="op-body"><div class="op-chart" id="op-daily"></div></div>')}`;

        for(const [id,rows,x,y,bars] of [
            ["op-hour",hour,"period","mean_concurrent",true],
            ["op-hist",hist,"interval_min","events",true],
            ["op-daily",daily,"period","waiting_aircraft_hours",false]
        ]) {
            if(rows.length) chart(id,rows,x,y,bars);
            else $(id).textContent="当前批次暂无该统计";
        }

        $("op-peak").onclick=()=>show("peak");

        if(!grid.length||!airport.grid) {
            $("op-map").textContent="当前批次暂无空间格网或机场格网配置";
            return;
        }
        const m=await createMap("op-map",token);
        if(!m)return;
        addGrid(m,"grid",gridFeatures(grid));
        addGrid(m,"core",gridFeatures(regions),true);
    }

    async function hotspots(token) {
        const [grid,cells,regions,periodic]=await Promise.all(
            ["spatial_grid","region_cells","region_summary",
             "spatial_hour_of_day"].map(asset)
        );
        if(token!==generation)return;

        const rows=[...regions].sort((a,b)=>b.observed_seconds-a.observed_seconds);

        root.innerHTML=`<h1>等待空域热点</h1><div class="op-grid">
            ${panel("空间驻留分布",'<div id="op-map" class="op-map"></div><div class="ar-map-legend"><span>网格驻留时长（h）</span><span style="background:#e7efeb">0</span><span style="background:#c4ded7">1</span><span style="background:#79b4aa">10</span><span style="background:#37877e;color:white">40</span><span style="background:#135c59;color:white">100+</span><span>深色边界：核心热点</span></div>',
                `<select id="op-hour-filter"><option value="-1">全部时段</option>
                ${Array.from({length:24},(_,i)=>`<option value="${i}">${String(i).padStart(2,"0")}:00 UTC</option>`).join("")}</select>`)}
            ${panel("累计热点区域",`<div class="op-scroll">${table(
                ["区域","事件","面积 km²","驻留 h"],
                rows.map(r=>`<tr data-region="${r.region_id}">
                    <td>${r.region_id}</td><td>${fmt(r.events)}</td>
                    <td>${r.area_km2}</td><td>${dec(r.waiting_hours)}</td></tr>`)
            )}</div>`)}
            </div>`;

        if(!grid.length||!airport.grid) {
            $("op-map").textContent="当前批次暂无空间格网或机场格网配置";
            $("op-hour-filter").disabled=true;
            return;
        }
        const m=await createMap("op-map",token);
        if(!m){$("op-hour-filter").disabled=true;return}
        addGrid(m,"grid",gridFeatures(grid));
        addGrid(m,"core",gridFeatures(cells),true);

        $("op-hour-filter").onchange=e=>{
            const h=Number(e.target.value);
            const lookup=h===-1?null:new Map(
                periodic.filter(r=>r.hour_of_day===h)
                    .map(r=>[`${r.grid_x},${r.grid_y}`,r.observed_seconds])
            );
            m.getSource("grid").setData(gridFeatures(grid,lookup));
            m.getSource("core").setData(gridFeatures(cells,lookup));
        };

        root.querySelectorAll("[data-region]").forEach(tr=>{
            tr.onclick=()=>{
                const selected=cells.filter(r=>r.region_id===tr.dataset.region);
                fit(m,gridFeatures(selected).features.flatMap(r=>r.geometry.coordinates[0]));
            };
        });
    }

    async function events(token) {
        const regions=await get("/api/regions");
        if(token!==generation)return;

        root.innerHTML=`<h1>历史等待事件</h1>
            ${panel("事件筛选",`<div class="op-body"><form class="op-form" id="op-search">
                <label>起始日期 UTC<input name="start" type="date"></label>
                <label>结束日期 UTC（含）<input name="end" type="date"></label>
                <label>航班<input name="flight" placeholder="航班编号"></label>
                <label>最短时长 min<input name="duration" type="number" min="0" value="0"></label>
                <label>热点区域<select name="region"><option value="">全部区域</option>
                ${regions.map(r=>`<option>${r.region_id}</option>`).join("")}</select></label>
                <label>排序<select name="sort"><option value="time">时间</option>
                <option value="duration">时长</option></select></label>
                <button class="op-primary">查询</button>
                </form></div>`)}
            <div class="ar-event-layout">
                ${panel("查询结果",'<div class="op-scroll" id="op-results"></div>',
                    '<div class="op-row"><button id="op-prev">‹</button><span id="op-count"></span><button id="op-next">›</button></div>')}
                ${panel("事件航迹",'<div class="op-map" id="op-map"></div><div class="op-body"><input type="range" id="op-slider" min="0" max="0" value="0"><div class="op-row"><button id="op-play">播放</button><span id="op-clock"></span></div></div>')}
                ${panel("事件详情",'<div class="op-body op-detail" id="op-detail"></div>')}
            </div>`;

        page=0;
        let total=0,selected=[],selection=0,request=0;
        const form=$("op-search");

        const mapPromise=createMap("op-map",token);

        async function detail(id) {
            const serial=++selection;
            root.querySelectorAll("[data-event]").forEach(tr=>tr.classList.toggle("ar-selected",tr.dataset.event===String(id)));
            clearInterval(timer);
            timer=null;
            $("op-play").textContent="播放";
            const d=await get(`/api/event?id=${encodeURIComponent(id)}`);
            if(token!==generation||serial!==selection)return;

            selected=d.points;
            const e=d.event;

            $("op-detail").innerHTML=[
                ["事件编号",e.event_id],["航班",e.flight],
                ["开始 UTC",utc(e.start_s)],["结束 UTC",utc(e.end_s_exclusive)],
                ["事件时长",dec(e.duration_s/60)+" min"],
                ["采样覆盖率",dec(e.coverage*100)+"%"],
                ["检索辅助窗口",e.retrieved_windows],
                ["热点区域",d.regions.map(r=>r.region_id).join("、")||"—"]
            ].map(([k,v])=>`<div>${k}<strong>${esc(v)}</strong></div>`).join("");

            const coords=selected.map(p=>[p.longitude,p.latitude]);
            $("op-slider").max=Math.max(0,selected.length-1);
            $("op-slider").value=0;
            const m=await mapPromise;
            if(serial!==selection||token!==generation)return;
            if(!m) {
                position(0);
                return;
            }
            const line=fc(coords.length>1?[feature("LineString",coords)]:[]);

            if(m.getSource("track")){
                m.getSource("track").setData(line);
            }else{
                m.addSource("track",{type:"geojson",data:line});
                m.addLayer({id:"track",type:"line",source:"track",
                    paint:{"line-color":"#b56e36","line-width":3}});
            }

            if(!m.getSource("position")){
                m.addSource("position",{type:"geojson",data:fc([])});
                m.addLayer({id:"position",type:"circle",source:"position",
                    paint:{"circle-radius":6,"circle-color":"#176f73",
                    "circle-stroke-color":"#fff","circle-stroke-width":2}});
            }

            fit(m,coords);
            position(0);
        }

        function position(i) {
            const p=selected[i];
            if(!p)return;
            const marker=map?.getSource("position");
            if(marker) marker.setData(fc([feature("Point",[p.longitude,p.latitude])]));
            if(!map) drawTrackFallback(selected,i);
            $("op-slider").value=i;
            $("op-clock").textContent=utc(p.point_s)+" UTC";
        }

        async function query() {
            const serial=++request;
            const f=new FormData(form);
            const params=new URLSearchParams({
                limit:30,offset:page*30,sort:f.get("sort")
            });

            if(f.get("region"))params.set("region",f.get("region"));
            if(f.get("flight").trim())params.set("flight",f.get("flight").trim());
            if(f.get("duration"))params.set("min_duration",
                Math.ceil(Number(f.get("duration"))*60));
            if(f.get("start"))params.set("start",
                Date.parse(f.get("start")+"T00:00:00Z")/1000);
            if(f.get("end"))params.set("end",
                Date.parse(f.get("end")+"T00:00:00Z")/1000+86400);

            const data=await get("/api/events?"+params);
            if(token!==generation||serial!==request)return;

            total=data.total;
            $("op-count").textContent=`${fmt(total)} 条`;
            $("op-prev").disabled=page===0;
            $("op-next").disabled=(page+1)*30>=total;

            $("op-results").innerHTML=table(
                ["航班","开始 UTC","时长 min"],
                data.events.map(e=>`<tr data-event="${esc(e.event_id)}">
                    <td>${esc(e.flight)}</td><td>${utc(e.start_s).slice(5)}</td>
                    <td>${dec(e.duration_s/60)}</td></tr>`)
            );

            root.querySelectorAll("[data-event]").forEach(tr=>{
                tr.onclick=()=>detail(tr.dataset.event);
            });

            if(data.events.length)await detail(data.events[0].event_id);
            else{
                ++selection;
                clearInterval(timer);
                timer=null;
                $("op-play").textContent="播放";
                selected=[];
                $("op-detail").textContent="没有匹配事件";
                $("op-slider").max=0;
                $("op-clock").textContent="";
                ["track","position"].forEach(k=>map?.getSource(k)?.setData(fc([])));
                if(!map) $("op-map").textContent="暂无航迹";
            }
        }

        form.onsubmit=e=>{e.preventDefault();page=0;query()};
        $("op-prev").onclick=()=>{if(page>0){page--;query()}};
        $("op-next").onclick=()=>{if((page+1)*30<total){page++;query()}};
        $("op-slider").oninput=e=>position(Number(e.target.value));

        $("op-play").onclick=()=>{
            if(timer){clearInterval(timer);timer=null;$("op-play").textContent="播放";return}
            $("op-play").textContent="暂停";
            let i=Number($("op-slider").value);
            if(i>=selected.length-1)i=0;
            timer=setInterval(()=>{
                position(i++);
                if(i>=selected.length){
                    clearInterval(timer);timer=null;
                    $("op-play").textContent="播放";
                }
            },100);
        };

        await query();
    }

    async function peak(token) {
        const [s,tracks,snapshot]=await Promise.all(
            ["summary","peak_tracks","peak_snapshot"].map(asset)
        );
        if(token!==generation)return;

        root.innerHTML=`<h1>并发等待峰值复盘</h1>
            <div class="op-grid">
            ${panel(s.peak_time_utc+" UTC",'<div class="op-map" id="op-map"></div>')}
            ${panel("峰值航班（"+fmt(snapshot.length)+"）",`<div class="op-scroll">${table(
                ["航班","位置时间偏差 s"],
                snapshot.map(r=>`<tr><td>${esc(r.trajectory_id)}</td>
                    <td>${r.time_offset_s}</td></tr>`)
            )}</div>`)}
            </div><button id="op-back">返回运行总览</button>`;

        $("op-back").onclick=()=>show("overview");

        if(!tracks.length) {$("op-map").textContent="当前批次暂无峰值航迹";return}
        const m=await createMap("op-map",token);
        if(!m)return;

        const groups=new Map();

        tracks.forEach(p=>{
            if(!groups.has(p.event_id))groups.set(p.event_id,[]);
            groups.get(p.event_id).push(p);
        });

        const lines=fc([...groups.values()].map(g=>feature(
            "LineString",g.sort((a,b)=>a.point_s-b.point_s)
                .map(p=>[p.longitude,p.latitude])
        )));

        const points=fc(snapshot.filter(p=>p.position_valid).map(p=>
            feature("Point",[p.longitude,p.latitude],{flight:p.trajectory_id})
        ));

        m.addSource("tracks",{type:"geojson",data:lines});
        m.addLayer({id:"tracks",source:"tracks",type:"line",
            paint:{"line-color":"#427e83","line-width":2,"line-opacity":0.65}});

        m.addSource("aircraft",{type:"geojson",data:points});
        m.addLayer({id:"aircraft",source:"aircraft",type:"circle",
            paint:{"circle-color":"#b56e36","circle-radius":5,
                "circle-stroke-width":1.5,"circle-stroke-color":"#fff"}});

        m.on("click","aircraft",e=>new maplibregl.Popup()
            .setLngLat(e.lngLat).setText(e.features[0].properties.flight).addTo(m));

        fit(m,tracks.map(p=>[p.longitude,p.latitude]));
    }

    async function evaluation(token) {
        await AeroEvaluation.render(root,()=>token===generation);
    }

    async function show(name) {
        stop();
        const token=++generation;
        root.dataset.opView=name;
        root.hidden=false;
        root.textContent="加载中…";

        try {
            const config=name!=="evaluation"?await asset("airport"):null;
            if(token!==generation)return;
            if(config)airport=config;
            await ({overview,hotspots,events,peak,evaluation}[name]||overview)(token);
        } catch(e) {
            if(token===generation){
                const note=document.createElement("p");
                note.textContent=e.message;
                root.appendChild(note);
            }
            console.error(e);
        }
    }

    return {
        mount(el){root=el},
        show,
        hide(){++generation;stop();if(root)root.hidden=true}
    };
})();
