// 同一套一级导航用于全部展示页面。
const navigation = document.querySelector("[data-aerohold-nav]");
if (navigation) {
    const active = navigation.dataset.aeroholdNav;
    const destinations = [
        ["home", "index.html", "首页"],
        ["history", "screen.html", "历史回放"],
        ["api", "screen.html?mode=api", "API 采集"],
        ["stream", "stream.html", "流式检测"],
        ["analysis", "dashboard.html", "分析工作台"],
    ];
    navigation.classList.add("aero-header");
    navigation.innerHTML = '<a class="aero-brand" href="index.html">Aero<span>Hold</span></a>'
        + '<nav class="aero-nav" aria-label="页面导航">'
        + destinations.map(([key, url, title]) =>
            `<a href="${url}"${active === key ? ' aria-current="page"' : ""}>${title}</a>`
        ).join("") + "</nav>";
}
