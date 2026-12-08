ECharts 是 screen.html 唯一的绘图依赖，仓库未包含该文件（第三方库，约 1 MB）。

首次使用前，在 viz/public/ 目录下执行：

<table>
  <li>curl -L -o echarts.min.js https://registry.npmmirror.com/echarts/5.6.0/files/dist/echarts.min.js</li>
  <li>或浏览器打开 https://cdn.jsdelivr.net/npm/echarts@5.6.0/dist/echarts.min.js 另存为 echarts.min.js</li>
</table>

版本要求：5.x（开发与演示使用 5.6.0）。文件放在 screen.html 同目录即可，不需要改路径。

许可：ECharts 使用 Apache License 2.0，可随项目一同分发；若打包到交付材料，按 Apache 2.0 保留其许可证声明。
