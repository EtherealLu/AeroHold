# 数据集说明

本仓库包含任务定义相关的数据文件，五个机场的原始航迹因单文件超过 GitHub 的 100 MB 限制，
放在 [Release v1.0-data](https://github.com/EtherealLu/AeroHold/releases/tag/v1.0-data) 作为附件提供。
六个附件的校验值见 `SHA256SUMS`。

## 一、文件清单

| 文件 | 大小 | 位置 | 说明 |
|---|---|---|---|
| `EGLL.parquet` | 427 MB | Release 附件 | 希思罗进场航迹，2019-10 至 2019-11 |
| `LFPG.parquet` | 441 MB | Release 附件 | 戴高乐 |
| `EHAM.parquet` | 397 MB | Release 附件 | 阿姆斯特丹（无标签） |
| `EIDW.parquet` | 385 MB | Release 附件 | 都柏林 |
| `EGLC.parquet` | 125 MB | Release 附件 | 伦敦城 |
| `hp_labels.parquet` | 17 MB | 本仓库 `data/` 及 Release | 逐窗口盘旋标签，任务定义的核心 |
| `sample_egll_200k.parquet` | 4.1 MB | 本仓库 `data/` | EGLL 前 20 万行，用于跑通流程 |
| `SHA256SUMS` | 479 B | 本仓库 `data/` | 六个附件的 SHA-256 |

Release 六个附件合计约 1.75 GiB。可以逐个下载，也可用 `bash scripts/run_on_ecs.sh download full`
从 4TU 原始地址重新拉取；两条路径的校验值相同。

## 二、为什么航迹不进 git

GitHub 对单个文件有 100 MB 的硬限制，五个航迹文件全部超限；仓库总量也会被推到无法克隆的程度。
因此采用“标签与小样本入库、完整航迹放 Release 附件”的方式，两边用 `SHA256SUMS` 对齐。

## 三、数据来源与许可

| 数据 | 来源 | 许可 |
|---|---|---|
| 五机场进场航迹 | 4TU.ResearchData，DOI [10.4121/20411868](https://doi.org/10.4121/20411868) | CC BY-NC-SA 3.0 |
| 逐窗口标签 | [xoolive/holding_patterns](https://github.com/xoolive/holding_patterns)，Olive 等，JOAS 2025，DOI [10.59490/joas.2024.7943](https://doi.org/10.59490/joas.2024.7943) | 以原仓库为准 |
| 实采航迹 | [adsb.lol](https://www.adsb.lol/docs/open-data/api/) 公开 REST 接口 | ODbL 1.0 |

## 四、字段

`sample_egll_200k.parquet` 共 13 列，列名与含义：

航迹文件（EGLL / EGLC / EIDW / LFPG / EHAM）的列：

| 列 | 含义 |
|---|---|
| `flight_id` | 轨迹编号（清洗后改名为 `trajectory_id`） |
| `callsign` | 呼号 |
| `icao24` | 应答机地址 |
| `timestamp` | 观测时间（UTC） |
| `latitude` / `longitude` | 纬度 / 经度（度） |
| `track` | 航迹方向（度） |
| `altitude` | 高度 |
| `groundspeed` | 地速 |
| `vertical_rate` | 垂直速率 |
| `origin` | 起降机场（缺值率见工作台数据治理视图） |
| `squawk` | 应答机编码 |

`hp_labels.parquet` 的列：`airport`、`flight_id`、`full_id`、`start`、`stop`、`hp`。
`hp` 是布尔标签，窗口按 6 分钟、步长约 2 分钟重叠；与航迹按“机场 + 呼号 + 时间范围”关联。

## 五、复现时的目录约定

```
<DATA_ROOT>/
├── EGLL.parquet
├── EGLC.parquet
├── EIDW.parquet
├── LFPG.parquet
├── EHAM.parquet
└── hp_labels.parquet
```

默认读取仓库根目录下的 `data/`。若文件放在其他位置，先设置 `export ADSB_DOWNLOAD_DIR=/实际数据目录`。

只用仓库内文件验证流程（样本是 EGLL 的前 20 万行）：

```bash
spark-submit --master 'local[2]' pipeline/prepare_adsb.py \
  --trajectory "EGLL=file://$PWD/data/sample_egll_200k.parquet" \
  --labels "file://$PWD/data/hp_labels.parquet" \
  --output "file:///tmp/prepare_demo_$(date +%s)"
```

`prepare_adsb.py` 的完整参数见其 `--help`：`--trajectory AIRPORT=PATH` 可重复，`--labels` 指定标签，
`--output` 每次用新目录，另有 `--tolerance-seconds`（默认 120）控制标签与轨迹的时间容差。

## 六、校验下载的数据是否完整

把五个航迹文件、`hp_labels.parquet` 与 `SHA256SUMS` 放到同一个目录，然后在该目录执行：

```bash
sha256sum -c SHA256SUMS
```

`SHA256SUMS` 只列 Release 的六个文件（五个航迹 + `hp_labels.parquet`），放齐后 `-c` 应全部 OK。
样本文件不在清单里，单独校验：`sha256sum data/sample_egll_200k.parquet` 应为 `8234cad5714be945e5c0acfac2ac9f8f5d3e0768ed1d5b51fe990c11316c47e1`。

## 七、实采数据

不需要预先准备，直接调接口：

```bash
bash live_api/run_live_api.sh collect 30
# 等采集结束，确认已配置 RF 模型后再执行
bash live_api/run_live_api.sh process
```

采到的 JSONL 存在 `live_api/raw/`，已被 `.gitignore` 排除。
