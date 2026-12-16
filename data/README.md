# 数据集说明

本仓库包含任务定义相关的数据文件，五个机场的原始航迹因单文件超过 GitHub 的 100 MB 限制，
放在 [Release v1.0-data](https://github.com/EtherealLu/AeroHold/releases/tag/v1.0-data) 作为附件提供。
全部文件的清单与校验值见 `SHA256SUMS`。

## 一、文件清单

| 文件 | 大小 | 位置 | 说明 |
|---|---|---|---|
| `EGLL.parquet` | 427 MB | Release 附件 | 希思罗进场航迹，2019-10 至 2019-11 |
| `LFPG.parquet` | 441 MB | Release 附件 | 戴高乐 |
| `EHAM.parquet` | 397 MB | Release 附件 | 阿姆斯特丹（无标签） |
| `EIDW.parquet` | 385 MB | Release 附件 | 都柏林 |
| `EGLC.parquet` | 125 MB | Release 附件 | 伦敦城 |
| `hp_labels.parquet` | 17 MB | 本仓库 `data/` | 逐窗口盘旋标签，任务定义的核心 |
| `sample_egll_200k.parquet` | 4.1 MB | 本仓库 `data/` | EGLL 前 20 万行，用于跑通流程 |
| `SHA256SUMS` | 544 B | 本仓库 `data/` | 全部文件的 sha256 与字节数 |

合计约 1.79 GB。Release 附件可一次下载全部文件，也可用 `scripts/run_on_ecs.sh download`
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

| 列 | 含义 |
|---|---|
| `flight` | 呼号，同一航班的标识 |
| `timestamp` | 位置时间（UTC） |
| `latitude` / `longitude` | 纬度 / 经度 |
| `baro_altitude` | 气压高度（英尺） |
| `ground_speed` | 地速（节） |
| `track` | 航向角（度） |
| `vertical_rate` | 垂直速率（英尺/分） |
| `on_ground` | 是否在地面 |
| `origin` | 起降机场（缺值率见工作台数据治理视图） |
| 其余三列 | 接收时间、数据源标记与内部序号 |

`hp_labels.parquet` 的列为窗口标识、起止时间、是否盘旋，与航迹按“呼号 + 时间范围”关联。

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

把 `<DATA_ROOT>` 填进 `RUNBOOK.md` 第二节的命令行参数；脚本里的 HDFS 路径需换成自己的运行目录。

只用仓库内文件验证流程（样本是 EGLL 的前 20 万行）：

```bash
python pipeline/prepare_adsb.py \
  --trajectory EGLL=data/sample_egll_200k.parquet \
  --labels data/hp_labels.parquet \
  --output /tmp/prepare_demo
```

`prepare_adsb.py` 的完整参数见其 `--help`：`--trajectory AIRPORT=PATH` 可重复，`--labels` 指定标签，
`--output` 每次用新目录，另有 `--tolerance-seconds`（默认 120）控制标签与轨迹的时间容差。

## 六、校验下载的数据是否完整

把五个航迹文件与 `hp_labels.parquet` 放到同一个目录，然后在该目录执行：

```bash
sha256sum -c SHA256SUMS
```

注意 `SHA256SUMS` 里只有 `哈希  文件名` 两列，用 `-c` 直接校验。`sample_egll_200k.parquet`
也列在其中，仓库内这个文件可直接通过。全部 OK 说明数据与产生本仓库结果时是同一版。

## 七、实采数据

不需要预先准备，直接调接口：

```bash
bash live_api/run_live_api.sh collect 30
bash live_api/run_live_api.sh process
```

采到的 JSONL 存在 `live_api/raw/`，已被 `.gitignore` 排除。
