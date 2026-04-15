# 基于多平台评论数据的国货品牌口碑洞察与趋势预警系统

本项目用于对多平台评论数据进行清洗、探索分析、情绪分类、主题建模和趋势预警，并提供 Streamlit 可视化展示界面。

完整交付说明请优先阅读根目录下的 `readme.txt`。该文件供复现使用。

## 快速开始

1. 安装依赖

macOS / Linux:

```bash
bash setup_env.sh
```

Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

2. 主流程自检

```bash
python -m src.system_check --target pipeline
```

3. 一键运行

macOS / Linux:

```bash
bash run_pipeline.sh
```

Windows CMD:

```bat
run_pipeline.bat
```

Windows PowerShell:

```powershell
.\run_pipeline.ps1
```

4. 启动可视化

```bash
python -m streamlit run app/streamlit_app.py
```

## 标准输入文件

- 首选：`data/raw/comments_raw.xlsx`
- 兼容回退：`data/raw/原始数据.xlsx`

## 说明

- 项目已增强为相对路径运行，不依赖作者机器绝对路径。
- `run_pipeline.*` 脚本会自动切回项目根目录并先执行自检。
- `run.py` 保留为 Python 主入口，默认也会先做 pipeline 自检。
- Streamlit 主页面已升级为 Plotly 交互图表，支持悬停查看、图例开关和缩放/平移。
- `comments_clean`、`comments_with_sentiment`、`comments_with_topics` 会额外输出 `parquet`，内部读取优先 `parquet`，缺失时自动回退到 `xlsx/csv`。
- 主流程日志会同时输出到终端和 `outputs/logs/`。
