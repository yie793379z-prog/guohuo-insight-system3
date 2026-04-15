基于多平台评论数据的国货品牌口碑洞察与趋势预警系统
================================================

一、项目简介
------------
本项目用于对多平台评论数据进行清洗、探索分析、情绪分类、主题建模和趋势预警，并提供 Streamlit 可视化展示界面。

项目主流程包括：
1. 原始评论数据清洗与标准化
2. 探索性数据分析（EDA）
3. 情绪标注样本准备与标注结果回填
4. 监督式情绪分类建模
5. 主题建模
6. 趋势预警
7. Streamlit 页面展示

说明：
- 只要环境、数据和目录结构保持完整，即可在其他电脑上复现。


二、目录说明
------------
项目根目录主要结构如下：

guohuo_project/
├── app/                    Streamlit 可视化入口
├── data/
│   ├── raw/                原始数据目录
│   └── processed/          清洗后数据、中间结果、情绪标注文件
├── docs/                   预留文档目录
├── models/                 预留模型目录
├── outputs/
│   ├── figures/            图表输出
│   ├── logs/               日志目录
│   ├── reports/            文本报告与 JSON 摘要
│   └── tables/             统计表、透视表、预警表
├── scripts/
│   └── package_project.py  交付打包脚本
├── src/                    主流程源码
├── config.py               全局路径配置
├── run.py                  Python 主入口
├── run_pipeline.sh         macOS/Linux 一键运行脚本
├── run_pipeline.bat        Windows CMD 一键运行脚本
├── run_pipeline.ps1        Windows PowerShell 一键运行脚本
├── setup_env.sh            macOS/Linux 环境初始化脚本
├── requirements.txt        依赖清单
├── python_version.txt      推荐 Python 版本
├── README.md               简版说明
└── readme.txt              本最终提交说明


三、环境要求
------------
1. 操作系统
- Windows 10/11
- macOS
- Linux

2. Python 版本
- 推荐：Python 3.11
- 最低要求：Python 3.10 及以上

3. 依赖安装方式
- 统一使用 requirements.txt
- 建议使用虚拟环境 .venv

4. 主要第三方依赖
- pandas
- numpy
- openpyxl
- matplotlib
- jieba
- scikit-learn
- streamlit
- plotly
- pyarrow


四、安装步骤
------------
建议先进入项目根目录，再执行命令。

1. macOS / Linux

方式 A：直接使用项目脚本

bash setup_env.sh

方式 B：手动安装

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.system_check --target base


2. Windows CMD

python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.system_check --target base


3. Windows PowerShell

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.system_check --target base


五、数据准备说明
----------------
1. 主流程标准输入文件
- data/raw/comments_raw.xlsx

2. 兼容输入文件
- data/raw/原始数据.xlsx

说明：
- 项目优先读取 data/raw/comments_raw.xlsx
- 若 comments_raw.xlsx 不存在，但 data/raw/原始数据.xlsx 存在，数据清洗脚本会自动使用该文件
- 为避免混淆，提交和复现时仍建议保留标准文件名 comments_raw.xlsx

3. 情绪标注相关文件
- 若已完成标注并已生成训练输入，可保留：
  data/processed/sentiment_annotation_sample_filled.xlsx
  或
  data/processed/sentiment_annotation_sample_filled.csv
- 若尚未生成 filled 文件，但已有大模型/人工标注结果 JSON，可保留：
  data/processed/sentiment_labels.json

说明：
- run_pipeline 脚本会先生成 sentiment_annotation_sample，再根据 sentiment_labels.json 自动回填
- 如果既没有 filled 文件，也没有 sentiment_labels.json，则流程会在 sentiment_model 前停止

4. 停用词文件
- 可选文件：data/raw/stopwords.txt
- 若缺失，EDA 和主题建模会自动使用代码内置停用词，不影响主流程运行


六、一键运行方法
----------------
1. 先做主流程自检

激活虚拟环境后执行：

python -m src.system_check --target pipeline


2. macOS / Linux 一键运行

bash run_pipeline.sh


3. Windows CMD 一键运行

run_pipeline.bat


4. Windows PowerShell 一键运行

.\run_pipeline.ps1


5. Python 入口方式

如果你希望直接通过 Python 入口运行，可执行：

python run.py

说明：
- run.py 默认会先执行 pipeline 自检
- run.py 保留项目原有主链路，不替代 run_pipeline.* 脚本
- 最终提交和异机复现时，优先推荐使用 run_pipeline.sh / .bat / .ps1


七、分步运行方法
----------------
以下命令默认在项目根目录执行，且已激活虚拟环境。

完整分步运行顺序如下：

python -m src.system_check --target pipeline
python -m src.data_cleaning
python -m src.eda_analysis
python -m src.sentiment_label_prep
python -m src.merge_sentiment_labels
python -m src.sentiment_model
python -m src.sentiment_analysis_report
python -m src.topic_model
python -m src.warning_engine

说明：
- 如果已经存在 data/processed/sentiment_annotation_sample_filled.xlsx 或 csv，可以跳过 merge_sentiment_labels
- 如果已经存在标准可用的 data/processed/sentiment_labels.json，也可以先运行 sentiment_label_prep，再运行 merge_sentiment_labels
- 如果 comments_with_sentiment.*、comments_with_topics.*、warning_results.* 已存在，但你只想复查局部模块，可从对应步骤开始继续运行


八、可视化系统启动方法
----------------------
启动前建议先确认可视化所需文件已具备：

python -m src.system_check --target streamlit

启动命令：

python -m streamlit run app/streamlit_app.py

说明：
- 默认访问地址通常为 http://localhost:8501
- 如果 comments_with_topics.parquet/xlsx/csv 不存在，页面会提示主数据缺失
- 如果 warning_results.xlsx/csv 不存在，预警页面仍可打开，但内容会不完整


八点五、工程增强说明
----------------------
1. 前端交互
- Streamlit 主页面的核心图表已改为 Plotly 交互图，支持悬停、图例开关、缩放和平移
- 评论检索页、首页样本预览页、预警页支持导出当前筛选结果为 CSV / XLSX

2. 中间结果格式
- comments_clean / comments_with_sentiment / comments_with_topics 在保留 xlsx/csv 的同时，会额外输出 parquet
- 内部读取优先 parquet；若 parquet 不存在或当前环境无法读取，会自动回退到原有 xlsx/csv，不影响评委查看和手工检查

3. 日志
- 主流程脚本日志已统一为带时间戳、模块名、级别的格式
- 日志会同时输出到终端和 outputs/logs/*.log

4. 配置管理
- 路径仍统一维护在 config.py
- 关键业务参数已集中整理到 settings.py，便于统一调整随机种子、抽样量、主题数、预警阈值和字体配置


九、常见问题与解决方案
----------------------
1. 报错：No module named 'sklearn'

原因：
- 当前命令没有运行在项目虚拟环境中
- 或者依赖未安装完整

解决：
- 先激活虚拟环境，再执行：
  python -m pip install -r requirements.txt


2. 报错：No module named 'streamlit'

原因：
- 可视化依赖未安装

解决：
- 执行：
  python -m pip install -r requirements.txt
- 再运行：
  python -m src.system_check --target streamlit


3. 报错：未找到输入文件 data/raw/comments_raw.xlsx

原因：
- 原始数据未放到标准路径

解决：
- 将原始数据放到 data/raw/comments_raw.xlsx
- 或保留为 data/raw/原始数据.xlsx，项目会自动回退读取


4. 报错：缺少 sentiment_annotation_sample_filled.* 与 sentiment_labels.json

原因：
- 情绪训练阶段缺少标注结果输入

解决：
- 如果已有标注 JSON，放到 data/processed/sentiment_labels.json 后重新运行：
  python -m src.sentiment_label_prep
  python -m src.merge_sentiment_labels
- 如果已有 filled 文件，则直接继续：
  python -m src.sentiment_model


5. 报错：Streamlit 主数据缺失

原因：
- comments_with_topics.xlsx/csv 尚未生成

解决：
- 先执行：
  python -m src.topic_model
- 或直接运行完整流程：
  bash run_pipeline.sh
  或 run_pipeline.bat
  或 .\run_pipeline.ps1


6. 图表中文乱码或显示方块

原因：
- 当前机器缺少常用中文字体

解决：
- 先执行：
  python -m src.system_check --target full
- 如果系统未安装中文字体，建议安装任一常见字体，例如：
  Microsoft YaHei
  SimHei
  Noto Sans CJK SC
  Source Han Sans SC


7. 在其他目录运行脚本时报错

说明：
- 本项目已增强为可从脚本所在目录自动切回项目根目录
- 但手动执行 Python 命令时，仍建议先 cd 到项目根目录再运行


1. 必保留源码与脚本
- src/
- app/
- config.py
- run.py
- run_pipeline.sh
- run_pipeline.bat
- run_pipeline.ps1
- setup_env.sh
- requirements.txt
- python_version.txt
- readme.txt
- README.md

2. 必保留数据入口
- data/raw/comments_raw.xlsx

3. 情绪训练相关至少保留一类
- data/processed/sentiment_annotation_sample_filled.xlsx 或 csv
  或
- data/processed/sentiment_labels.json

4. 若希望评委无需重新全量运行即可直接查看结果，建议同时保留
- data/processed/comments_clean.*
- data/processed/comments_with_sentiment.*
- data/processed/comments_with_topics.*
- outputs/figures/
- outputs/tables/
- outputs/reports/


十一、提交时建议删除的文件
--------------------------
以下内容不建议提交：

- .venv/
- .venv_backup/
- __pycache__/
- .DS_Store
- .idea/
- .vscode/
- .pytest_cache/
- .mypy_cache/
- .ruff_cache/
- outputs/logs/
- 临时压缩包（*.zip）
- 临时缓存和日志文件（*.tmp, *.temp, *.log, *.out, *.err）

说明：
- 这些文件不参与业务逻辑
- 保留它们只会增加体积或带来环境干扰


十二、评委快速验证说明
----------------------
建议按以下顺序快速验证：

方案 A：先检查环境与目录

python -m src.system_check --target full

如果全部通过，说明当前机器已具备完整运行条件。


方案 B：直接查看可视化结果

python -m src.system_check --target streamlit
python -m streamlit run app/streamlit_app.py

适用场景：
- 提交包中已经包含 data/processed/comments_with_topics.* 和 outputs/*
- 评委希望先看结果展示，而不是先全量重跑


方案 C：完整复现主流程

macOS / Linux：
bash run_pipeline.sh

Windows CMD：
run_pipeline.bat

Windows PowerShell：
.\run_pipeline.ps1


补充说明
--------
1. 本项目当前目录默认保留了复现所需的主要数据与结果文件，评委可直接运行自检、主流程和可视化。
2. 若提交平台对体积有限制，可采用“保留标准输入文件 + 保留关键中间结果/典型样本 + 单独提供完整数据下载方式”的策略，但不要删除主流程必须依赖的文件。
3. 本项目所有复现增强修改均以最小侵入方式完成，不改变业务逻辑、不改变分析结论、不改变原始运行主链路。
