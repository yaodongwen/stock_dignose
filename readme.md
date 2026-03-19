# A 股自选股分析工具

这是一个基于 `新浪 K 线 + akshare 实时行情 + 技术指标` 的命令行分析脚本。  
运行后会自动扫描 `config.py` 里的自选股，输出：

- 短线评分和建议
- 长线评分和建议
- 综合建议
- 买点 / 止损 / 止盈
- 风险标签
- 每只股票的技术分析图

## 1. 环境要求

建议使用：

- Python 3.12
- macOS / Linux / Windows 都可以

## 2. 安装依赖

如果你用 `conda`，可以这样创建环境：

```bash
conda create -n stocks python=3.12
conda activate stocks
```

然后安装依赖：

```bash
pip install pandas requests pandas_ta matplotlib mplfinance tabulate rich akshare
```

如果你不用 `conda`，直接在现有 Python 3 环境里执行上面的 `pip install` 也可以。

## 3. 运行方式

在项目根目录执行：

```bash
python3 diagnose.py
```

如果你的系统里 `python` 指向的是 Python 3，也可以：

```bash
python diagnose.py
```

## 4. 常用命令

### 4.1 扫描自选股并按综合评分排序

```bash
python3 diagnose.py
```

### 4.2 只看自选池里今天真正可能能买的股票

```bash
python3 diagnose.py --scope watchlist --mode buy
```

这个模式会重点筛：

- 短线评分是否达标
- 风险收益比是否合格
- 当前价格是否还在买点附近
- 是否被风险过滤否决

### 4.3 在 A 股市场里自动找今天更适合买入的股票

```bash
python3 diagnose.py --scope market --mode buy --no-plot
```

说明：

- `--scope market` 表示先从全市场做预筛，再逐只深度分析
- `--mode buy` 表示只输出今天候选池
- `--no-plot` 表示不生成图表，市场扫描时建议开启，否则会很慢

第一次使用市场模式，建议先刷新并缓存股票列表：

```bash
python3 diagnose.py --refresh-code-list --scope market --mode buy --no-plot
```

之后即使实时接口不稳定，程序也会优先使用本地缓存的股票列表。

默认情况下，程序会：

- 历史 K 线优先使用本地缓存
- 自动补拉最近一小段 K 线，尽量覆盖今天最新数据

如果你希望强制全量刷新 K 线历史数据，不使用本地 K 线缓存：

```bash
python3 diagnose.py --scope market --mode buy --no-plot --refresh-kline
```

### 4.4 控制展示数量

例如只看前 10 名：

```bash
python3 diagnose.py --scope market --mode buy --top-n 10 --no-plot
```

### 4.5 控制全市场预筛规模

默认会先预筛一批股票，再做完整分析。  
如果你想扩大扫描范围，比如先筛 200 只：

```bash
python3 diagnose.py --scope market --mode buy --market-prelimit 200 --no-plot
```

注意：

- 现在市场模式会尽量“补位扫描”
- 目标不是扫满 200 个代码就停
- 而是尽量拿满 200 只有效分析结果再停止

如果你想把本次筛出的“可买”股票直接追加到自选列表：

```bash
python3 diagnose.py --scope market --mode buy --append-buy-watchlist
```

如果你想把本次筛出的“可观察”股票也追加到自选列表：

```bash
python3 diagnose.py --scope market --mode buy --append-observe-watchlist
```

程序会自动更新 [config.py](/Users/yaodongdong/WorkPlace/test/stooks/config.py) 里的：

- `STOCK_MAP`
- `WATCHLIST`

### 4.6 用 DeepSeek 对候选股做二次复核

先设置环境变量：

```bash
export DEEPSEEK_API_KEY=你的_api_key
```

默认情况下：

- 自选模式默认开启 DeepSeek 二次复核
- 市场模式默认也开启 DeepSeek 二次复核
- 默认复核前 5 只候选股票

这些默认值都可以直接在 [config.py](/Users/yaodongdong/WorkPlace/test/stooks/config.py) 里修改：

- `DEEPSEEK_ENABLED_BY_DEFAULT`
- `DEEPSEEK_REVIEW_TOP_N`
- `DEEPSEEK_BASE_URL`
- `DEEPSEEK_MODEL_NAME`
- `DEEPSEEK_TIMEOUT`

例如：

```bash
python3 diagnose.py --scope watchlist --mode buy
```

市场模式下默认也是前 5 只：

```bash
python3 diagnose.py --scope market --mode buy --no-plot
```

可选参数：

- `--deepseek-review`：开启 DeepSeek 二次复核
- `--no-deepseek-review`：关闭 DeepSeek 二次复核
- `--deepseek-top-n`：复核前几只候选股票
- `--deepseek-model`：临时指定模型

### 4.7 运行过去一个月的无未来函数回测

回测规则：

- 买点按信号日收盘价
- 卖点按卖出信号触发后的次日开盘价
- 当天只使用当天及之前的数据，不引入未来数据

回测自选池，三种模式都跑：

```bash
python3 diagnose.py --backtest --backtest-style both --backtest-days 30
```

只回测超短线双模式（强势突破 + 低吸反转）：

```bash
python3 diagnose.py --backtest --backtest-style short --backtest-days 30
```

只回测趋势波段：

```bash
python3 diagnose.py --backtest --backtest-style long --backtest-days 30
```

只回测超短突破：

```bash
python3 diagnose.py --backtest --backtest-style short_breakout --backtest-days 30
```

只回测超短低吸：

```bash
python3 diagnose.py --backtest --backtest-style short_dip --backtest-days 30
```

只回测趋势波段独立模式：

```bash
python3 diagnose.py --backtest --backtest-style trend --backtest-days 30
```

回测输出现在还会额外显示：

- 策略账户汇总
- 基准指数对比（默认 `沪深300`）
- 最大回撤
- 个股策略明细
- 交易明细
- 截止回测日仍持仓

你可以在 [config.py](/Users/yaodongdong/WorkPlace/test/stooks/config.py) 调这些回测参数：

- `BACKTEST_SHORT_MIN_SHORT_SCORE`
- `BACKTEST_SHORT_MIN_ENTRY_SCORE`
- `BACKTEST_SHORT_MIN_RR`
- `BACKTEST_LONG_MIN_LONG_SCORE`
- `BACKTEST_LONG_MIN_SHORT_SCORE`
- `BACKTEST_LONG_MIN_ENTRY_SCORE`
- `BACKTEST_LONG_MAX_RSI`
- `BACKTEST_LONG_MAX_RET10`
- `BACKTEST_BENCHMARK_SYMBOL`
- `BACKTEST_BENCHMARK_NAME`

## 5. 运行后会发生什么

脚本会做这些事：

1. 读取 [config.py](/Users/yaodongdong/WorkPlace/test/stooks/config.py) 中的 `WATCHLIST`
2. 拉取每只股票的历史 K 线
3. 计算 MA / MACD / KDJ / RSI / BOLL / ATR / ADX 等指标
4. 拉取实时量比、PE、PB、换手率等数据
5. 输出分析结果到终端
6. 把图表保存到 `stock_charts/` 目录

如果你使用 `--scope market`，程序会先从全市场快照里做一轮预筛，优先挑出更活跃、更像今天有交易机会的股票，再进入完整分析。

终端运行时会显示一条总进度条，包含：

- 当前阶段
- 已完成数量 / 总数量
- 已耗时
- 预计剩余时间

## 6. 自定义股票列表

如果你想改分析的股票，编辑 [config.py](/Users/yaodongdong/WorkPlace/test/stooks/config.py) 里的这两项：

- `STOCK_MAP`
- `WATCHLIST`

一般来说：

- `STOCK_MAP` 用来维护代码和名称映射
- `WATCHLIST` 用来决定本次扫描哪些股票

## 7. 输出目录

运行后会自动创建这些目录：

- `stock_charts/`：保存每只股票的分析图
- `cache/`：预留缓存目录
- `cache/kline/`：保存个股 K 线缓存

## 8. 常见问题

### 7.1 `python: command not found`

说明你的系统里没有 `python` 这个命令，改用：

```bash
python3 diagnose.py
```

### 7.2 提示缺少某个库

重新安装依赖：

```bash
pip install pandas requests pandas_ta matplotlib mplfinance tabulate rich akshare
```

### 7.3 没拿到量比 / PE / PB / 股息率

通常有几种原因：

- `akshare` 没安装成功
- 网络访问失败
- 第三方数据接口临时变动

即使这部分失败，脚本通常仍可以基于 K 线完成部分分析。

### 7.4 图表没有生成

先确认这些库都安装了：

```bash
pip install matplotlib mplfinance
```

如果是在服务器或无图形环境运行，终端分析通常还能正常输出，但保存图表可能受环境影响。

### 7.5 图表中文显示成方块

程序现在会自动尝试选择系统里可用的中文字体。  
如果仍然显示异常，通常是你的系统环境里缺少常见中文字体，可以安装一套中文字体后再重新运行。

### 8.5 市场扫描太慢

建议这样运行：

```bash
python3 diagnose.py --scope market --mode buy --no-plot --top-n 10 --market-prelimit 80
```

这样会明显更快。

## 9. 免责声明

本项目仅供学习和研究使用，不构成任何投资建议。
