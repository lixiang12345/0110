# 截图说明

| 文件 | 内容 | 生成方式 |
|---|---|---|
| `00-dev-claude-code-agent.png` | 开发过程：Claude Code（Agent 工具）正在写 `tests/test_report.py` 并执行 shell 命令 | 真实窗口截图（`screencapture -l <windowID>`，只包含该终端窗口本身） |
| `01-run-results-evaluate.png` | 运行结果：逐条检测结论、检出率指标、分层消融对比 | 由 `docs/run-logs/evaluate.ansi` 渲染 |
| `02-run-results-robustness.png` | 运行结果：同义改写鲁棒性探针，留存率 50% | 由 `docs/run-logs/robustness.ansi` 渲染 |
| `03-taxonomy.png` | 幻觉分类体系的七个类别及判定标准 | 由 `docs/run-logs/taxonomy.ansi` 渲染 |
| `04-tests.png` | 测试套件运行结果 | 由 `docs/run-logs/pytest.ansi` 渲染 |

## 关于渲染

后四张不是屏幕截图，是**把真实终端输出渲染成的图片**，这里说明清楚以免误解。

流程分两步：

1. 用 `script(1)` 起一个伪终端真实执行命令，把带 ANSI 颜色的 stdout 原样存到
   `docs/run-logs/*.ansi`。这些日志文件一并提交，图片内容与它们逐字节对应，可自行核对。
2. `tools/render_terminal.py` 把 ANSI 转成 HTML，再用 headless Chrome 截成 PNG。

之所以不直接截屏：截屏会把屏幕上其它窗口的内容一起拍进去。渲染方式只包含命令输出本身。

想自己复现：

```bash
script -q /dev/null env PYTHONPATH=src python3 -m hallucination_detector evaluate --mode mock --no-write \
  > docs/run-logs/evaluate.ansi
python3 tools/render_terminal.py docs/run-logs/evaluate.ansi out.png "运行结果" "make evaluate"
```

渲染脚本里有一个和终端语义对齐的细节：汉字在终端占两列，而等宽字体的 CJK 回退字形
宽度并不是西文字符的两倍，直接塞进 `<pre>` 会错行。脚本给每个宽字符套了
`width: 2ch` 的盒子，与 `report.py` 里 `_width()` 的假设保持一致。
`─`（U+2500）属于 East Asian Ambiguous，按一列处理。
