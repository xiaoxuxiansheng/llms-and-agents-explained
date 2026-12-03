# 第一卷 · 初入江湖：LLM 到底怎么运行

[English](README.md) | **简体中文** · [系列首页](../README.zh-CN.md)

先跑通生成循环，再打开模型内部，继续理解记忆、知识来源与指令响应。五关均已有中英文正文，第一卷已完整上线。

| 关卡 | 问题 | 阅读 |
| --- | --- | --- |
| 01 | 发出一条消息，AI 怎样生成回答？ | [English](01-from-message-to-answer/README.md) · [中文](01-from-message-to-answer/README.zh-CN.md) |
| 02 | 走进 `model()`：模型是怎样利用上下文的？ | [English](02-inside-model/README.md) · [中文](02-inside-model/README.zh-CN.md) |
| 03 | AI 说“记住了”，到底记在哪里？ | [English](03-memory-and-context/README.md) · [中文](03-memory-and-context/README.zh-CN.md) |
| 04 | 我没教过它，它的知识从哪里来？ | [English](04-where-knowledge-comes-from/README.md) · [中文](04-where-knowledge-comes-from/README.zh-CN.md) |
| 05 | 同一句话，AI 怎么知道该回答、翻译，还是续写？ | [English](05-answer-translate-or-continue/README.md) · [中文](05-answer-translate-or-continue/README.zh-CN.md) |

第一关不需要 API Key 或模型安装。伪代码着重解释逻辑流程，模型内部细节与性能优化留待后续展开。

---

[English](README.md) | **简体中文** · [系列首页](../README.zh-CN.md)
