# 大模型闯关录

[English](README.md) | **简体中文**

**从 LLM 到 Agent，一篇讲透一个问题。**

写给会编程、但没学过机器学习的工程师。从具体例子出发，配上伪代码，沿着可追踪的数据流，弄清 LLM 与 Agent 如何工作，再一步步把这些理解用到真实业务中。

**[开始第一关：发出一条消息，AI 怎样生成回答 →](01-how-llms-work/01-from-message-to-answer/README.zh-CN.md)**

**[最新第五关：同一句话，AI 怎么知道该回答、翻译，还是续写？ →](01-how-llms-work/05-answer-translate-or-continue/README.zh-CN.md)**

阅读第一篇不需要下载模型、准备 API Key，也不要求机器学习基础。文中的代码用于讲解机制，是伪代码，不是可以直接运行的 SDK 教程。

![系列学习地图：当前在第一卷第 05 关](assets/series-roadmap/roadmap-lesson-05.published.zh-CN.png)

## 闯关路线

| 卷 | 主题 | 我们要走到哪里 | 当前进度 |
| --- | --- | --- | --- |
| [第一卷 · 初入江湖](01-how-llms-work/README.zh-CN.md) | LLM 到底怎么运行 | 从会使用到懂机制 | 五关全部上线 |
| [第二卷 · 识破招式](02-why-llms-behave-this-way/README.zh-CN.md) | 为什么时灵时不灵 | 从理解原理到改善使用 | 待解锁，具体关卡待定 |
| [第三卷 · 借力出招](03-llms-in-real-world-applications/README.zh-CN.md) | 让模型接入真实业务 | 从做出演示到可靠交付 | 待解锁，具体关卡待定 |

## 第一卷：LLM 到底怎么运行

| 关卡 | 本篇要回答的问题 | 阅读 |
| --- | --- | --- |
| 01 | 发出一条消息，AI 怎样生成回答？ | [中文](01-how-llms-work/01-from-message-to-answer/README.zh-CN.md) · [English](01-how-llms-work/01-from-message-to-answer/README.md) |
| 02 | 走进 `model()`：模型是怎样利用上下文的？ | [English](01-how-llms-work/02-inside-model/README.md) · [中文](01-how-llms-work/02-inside-model/README.zh-CN.md) |
| 03 | AI 说“记住了”，到底记在哪里？ | [English](01-how-llms-work/03-memory-and-context/README.md) · [中文](01-how-llms-work/03-memory-and-context/README.zh-CN.md) |
| 04 | 我没教过它，它的知识从哪里来？ | [English](01-how-llms-work/04-where-knowledge-comes-from/README.md) · [中文](01-how-llms-work/04-where-knowledge-comes-from/README.zh-CN.md) |
| 05 | 同一句话，AI 怎么知道该回答、翻译，还是续写？ | [English](01-how-llms-work/05-answer-translate-or-continue/README.md) · [中文](01-how-llms-work/05-answer-translate-or-continue/README.zh-CN.md) |

## 怎么读这个系列

建议从第一关开始，沿着「消息 → token ID → 候选分数 → 选出 token → 更新上下文」这条线往下走。每篇集中回答一个问题：先看清输入、处理过程和输出，关键环节再适当深入，教学简化会说明边界。

每篇已上线文章都有中英文版本和对应配图。页面顶部和底部都可以切换语言；英文版分词示例中保留的中文，是用于对照编号的示例数据。

## 边学、边验证、边分享

这既是一个业务工程师的学习笔记，也是一份持续完善的分享。欢迎指出事实错误、没有讲清的地方，或者提供更直观的例子。参与方式见[贡献指南](CONTRIBUTING.zh-CN.md)。

## 目录结构

```text
README.md                       英文首页
README.zh-CN.md                 中文首页
01-how-llms-work/
  README.md                     第一卷英文目录
  README.zh-CN.md               第一卷中文目录
  01-from-message-to-answer/
    README.md                   第一篇英文正文
    README.zh-CN.md             第一篇中文正文
  02-inside-model/
    README.md                   第二篇英文正文
    README.zh-CN.md             第二篇中文正文
  03-memory-and-context/
    README.md                   第三篇英文正文
    README.zh-CN.md             第三篇中文正文
  04-where-knowledge-comes-from/
    README.md                   第四篇英文正文
    README.zh-CN.md             第四篇中文正文
  05-answer-translate-or-continue/
    README.md                   第五篇英文正文
    README.zh-CN.md             第五篇中文正文
02-why-llms-behave-this-way/     第二卷：待解锁
03-llms-in-real-world-applications/  第三卷：待解锁
assets/                        共用的中英文配图
```

## 项目参考

README 组织文章、课程目录与语言入口的设计，参考了微软的 [Generative AI for Beginners](https://github.com/microsoft/generative-ai-for-beginners)。本项目是独立创作的系列，使用自己的文章与配图。
