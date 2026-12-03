# LLMs & Agents, Explained

**English** | [简体中文](README.zh-CN.md)

**One question at a time. From LLMs to agents, with data flows you can follow.**

For software engineers who can write code but haven’t studied machine learning. We use concrete examples, pseudocode, and bilingual diagrams to explain what happens between a user’s request and an AI system’s response—and eventually, its actions.

**[Start with Lesson 01: How Does a Message Become an Answer? →](01-how-llms-work/01-from-message-to-answer/README.md)**

**[New: Lesson 05 — Answer, Translate, or Continue: How Does an LLM Know What to Do? →](01-how-llms-work/05-answer-translate-or-continue/README.md)**

No model download, API key, or machine learning background is needed for the first article. The code is explanatory pseudocode, not a runnable SDK tutorial.

![Series roadmap, with Lesson 05 highlighted](assets/series-roadmap/roadmap-lesson-05.published.en.png)

## The learning path

| Part | Question | Goal | Status |
| --- | --- | --- | --- |
| [I · How LLMs Work](01-how-llms-work/README.md) | What happens inside a language model? | From using AI to understanding its mechanisms | All five lessons available |
| [II · Why LLMs Behave This Way](02-why-llms-behave-this-way/README.md) | Why does it work well sometimes and fail at others? | Turn understanding into better use | Locked · lessons to be defined |
| [III · Connecting LLMs to Real-World Applications](03-llms-in-real-world-applications/README.md) | How do we put models to work in a real business? | From a demo to dependable delivery | Locked · lessons to be defined |

## Part I: How LLMs Work

| Lesson | Topic | Read |
| --- | --- | --- |
| 01 | How Does a Message Become an Answer? | [English](01-how-llms-work/01-from-message-to-answer/README.md) · [中文](01-how-llms-work/01-from-message-to-answer/README.zh-CN.md) |
| 02 | Inside `model()`: How Does an LLM Use Context? | [English](01-how-llms-work/02-inside-model/README.md) · [中文](01-how-llms-work/02-inside-model/README.zh-CN.md) |
| 03 | When AI Says “I’ll Remember,” Where Does That Memory Go? | [English](01-how-llms-work/03-memory-and-context/README.md) · [中文](01-how-llms-work/03-memory-and-context/README.zh-CN.md) |
| 04 | Where Does an LLM’s Knowledge Come From? | [English](01-how-llms-work/04-where-knowledge-comes-from/README.md) · [中文](01-how-llms-work/04-where-knowledge-comes-from/README.zh-CN.md) |
| 05 | Answer, Translate, or Continue: How Does an LLM Know What to Do? | [English](01-how-llms-work/05-answer-translate-or-continue/README.md) · [中文](01-how-llms-work/05-answer-translate-or-continue/README.zh-CN.md) |

## How to read this series

Start with Lesson 01 and follow the data: messages → token IDs → candidate scores → a selected token → updated context. Each article answers one main question. We explain important mechanisms without requiring you to work through every mathematical detail, and we label teaching simplifications explicitly.

Each available article has an English and a Simplified Chinese edition, with matching diagrams. Use the language links at the top or bottom of a page to switch editions. Chinese strings in English tokenization examples are intentional example data, with explanations in English.

## Learning in public

This series is a working engineer’s learning notebook, checked and refined as it develops. Corrections, unclear passages, and better examples are welcome. See [Contributing](CONTRIBUTING.md) for how to help.

## Repository layout

```text
README.md                       English series home
README.zh-CN.md                 Chinese series home
01-how-llms-work/
  README.md                     English part index
  README.zh-CN.md               Chinese part index
  01-from-message-to-answer/
    README.md                   English article
    README.zh-CN.md             Chinese article
  02-inside-model/
    README.md                   English article
    README.zh-CN.md             Chinese article
  03-memory-and-context/
    README.md                   English article
    README.zh-CN.md             Chinese article
  04-where-knowledge-comes-from/
    README.md                   English article
    README.zh-CN.md             Chinese article
  05-answer-translate-or-continue/
    README.md                   English article
    README.zh-CN.md             Chinese article
02-why-llms-behave-this-way/     Part II: planned
03-llms-in-real-world-applications/  Part III: planned
assets/                        Shared bilingual illustrations
```

## Inspiration

The README-based lessons, curriculum navigation, and visible language entry points are inspired by Microsoft’s [Generative AI for Beginners](https://github.com/microsoft/generative-ai-for-beginners). This is an independent series with its own articles and illustrations.
