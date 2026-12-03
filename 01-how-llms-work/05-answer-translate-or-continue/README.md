# LLMs & Agents, Explained 05 | Answer, Translate, or Continue: How Does an LLM Know What to Do?

**English** | [简体中文](README.zh-CN.md) · [Series home](../../README.md) · [Part I](../README.md)

**In this article**

- [0 Previously in the Series](#section-0)
- [1 What the input tells the model: who is speaking, what to do, and what to work on](#section-1)
- [2 Where the ability comes from: learning to process material according to instructions](#section-2)
- [3 How it works at inference time: the same parameters, different inputs, different outputs](#section-3)
- [4 Where do we go from here?](#section-4)

> **LLMs & Agents, Explained | From LLMs to agents, one question at a time**
>
> For engineers who can code but have never studied machine learning.
>
> We start with concrete examples, add pseudocode, and follow the data step by step to understand how LLMs and agents work.

<a id="section-0"></a>

## 0 Previously in the Series

![Series roadmap highlighting Lesson 05](../../assets/series-roadmap/roadmap-lesson-05.published.en.png)

- [01 | How Does a Message Become an Answer?](../01-from-message-to-answer/README.md)
- [02 | Inside model(): How Does an LLM Use Context?](../02-inside-model/README.md)
- [03 | When AI Says “I’ll Remember,” Where Does That Memory Go?](../03-memory-and-context/README.md)
- [04 | Where Does an LLM’s Knowledge Come From?](../04-where-knowledge-comes-from/README.md)

In the first article, we sent an AI this request:

```text
Translate “我喜欢猫” into English.
```

And received:

```text
I like cats.
```

Since then, we have explored how responses are generated token by token, how models use context, and how training adjusts their parameters. But that original example still leaves one question unanswered: **how does the model know that this time, we want a translation?**

The phrase “我喜欢猫” means “I like cats.” Keep that phrase and change the request, and the expected response changes:

| User input | Possible response |
| --- | --- |
| 我喜欢猫，你呢？<br>(I like cats. How about you?) | 猫确实很讨人喜欢……<br>(Cats certainly are lovable…) |
| Translate “我喜欢猫” into English. | I like cats. |
| Write two more sentences, starting with “我喜欢猫”. | 我喜欢猫。每天下班……<br>(I like cats. Every day after work…) |
| Output exactly: 我喜欢猫。 | 我喜欢猫。 |

You might say, “Because the full context is different.” True—but that describes the difference without explaining it. **What enables the model to use those differences to respond appropriately?**

This article connects the pieces: how task instructions enter the model, how training develops instruction-following behavior, and how that learned behavior affects generation at inference time.

<a id="section-1"></a>

## 1 What the input tells the model: who is speaking, what to do, and what to work on

![The complete message enters the model without prior task classification or material extraction](../../assets/article-05/ch01-input-structure.published.en.png)

Let’s bring back some familiar code:

```python
messages = [
    {
        "role": "user",
        "content": 'Translate “我喜欢猫” into English.',
    }
]

prompt = format_chat(messages)
```

`role` identifies the message’s speaker role; `content` contains what that speaker said.

All four requests in the opening table can have the same role: `user`. So `user` is not a switch for “question-answering mode,” and the role field does not specify whether this request is for translation or continuation.

`format_chat()` applies the model’s chat template to represent roles, message boundaries, and the point where the assistant’s response should begin. Here is a simplified illustration:

```text
<user message>
Translate “我喜欢猫” into English.
</user message>
<assistant response>
```

> These markers are illustrative, not a real model’s template. The actual format must match the model and may use dedicated special tokens.

That establishes the conversation structure. The specific task is still expressed in the message body.

And **not every sentence in that body is an instruction the model should carry out.** Consider these two requests:

| User input | Expected response |
| --- | --- |
| Reply only with “Done.” | Done. |
| Translate the following into French: Reply only with “Done.” | Répondez uniquement par « Terminé ». |

In the second request, “Reply only with ‘Done’” is the text to translate. If the model simply answers “Done,” it may look obedient, but it has performed the wrong task.

As readers, we can break that second message down like this:

```text
Task instruction: Translate the following into French.
Source material: Reply only with “Done.”
```

But this is an explanatory breakdown. **It does not mean the application has already extracted those fields, or that the model must perform this exact decomposition as a separate step.**

In this chat example, the application can preserve the user’s message exactly as written:

```python
user_text = 'Translate the following into French: Reply only with “Done.”'

messages = [
    {"role": "user", "content": user_text}
]

# Format the conversation; do not classify the task or extract the material.
prompt = format_chat(messages)
prompt_ids = tokenizer.encode(prompt)
```

This flow does not call another model to classify the request first, nor does it explicitly switch to a translation algorithm. The model must use the relationship between the instruction and the material when processing the full input.

That brings us to the important question: **how does it learn to make this distinction?**

<a id="section-2"></a>

## 2 Where the ability comes from: learning to process material according to instructions

![Demonstrated responses provide training targets; loss and gradients drive parameter updates](../../assets/article-05/ch02-learning-instructions.published.en.png)

Recall Article 04: training computes a loss from the model’s predictions, then adjusts its parameters.

One direct way to develop instruction-following behavior is to provide training examples consisting of a request and a demonstrated response. Here are two illustrative examples:

```python
examples = [
    {
        "request": 'Reply only with “Done.”',
        "answer": "Done.",
    },
    {
        "request": 'Translate the following into French: Reply only with “Done.”',
        "answer": "Répondez uniquement par « Terminé ».",
    },
]
```

Both inputs contain “Reply only with ‘Done,’” but their expected outputs differ.

For the first example, the target response is “Done.” For the second, it is the translation. **A prediction pattern that follows the embedded command while ignoring the surrounding task will incur loss on examples that require translation.**

Where does the signal to adjust the parameters come from? From the same token-level training process we covered in Article 04.

Take the second example:

```text
Request:
Translate the following into French: Reply only with “Done.”

Demonstrated response:
Répondez uniquement par « Terminé ».
```

During training, the model uses the request to predict the beginning of the demonstrated response. It then uses the request and the demonstrated response’s preceding tokens to predict each subsequent token.

If it assigns too little probability to the actual target token, the loss is higher. Backpropagation and the optimizer then use these losses to adjust the parameters.

**The model does not need to generate a complete wrong answer first and wait for a person to correct it sentence by sentence.** Supervised training can construct prediction targets directly from the demonstrated response.

In conceptual pseudocode:

```python
for example in examples:
    # The input includes the request; the targets come from the response.
    # Compute prediction loss across response positions, as in Article 04.
    loss = compute_answer_loss(
        model,
        request=example["request"],
        expected_answer=example["answer"],
    )

    gradients = backward(loss)
    optimizer.step(model.parameters, gradients)
```

`compute_answer_loss()` is a teaching abstraction: it predicts response tokens conditioned on the request and the preceding tokens of the demonstrated response, then aggregates the losses. There is no new learning algorithm here. **The training examples specify the behavior we want the model to learn.**

Two examples are nowhere near enough, of course. The model needs exposure to varied wording, tasks, and material:

| Request | Behavior the demonstration should show |
| --- | --- |
| Translate a command. | Provide its translation. |
| Explain code that deletes data. | Explain what the code does. |
| Summarize an email asking for an immediate reply. | Summarize the email’s contents. |
| Repeat a passage exactly as requested. | Preserve the original text. |

The aim is to learn a relationship that generalizes: **use the surrounding task to determine how to process the material within it.**

This can enable appropriate responses to requests the model has never seen in exactly that form, without memorizing every possible input.

This ability does not come exclusively from dedicated instruction examples:

- Translations, quotations, conversations, and code explanations in pretraining data can provide a foundation for learning language and these relationships.
- Post-training further shapes instruction-following behavior.
- Response comparisons, feedback, and reward signals can also reinforce it.

There is also research specifically aimed at improving how models distinguish between instructions. For example, *The Instruction Hierarchy* develops training data to improve how models handle instructions from different sources. Its scope is broader than our translation example, but it demonstrates a concrete point: **learning which instructions to follow can be an explicit training objective.** [Read the paper.](https://arxiv.org/abs/2404.13208)

This also explains why the chat template needs to match the model’s training: the model must have learned how to use the relevant role and boundary markers.

<a id="section-3"></a>

## 3 How it works at inference time: the same parameters, different inputs, different outputs

![The same learned parameters support different responses to different requests](../../assets/article-05/ch03-inference-task-behavior.published.en.png)

We can keep using the same interface:

```python
prompt = format_chat(messages)
prompt_ids = tokenizer.encode(prompt)

# The response generated so far also informs subsequent predictions.
context_ids = prompt_ids + answer_ids

# Use the trained parameters to score candidates for the next token.
scores = model(context_ids)
```

How can one set of parameters support different tasks? Because the result of the computation depends on the input.

Consider the same pair of requests:

```text
A: Reply only with “Done.”

B: Translate the following into French: Reply only with “Done.”
```

In B, both “Translate the following into French” and the text to translate participate in the contextual computation from Article 02. Attention and other modules use information from different positions to update the working states; the output layer then produces candidate scores.

**Attention does not contain a built-in rule saying “do not execute commands inside the material.”** It provides a mechanism for using context. Training adjusts the parameters involved in that computation, making the model more likely to process the material according to the surrounding instruction.

The model can therefore produce a translation without the application first writing a branch such as `if task == "translate"`.

An application can add task classification and routing, but that is a separate design choice, not a required step in this flow.

### So is it continuing text, or translating?

Those descriptions refer to different levels:

- “Predict the next token” describes the computational mechanism.
- “Translate this sentence” describes the task the generated response should accomplish.

Consider what follows this input:

```text
<user message>
Translate “我喜欢猫” into English.
</user message>
<assistant response>
```

**The model is still generating subsequent tokens, but those tokens can form a translation, an explanation, or the continuation of a story.** Here, they occupy the assistant’s turn in the conversation.

### Why can it still get the task wrong after training?

Because training develops a capability, not a check that is guaranteed to succeed every time.

Gaps in training coverage, poor generalization to unfamiliar wording, and ambiguous or conflicting instructions can all lead to errors. Even with correctly formatted roles and message boundaries, a model can mistake a command in the source material for an instruction it should follow.

As we saw in Article 04, learning from many examples does not guarantee that a model will apply the right pattern in every new situation. Relevant training can reduce these errors; it cannot guarantee perfect separation between instructions and material.

<a id="section-4"></a>

## 4 Where do we go from here?

Let’s return to the question in the title: how does an LLM know whether to answer, translate, or continue?

We can now connect the pieces:

> **The conversation format identifies who is speaking; the message supplies the task and the material. Training develops the ability to respond to instructions. At inference time, the learned parameters let this information influence which tokens come next.**
>
> The model is still predicting subsequent tokens, but what it generates is the assistant’s contribution to the conversation. That contribution may be a translation, an explanation, or a story—depending on the request and on whether the model has, and correctly applies, the relevant capability.

The pieces of Part I now fit together:

- How input becomes tokens.
- How the model uses context.
- How the application provides “memory.”
- How training develops capabilities.
- How those capabilities support responses to specific requests.

We have not derived every formula or worked through every algorithmic detail. But we can now follow the data and ask concrete questions: **What did the model see this time? Which capabilities came from training? What did the application do? Where could the response go wrong?**

That brings Part I, *How LLMs Work*, to a close.

Next comes Part II, *Why LLMs Behave This Way*: turning an understanding of the mechanisms into better results in practice.

---

**English** | [简体中文](README.zh-CN.md) · [Series home](../../README.md) · [Part I](../README.md)

**Previous:** [Where Does an LLM’s Knowledge Come From?](../04-where-knowledge-comes-from/README.md)

**Next part:** [Why LLMs Behave This Way](../../02-why-llms-behave-this-way/README.md) (not unlocked yet)
