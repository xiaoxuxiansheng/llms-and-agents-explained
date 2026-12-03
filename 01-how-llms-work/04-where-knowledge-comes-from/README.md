# LLMs & Agents, Explained 04 | Where Does an LLM’s Knowledge Come From?

**English** | [简体中文](README.zh-CN.md) · [Series home](../../README.md) · [Part I](../README.md)

**In this article**

- [0 Previously in the Series](#section-0)
- [1 If It Isn’t in the Chat History, How Does the Model Know It?](#section-1)
- [2 During Training, Who Supplies the Right Answer?](#section-2)
- [3 After a Bad Prediction, What Actually Changes?](#section-3)
- [4 Why Can Learning from Examples Help with New Problems?](#section-4)
- [5 Is There an Encyclopedia Hidden in the Parameters?](#section-5)
- [6 How Does Next-Token Prediction Become Question Answering?](#section-6)
- [7 Connect Training to Inference: How Learned Knowledge Shapes an Answer](#section-7)

> **LLMs & Agents, Explained | From LLMs to Agents, One Question at a Time**
>
> For engineers who can code but haven’t studied machine learning.
>
> We start with concrete examples and pseudocode, then follow the data step by step to understand how LLMs and agents work.

<a id="section-0"></a>

## 0 Previously in the Series

![roadmap lesson 04](../../assets/series-roadmap/roadmap-lesson-04.en.png)

- [01 | How Does AI Turn a Message into a Response?](../01-from-message-to-answer/README.md)
- [02 | Inside model(): How Does an LLM Use Context?](../02-inside-model/README.md)
- [03 | When AI Says “I’ll Remember,” Where Does That Memory Go?](../03-memory-and-context/README.md)

<a id="section-1"></a>

## 1 If It Isn’t in the Chat History, How Does the Model Know It?

![context and trained parameters](../../assets/article-04/context-and-trained-parameters.en.png)

In the previous article, we built up an AI chat application with conversation history, summaries, long-term memory, and project rules.

For any of that information to influence an answer, the application has to include it in the input it sends to the model:

```text
Save information
    ↓
The application reads it
    ↓
Select it for the current context
    ↓
Pass it to the model to generate a response
```

But that leaves one kind of question unanswered. You open a fresh chat and ask:

> How do I get the length of a list in Python?

The model might immediately reply:

```python
len(my_list)
```

You haven’t provided any Python background in this conversation. You haven’t taught it an introductory course or added the documentation for `len()` to a project file. So how does it know?

Is there a hidden Python handbook somewhere, alongside all the storage we explored in Article 03?

### First, Look at What We Actually Send

> To keep the explanation focused, the system in this article uses the loaded model without searching the web or retrieving other materials behind the scenes. We’ll explore those capabilities in Part III.

Using the teaching interface from the earlier articles:

```python
messages = [
    {
        "role": "user",
        "content": "How do I get the length of a list in Python?",
    }
]

answer = generate(messages)
```

The model might generate:

```text
You can use len():

length = len(my_list)
```

Let’s check what we supplied:

```text
No explanation of how len() works.
No earlier conversation about Python.
No Python documentation retrieved for this request.
```

**The current context supplies the question, but it does not directly supply the answer.** Where, then, does the ability to answer come from?

### The Model Was Trained Before the Conversation Began

So far, we’ve been calling a ready-to-use `model()`. It doesn’t start from scratch when the user clicks Send.

Before being made available for use, the model goes through training. The resulting parameters are saved and later loaded:

```python
# Before serving requests, load the trained parameters.
model = load_model(trained_parameters)

# When a question arrives, prepare the input.
prompt = format_chat(messages)
context_ids = tokenizer.encode(prompt)

# As in Articles 01 and 02, this teaching interface returns
# candidate scores for the next token.
scores = model(context_ids)
```

`trained_parameters` includes the numbers we met in Article 02:

```text
Vectors in the embedding table
Weights used by attention
Weights used by feed-forward networks
Weights used by the output layer
…
```

In Article 02, we treated these as parameters that were already available and followed how they were used during inference. Now we’ll go one step further back: **how did those numbers get their values?**

> Training repeatedly adjusts trainable parameters using training data and learning objectives, allowing the model to develop capabilities for working with language, code, and other content.

By the time we ask a question, the model has already learned something.

> Saying that knowledge and capabilities are reflected in the parameters does not mean that one row literally says, “Use len() for list length.” The parameters work together to influence the response.

### Context and Parameters Both Shape the Answer

```text
Current context                         Trained parameters
The question about Python list length    Previously learned capabilities
              │                                  │
              └────────────────┬─────────────────┘
                               ↓
                      model() computation
                               ↓
                  Candidate scores for the next token
                               ↓
                    Generate the answer step by step
```

- The context tells the model what the current task is, what is being discussed, and what material is available to refer to.
- The trained parameters participate in the computation, shaping how the model processes that material and scores possible next tokens.

The response comes from both. A new chat can have no previous conversation history while still calling **a model that has already been trained.**

> Think of giving a programmer a new problem. The sheet of paper contains only the question, yet they may still solve it: they learned to program before they picked up the sheet.

### Prior Learning Does Not Supply Today’s Business Data

Now change the question:

> How many new merchants signed up on our platform today?

If that number is absent from the context and the application hasn’t queried the business system, the model cannot reliably know today’s actual result from its trained capabilities alone.

It may know how to write the SQL query, but it still needs the real data to answer the business question.

```text
“How do I get the length of a Python list?”
    → Can draw on capabilities developed during training.

“How many new merchants signed up today?”
    → Needs supplied data or the result of an external query.
```

That is why context and memory still matter. What a model learned during training does not automatically include your latest message, a project rule you just changed, or a business event that happened a moment ago.

And even on subjects covered by its training, the model can be wrong. **Training provides capabilities, not a lifetime warranty on correctness.**

We’ve now identified what this article will trace: `trained_parameters`. Earlier articles showed how these parameters participate in computation. Next, we’ll look at how they are learned: what the model practices, where the expected answers come from, and what changes when a prediction is poor.

<a id="section-2"></a>

## 2 During Training, Who Supplies the Right Answer?

![next token training targets](../../assets/article-04/next-token-training-targets.en.png)

We now know that inference uses a model that has already been trained. “Training” sounds like a classroom: surely someone has to write the exercises and provide the answers?

> Question: What comes after “I like”?<br>Answer: “cats.”

People can certainly write examples like this. But for the **next-token prediction training** discussed here, large numbers of exercises can be constructed directly from existing text.

> **The answer is the token that actually comes next in the source text.**

### The Same Sentence, Used Differently

```text
I like cats.
```

In the earlier articles, we watched the model generate this sentence. Now we’re changing perspective: the sentence already exists in the training material, and we’ll use it to practice predicting what follows a prefix.

For this example, assume four tokens:

```python
tokens = ["I", " like", " cats", "."]

token_ids = [12, 35, 89, 7]
```

The token boundaries and IDs are illustrative. The leading spaces in `" like"` and `" cats"` are part of those example tokens.

The data-preparation program has the full sentence. For each prediction, however, we give the model only a prefix and keep the immediately following token as the target.

> It’s like covering the rest of a passage and asking a student to predict what comes next.

### One Sentence Can Supply Several Exercises

First, show only the first token. Then the first two. Then the first three:

| Exercise | Prefix the model sees | Next token in the source |
| --- | --- | --- |
| 1 | I | " like" |
| 2 | I like | " cats" |
| 3 | I like cats | "." |

The right-hand column is the **training target**, usually called `target` in code. With token IDs, the relationship is explicit:

```python
# Exercise 1
input_ids = [12]
target_id = 35

# Exercise 2
input_ids = [12, 35]
target_id = 89

# Exercise 3
input_ids = [12, 35, 89]
target_id = 7
```

> **Use the tokens that actually precede a position as input, and the token that actually occurs at that position as the target.**

### Let the Program Build the Exercises

We don’t have to write each exercise by hand. A loop can select each prefix and its next token:

```python
token_ids = [12, 35, 89, 7]

for next_position in range(1, len(token_ids)):
    # All tokens before the target position form the prefix.
    input_ids = token_ids[:next_position]

    # The token at this position is the expected next token.
    target_id = token_ids[next_position]

    # Our teaching interface returns next-token candidate scores.
    scores = model(input_ids)

    # Evaluate the prediction against the target.
    loss = compute_loss(scores, target_id)

    # We'll cover parameter updates in the next section.
```

The loop visits these three cases:

```text
next_position = 1
    input_ids = [12]
    target_id = 35

next_position = 2
    input_ids = [12, 35]
    target_id = 89

next_position = 3
    input_ids = [12, 35, 89]
    target_id = 7
```

`compute_loss()` evaluates a prediction. It takes the candidate scores and the target token and returns a loss value. So far, we have constructed exercises, made predictions, and calculated losses. **We haven’t updated any parameters yet.**

We expand the prefixes one by one to make the data relationship visible. Common training implementations can process predictions for multiple positions in a single forward pass.

### If the Model Predicts “dogs,” What Happens to the Next Exercise?

Suppose the model sees `I like` and scores `" dogs"` above `" cats"`. Does the next exercise use `I like dogs`?

**Not in the training setup shown here.** The program already has the source text, so the next exercise still comes from that text:

```text
Source text: I like cats.

Next exercise:
Input:  I like cats
Target: .
```

| Situation | Where the next prefix comes from |
| --- | --- |
| Generating an answer | Append the token just selected, then continue generating. |
| This training example | Take the actual prefix from the source text to construct the next prediction task. |

To calculate this loss, we don’t even need to sample a token first. The candidate scores can be evaluated directly against the target.

Assigning too much probability to `" dogs"` at the expense of the target can increase the loss. It does not replace `cats` with `dogs` in the training material.

### The Source Token Is Not the Only Reasonable Continuation

You might ask: “Why must it be cats? Isn’t dogs a perfectly reasonable continuation?” It is.

**“cats” is the target supplied by this particular example, not the only valid continuation in every context.** Another source sentence, `I like dogs.`, would supply a different target for the same prefix.

The model is not being given a hard-coded rule like this:

```python
if prefix == "I like":
    next_token = " cats"  # Always, with no exceptions.
```

Many examples jointly influence the parameters. The model learns patterns in what follows different contexts, and a short prefix may have many plausible continuations with different probabilities.

**Using source text to provide targets does not mean every statement in that text has been fact-checked.** Incorrect source material can also supply incorrect training targets.

### Why Nobody Has to Write an Answer for Every Position

```text
Take an existing text.
Choose a position.
Use everything before it as input.
Use the token at that position as the target.
```

This creates prediction tasks from the data itself, without a person separately labeling every position. This approach is called **self-supervised learning.**

We now have both exercises and targets. But calculating a loss does not, by itself, improve the model. The training program still has to adjust its parameters. That is the next step.

<a id="section-3"></a>

## 3 After a Bad Prediction, What Actually Changes?

![loss gradients parameter update](../../assets/article-04/loss-gradients-parameter-update.en.png)

Let’s stay with one exercise and trace a single parameter update:

```text
Source text: I like cats.

Model sees: I like
Target:     " cats"
```

We have an input, a target, and a table of candidate scores. How does the training program use them to improve the model?

### Start with the Probability Assigned to the Target

```python
# "I like"
input_ids = [12, 35]

# The next token in the source: " cats"
target_id = 89

# Score the candidates across the vocabulary.
scores = model(input_ids)

# Convert to probabilities for illustration.
probabilities = softmax(scores)
```

| Candidate token | Assigned probability |
| --- | --- |
| " dogs" | 0.50 |
| " cats" | 0.10 |
| All other candidates combined | 0.40 |

The target is `" cats"`, but the model assigns it only 10% probability. The program can already evaluate the prediction. It doesn’t have to sample a token and hope to get lucky.

> **Given this prefix, how much probability did the model assign to the token that actually followed it?**

That gives a more detailed signal than whether the target ranked first. Two predictions might both rank `cats` first, but assigning it 30% and assigning it 80% produce different losses.

### Step 1: Turn Prediction Quality into a Loss Value

```python
loss = compute_loss(scores, target_id)
```

This number is the **loss**. A common choice for next-token prediction is cross-entropy. You don’t need to memorize the name to understand its behavior here:

> **The lower the probability assigned to the target token, the larger the loss. The higher the probability, the smaller the loss.**

For a single target token, this loss is `-ln(target_probability)`, using the natural logarithm:

| Probability of " cats" | Approximate loss |
| --- | --- |
| 0.10 | 2.30 |
| 0.50 | 0.69 |
| 0.80 | 0.22 |

```python
def compute_loss(scores, target_id):
    probabilities = softmax(scores)

    # Read the probability assigned to the target token.
    target_probability = probabilities[target_id]

    # A lower target probability produces a larger loss.
    return -log(target_probability)
```

**This loss measures prediction against the training target. It does not fact-check the entire response.** The source says `cats`, so that is the target. This step is not deciding whether liking cats is more correct than liking dogs.

### Step 2: We Have a Loss—But Which Parameters Should Change?

Suppose `loss = 2.30`. That quantifies the prediction, but it doesn’t yet tell us which embedding values to adjust, how the attention weights should change, or whether a feed-forward parameter should increase or decrease.

That is the job of **backpropagation**:

```python
gradients = backward(loss)
```

Recall the chain of computation that produced the scores. For training, we extend it to the loss:

```text
Initial vectors
    ↓
Transformer layers
    ↓
Output layer
    ↓
Candidate scores
    ↓
Loss
```

Backpropagation follows these computational dependencies backward from the loss to calculate:

> **If a trainable parameter changed slightly around its current value, how would the loss change?**

The results are called **gradients**. Think of them as local information about the direction and sensitivity of the loss with respect to each trainable parameter.

Instead of just “that prediction was poor,” we now have information about which parameter changes affect the loss, and in which direction.

```text
Current parameter: w = 0.50

Under the current conditions:
Increasing w slightly would increase the loss.

To reduce the loss:
Consider decreasing w a little.
```

> This is a one-parameter illustration. A real model has many parameters, so its gradients contain many values.

### Step 3: Use the Gradients to Update the Parameters

The gradients still need to be turned into an actual update. That is the **optimizer’s** job:

```python
optimizer.step(model.parameters, gradients)
```

The optimizer uses the gradients and its update rules to adjust the trainable parameters. Here is a single parameter update using simple gradient descent:

```python
# Current parameter value
weight = 0.50

# Locally, increasing weight would increase the loss.
gradient = 0.20

# Controls the size of the update
learning_rate = 0.01

# Move in the direction opposite to the gradient.
new_weight = weight - learning_rate * gradient

# new_weight = 0.498
```

The **learning rate** controls the update size. In this example, the parameter moves from `0.50` to `0.498`.

Optimizers used in practice can also incorporate information such as previous gradients. Their rules may be more involved, but the central action is the same: use the available signal to adjust trainable parameters toward lower loss.

An update is not guaranteed to improve performance on every example. Parameters are shared across inputs, and the update size matters. Training therefore involves repeated updates across many examples, together with evaluation of overall performance.

### Put the Steps Together

```python
# Teaching example: "I like" → " cats"
input_ids = [12, 35]
target_id = 89

# 1. Forward pass: calculate next-token candidate scores.
scores = model(input_ids)

# 2. Evaluate the prediction against the target.
loss = compute_loss(scores, target_id)

# 3. Backpropagation: calculate gradients for trainable parameters.
gradients = backward(loss)

# 4. Update parameters using the optimizer's rules.
optimizer.step(model.parameters, gradients)
```

`backward()` and `optimizer.step()` are teaching interfaces that show responsibilities and data flow, rather than a specific library’s API.

| Operation | Question it answers |
| --- | --- |
| Calculate the loss | How well did the model predict the target token? |
| Backpropagate | How would small parameter changes affect the loss? |
| Optimizer update | Given those gradients, how should the parameters change in this step? |

**Backpropagation calculates gradients; the optimizer updates parameters.** Keeping those responsibilities separate is more useful than saying the model “automatically corrects itself.”

### This Time, the Changes Include Model Parameters

Article 02 emphasized that working `states` change during ordinary inference without overwriting the embedding table or other parameters. Training adds an update path:

```text
Forward computation
    ↓
Working states and candidate scores
    ↓
Loss against the training target
    ↓
Backpropagation to calculate gradients
    ↓
Optimizer updates trainable parameters
```

| Process | Working states | Model parameters |
| --- | --- | --- |
| Fixed-weight inference in this series | Change as computation proceeds through the layers | Remain unchanged |
| Training | Are also produced and transformed | Trainable parameters are updated according to the training procedure |

Training may update embeddings, attention, feed-forward networks, and the output layer. Which parameters are updated depends on the setup; some methods train only a subset.

That still does not mean doing this:

```python
embedding_table[context_ids] = states
```

**Parameter updates follow gradients and optimizer rules. They do not copy the working states back into the parameter table.** Future inputs are processed using the updated parameters.

### One Exercise Supplies One Learning Signal

One example uses `cats` as the target after `I like`; another may use `dogs`. Both can influence training.

The goal is not to eliminate `dogs` forever. It is to learn patterns in what follows different contexts across many examples.

In practice, losses from multiple prediction tasks are often combined before an update. We used the simplest sequence to make prediction, evaluation, gradient computation, and parameter updates visible.

But even a very large training set cannot contain every possible question. How can the model handle an input it has never seen before?

<a id="section-4"></a>

## 4 Why Can Learning from Examples Help with New Problems?

![generalization and limits](../../assets/article-04/generalization-and-limits.en.png)

We’ve traced one training update: predict, calculate loss, compute gradients, and update parameters. Yet training examples are finite, while possible questions are not.

Suppose the model has encountered examples like these:

```text
How do I get the length of names?          len(names)
How do I get the length of order_ids?      len(order_ids)
How do I get the length of error_messages? len(error_messages)
```

Later, we ask:

> How do I get the length of the pending_merchants list?

It may produce:

```python
len(pending_merchants)
```

Did the training data list every possible variable name in advance? It doesn’t have to. **The model can learn reusable patterns from different examples and apply them to new inputs.**

### What Changes Across Examples—and What Stays the Same?

Consider these code snippets:

```python
# Count the people in a list.
names = ["Alice", "Bob"]
count = len(names)
```

```python
# Count the elements in a list of order IDs.
order_ids = [101, 102, 103]
count = len(order_ids)
```

```python
# Count the elements in a list of error messages.
error_messages = ["timeout", "invalid input"]
count = len(error_messages)
```

The business context and variable names differ, but a relationship repeats:

```text
Need the number of elements in a list
    ↓
Use len(...)
    ↓
Put the relevant list inside the parentheses
```

A human can summarize that as: “To find how many elements a list contains, pass it to `len()`.”

Nobody has to write that sentence into a special rule slot inside the model. Predicting the code during training can instead encourage parameter configurations that capture useful relationships among these elements.

**These three snippets are an illustration, not a claim that a model starting from scratch can learn Python from three examples.** Real capabilities develop through a much broader training process.

### Different Examples Update the Same Parameters

This is the link between training and transfer. The program doesn’t create a separate little model for every example: one for `names`, another for `order_ids`, and another for `error_messages`.

The examples keep influencing the same model:

```text
Example A → Predict and calculate loss → Update parameters
                                               ↓
Example B → Predict and calculate loss → Update those parameters
                                               ↓
Example C → Predict and calculate loss → Update those parameters
                                               ↓
                                              …
```

```python
# Start with one model.
model = initialize_model()
optimizer = create_optimizer(model.parameters)

for example in training_examples:
    input_ids = example.input_ids
    target_id = example.target_id

    scores = model(input_ids)
    loss = compute_loss(scores, target_id)
    gradients = backward(loss)

    # Different examples keep updating the same model.
    optimizer.step(model.parameters, gradients)
```

Because inputs share parameters, **an adjustment made for one example may also change the result for another.** Computations that help across many examples can be reinforced by the training process.

Sharing also creates interference: an update can help some examples and hurt others. More examples or more updates do not automatically mean better performance.

### What Happens When the Variable Name Is New?

Assume the exact request about `pending_merchants` never appeared in the training data. The current input still provides several useful facts:

```text
Object: pending_merchants
Type: a list
Requested operation: get its length
```

These go through the familiar pipeline: text → token IDs → context-dependent states → next-token scores → generated answer.

If the relevant capability has developed during training, the model can combine it with this request to produce `len(pending_merchants)`.

| Source | Contribution in this example |
| --- | --- |
| Training | How to use len() for list length and construct the code |
| Current context | The particular list is named pending_merchants |

The name `pending_merchants` is right there in the input. The model does not need to have memorized it as a business fact beforehand.

### This Ability Has a Name: Generalization

In machine learning, applying learned patterns to previously unseen examples is called **generalization**.

```text
Seen during training:
Get the length of names
Get the length of order_ids
Get the length of error_messages

New request:
Get the length of pending_merchants

Potentially reusable capability:
Construct len(...) for the object specified by the task
```

The model doesn’t need to have seen every complete question to be able to answer. Inputs can share useful structure, and learned capabilities can be combined in new contexts.

### A Similar-Looking Request Can Require a Different Operation

```text
Request A:
Count all elements in pending_merchants.

Request B:
Count the distinct merchant IDs in pending_merchants.
```

If the list can contain repeated IDs, these are different tasks:

```python
pending_merchants = [101, 101, 102]
```

For Request A:

```python
len(pending_merchants)
# 3
```

For Request B, with these integer IDs:

```python
len(set(pending_merchants))
# 2
```

A model relying on a superficial association—“list” plus “how many” means `len(...)`—might return the same expression for both requests. One answer would be right and the other wrong.

Handling a new variable name demonstrates some transfer. It does not establish that the model can distinguish every related task correctly.

A model may learn reusable patterns, memorize specific passages, rely on surface associations, or apply a useful pattern in the wrong setting. These behaviors can coexist.

### New Problems Can Combine Familiar Capabilities

Training can produce more than memorized fragments. Many examples jointly influence the parameters and can build reusable capabilities. Those capabilities interact with the current context when the model processes a new request.

But if knowledge and capabilities are reflected in the parameters, does that mean there is an encyclopedia stored inside them? Let’s examine that picture more carefully.

<a id="section-5"></a>

## 5 Is There an Encyclopedia Hidden in the Parameters?

![parameters vs records and sources](../../assets/article-04/parameters-vs-records-and-sources.en.png)

“Training changes the parameters so the model develops knowledge and capabilities” can suggest an appealing picture: a giant encyclopedia inside the model. A question arrives, the model turns to the right page, and it copies the answer.

```text
Entry: Python list length
Answer: Use len()
```

That picture can mislead us about what the model can do. Let’s compare three ways of obtaining a similar answer.

### Approach 1: Look Up a Database Record

Suppose we maintain a knowledge table:

| key | answer |
| --- | --- |
| python.list.length | Use len(my_list) to get the length of a list. |
| python.list.append | Use my_list.append(item) to add an element. |

Once the program knows the key, it can retrieve the record:

```python
record = database.get(
    key="python.list.length",
)

answer = record["answer"]
```

```text
Explicit lookup key
    ↓
Locate the record
    ↓
Read its stored answer
```

The result is whatever the record stores. Mapping a natural-language question to that key is a separate feature we would have to implement.

If the record is wrong, we can locate and edit it directly:

```python
database.update(
    key="python.list.length",
    answer="Use len(my_list) to get the length of a list.",
)
```

Here, knowledge is stored as distinct records. We can inspect and modify them, and attach sources and update timestamps.

### Approach 2: Preserve the Original Document

Another approach is to keep the source text:

```text
python-guide.md

…
Use len() to get the number of elements in a list.
For example: len(my_list).
…
```

The program reads the file and locates a relevant passage:

```python
document = read_file("python-guide.md")

passage = find_relevant_passage(
    document,
    query="How do I get the length of a list?",
)

answer = passage.text
```

The answer now comes from an actual document. We can also record where it came from:

```python
source = {
    "file": "python-guide.md",
    "section": "Basic list operations",
    "text": passage.text,
}
```

```text
Preserve the source text
    ↓
Locate the relevant passage
    ↓
Read or quote the original
```

If the original file has been retained, we can return to it and check the surrounding context. Retrieval can still select the wrong passage, but the source exists independently and can be inspected.

### Approach 3: Generate an Answer with a Trained Model

Now suppose we query neither a database nor a document collection. We simply call the trained model:

```python
messages = [
    {
        "role": "user",
        "content": "How do I get the length of a list in Python?",
    }
]

prompt = format_chat(messages)
context_ids = tokenizer.encode(prompt)

scores = model(context_ids)
```

The application selects a token, appends it, and continues generating. The answer may again be `len(my_list)`.

But this program has not executed either of these operations:

```python
record = database.get("python.list.length")

passage = read_section("python-guide.md")
```

The answer was generated through numerical computation involving the model’s parameters. **A similar-looking answer does not mean the model just retrieved a knowledge record or opened a source document.**

### What Does “Knowledge in the Parameters” Actually Mean?

Recall how those parameters participate in computation:

```text
Token IDs
    ↓
Look up initial embedding vectors
    ↓
Run attention and feed-forward computations across layers
    ↓
Take the state at the final position
    ↓
Use the output layer to score next-token candidates
```

Training adjusts trainable parameters using losses and gradients. Those adjustments change how the model processes future inputs.

So, when we say the model has “learned how to use `len()`,” a useful interpretation is:

> Its trained parameters enable it to generate content consistent with that usage when given a relevant context.

```text
Ask for a list’s length
    → Generate len(my_list)

Ask what len(items) does
    → Explain that it returns the number of elements

Ask it to complete some code
    → Use len(...) in an appropriate place
```

Those behaviors do not require an inspectable record like:

```python
model.knowledge["list length"] = "len()"
```

Knowledge and capabilities are reflected in many parameters and the computations they jointly implement. A parameter can participate in many tasks; a piece of knowledge can depend on many parameters working together.

### The Embedding Table Is Not That Encyclopedia Either

We did perform a table lookup in Article 02:

```python
vector = embedding_table[token_id]
```

But that lookup returns a token’s initial vector—a set of numbers for further computation. It is not a lookup from a question ID to a complete answer.

Even if a token corresponds to `len`, its embedding alone is not a Python manual. The model still needs the current context and the subsequent layers of computation to produce candidate scores.

An embedding lookup should therefore not be confused with retrieving an answer from a knowledge base.

### Being Able to Generate It Does Not Mean It Was Verified

Training can give a model the ability to explain concepts, organize code, and handle new questions. But a response generated from parameters does not establish that the model has checked a source.

> According to Chapter 3 of the documentation…

That sentence can itself be generated. Whether the document was actually read needs separate verification.

> **Parameters can support knowledgeable answers, but they do not automatically replace verifiable records and source material.**

We can now distinguish learned knowledge from an encyclopedia database. One question remains: how does a model trained to predict text become an assistant that answers questions and follows instructions?

<a id="section-6"></a>

## 6 How Does Next-Token Prediction Become Question Answering?

![pretraining posttraining inference](../../assets/article-04/pretraining-posttraining-inference.en.png)

So far, our training examples have looked like this:

```text
Prefix: I like
Target: " cats"
```

The model predicts the next token, and training adjusts its parameters against the target. Yet in an AI product we can ask for much more:

```text
Explain this code.
Summarize it in three points.
Give the conclusion first, then an example.
Return only JSON, with no other text.
```

The model often organizes its response accordingly. How does practicing text continuation turn into assistant behavior? Start with two broad stages of training.

### Build Capabilities, Then Further Shape Assistant Behavior

```text
Pretraining
Learn language, knowledge, and patterns from extensive data
    ↓
Post-training
Further shape behaviors such as answering questions
and following instructions
    ↓
A model ready for use
```

Pretraining and post-training are stages in the training process. Both can change later behavior by adjusting parameters.

Pretraining exposes the model to a broad range of text and code, helping build foundational capabilities. But those materials are not all helpful exchanges between a user and an assistant. They may include news, fiction, code files, tutorials, forum discussions, and questions and answers.

A model that can predict language may continue a writing style, imitate dialogue, or produce related content without consistently responding as the assistant we want.

One important purpose of post-training is to shape that behavior further: when the input contains a user request, make helpful responses that follow the task more likely.

### Show It What a Suitable Response Looks Like

One intuitive approach is to provide request-and-demonstration pairs:

```python
example = {
    "user": (
        "Explain len(items) and give an example."
    ),
    "assistant": (
        "len(items) returns the length of items. "
        "For example, if items = [10, 20, 30], "
        "len(items) returns 3."
    ),
}
```

The sample demonstrates both what the user wants—an explanation and an example—and how the response should be organized: explain the operation, then illustrate it.

The model is learning more than the behavior of `len()`. It is also learning what kind of continuation fits this request.

Change the request, and the demonstration should change too:

```python
example = {
    "user": (
        "Explain len(items) in one sentence."
    ),
    "assistant": (
        "len(items) returns the length of items."
    ),
}
```

There is no extended example here because the user asked for one sentence. Across many samples, the model can learn that different requirements call for different response formats.

Continuing training with demonstrated responses is commonly called **supervised fine-tuning (SFT)**. “Supervised” means that the training examples provide the desired output.

### Beyond Demonstrations: Compare Which Answer Is Better

A demonstration says, “Here is a response worth learning from.” But many requests have no single correct answer. Responses can differ in accuracy, completeness, brevity, and adherence to instructions.

For the request “Explain `len(items)` in one sentence,” consider:

```text
Answer A:
len(items) returns the length of items.

Answer B:
Python is a versatile programming language.
Before introducing len(), let’s start with variables…
```

We can supply a preference:

```python
feedback = {
    "request": "Explain len(items) in one sentence.",
    "preferred": "Answer A",
    "less_preferred": "Answer B",
    "reason": "A answers directly and follows the one-sentence requirement.",
}
```

Further training can use this comparison to make preferred kinds of responses more likely.

Methods use feedback differently. Some optimize directly from preference pairs; others first train a model to score responses, then use that scoring signal in further training.

For some tasks, executable checks can also provide feedback—for example, whether code passes tests or output meets a required format.

**Post-training is not limited to people writing standard answers.** It can also use response comparisons, evaluation results, and reward signals.

<a id="section-7"></a>

## 7 Connect Training to Inference: How Learned Knowledge Shapes an Answer

![training to inference full flow](../../assets/article-04/training-to-inference-full-flow.published.en.png)

We can now trace the main steps of training:

```text
Construct prediction tasks from data
    ↓
Score candidate tokens
    ↓
Calculate loss against the target
    ↓
Backpropagate to calculate gradients
    ↓
Update parameters with the optimizer
```

Different data and learning signals can shape knowledge, capabilities, and response behavior. Let’s connect those steps to the familiar `model()` and see how the result of training affects a later answer.

### Stage 1: Let Training Data Change the Parameters

Return to `I like cats.`, with the same illustrative IDs:

```python
token_ids = [12, 35, 89, 7]
```

```text
[12]         → 35
[12, 35]     → 89
[12, 35, 89] → 7
```

Now combine task preparation, prediction, loss calculation, and updates:

```python
# Teaching example: initialize a model for training from scratch.
model = initialize_model()
optimizer = create_optimizer(model.parameters)

for text in training_texts:
    token_ids = tokenizer.encode(text)

    # Build next-token prediction tasks from the source text.
    for next_position in range(1, len(token_ids)):
        # The prefix that actually appears in the source
        input_ids = token_ids[:next_position]

        # The token that immediately follows it
        target_id = token_ids[next_position]

        # 1. Calculate candidate scores from the prefix.
        scores = model(input_ids)

        # 2. Evaluate the prediction against the target.
        loss = compute_loss(scores, target_id)

        # 3. Calculate gradients for trainable parameters.
        gradients = backward(loss)

        # 4. Update the parameters using the optimizer's rules.
        optimizer.step(
            model.parameters,
            gradients,
        )
```

```text
Training text
    ↓
token_ids
    ↓
input_ids + target_id
    ↓
scores
    ↓
loss
    ↓
gradients
    ↓
Updated model parameters
```

After an update, the next exercise uses the adjusted model. Different materials keep influencing the same parameters, gradually changing how subsequent inputs are processed.

This is a teaching loop, not a complete training implementation. Production training also involves data preparation, batching, evaluation, and potentially several forms of post-training. Our `model()` still returns next-token scores for the last input position; real training commonly computes losses for multiple positions together.

### Post-Training Builds on the Existing Model

As we saw in the previous section, demonstrations, preferences, and rewards can supply further learning signals:

```text
Pretrained model
    ↓
Further training using demonstrations,
preferences, or rewards
    ↓
Model used to serve requests
```

### Saved Parameters Connect Training to Use

Once training is complete, the resulting parameters are saved:

```python
save_parameters(
    model.parameters,
    path="trained_weights",
)
```

These are numerical values: the embedding table, attention and feed-forward parameters, output-layer parameters, and so on.

Loading them correctly also requires the matching model configuration, tokenizer, and relevant input-format conventions:

```text
Model configuration: how to construct the network
Model weights: the parameter values used by the network
Tokenizer and related configuration: how text maps to token IDs
```

Here, `load_model()` is a teaching wrapper that constructs the network from its configuration and loads the trained weights:

```python
model = load_model(
    config=model_config,
    weights="trained_weights",
)
```

We are now back at the ready-to-use `model()` from the earlier articles.

### Stage 2: Give the Trained Model a New Request

> How do I get the length of the pending_merchants list?

The application first prepares the context:

```python
new_message = {
    "role": "user",
    "content": (
        "How do I get the length of the pending_merchants list?"
    ),
}

# From Article 03: read, select, and assemble applicable context.
messages = prepare_context(new_message)

# From Article 01: format the conversation and encode it as token IDs.
prompt = format_chat(messages)
prompt_ids = tokenizer.encode(prompt)
```

`prepare_context()` prepares material on the application side. It may include relevant conversation history, summaries, memories, or project rules.

Then the application uses the trained model to generate the response:

```python
answer_ids = []

for _ in range(max_new_tokens):
    # Original input plus the answer prefix generated so far
    context_ids = prompt_ids + answer_ids

    # Calculate candidate scores using the trained parameters.
    scores = model(context_ids)

    probabilities = softmax(scores)
    next_token_id = select_token(probabilities)

    if next_token_id == end_token_id:
        break

    answer_ids.append(next_token_id)

answer = tokenizer.decode(answer_ids)
```

The result might be:

```python
len(pending_merchants)
```

Three things contribute to that result:

- **Trained parameters** shape how the model handles tasks such as getting a list’s length.
- **The current context** supplies the request and the variable name `pending_merchants`.
- **The generated answer prefix** influences what comes next as generation continues.

Together, they determine the computations that produce each set of next-token scores.

### What Is the Key Difference Between Training and Use?

Both processes contain a forward pass:

```python
scores = model(input_ids)
```

What happens afterward differs:

| Step | Training in this example | Fixed-weight generation |
| --- | --- | --- |
| Where the prefix comes from | The actual prefix in a training sample | Current context and the generated answer prefix |
| Is a target token supplied? | Yes, to calculate the loss | No reference next token is supplied during generation |
| What follows the scores? | Calculate loss and gradients, then update parameters | Select a token, append it, and continue |
| Are parameters updated? | Trainable parameters are updated | No parameter updates occur in this loop |

In particular, the generation loop does not include:

```python
loss = compute_loss(...)
gradients = backward(loss)
optimizer.step(...)
```

### Return to the Question We Started With

You never taught the model Python in this conversation. Why might it still know how to use `len()`? Because it was trained before this conversation began.

Training uses examples and learning signals to change parameters, developing knowledge and capabilities. During inference, those parameters interact with the current input to generate a response.

This does not imply that an exact, searchable encyclopedia lives inside the model, or that its knowledge is always accurate and current.

For up-to-date business data, reliable attribution, and exact quotations, the application still needs to provide verifiable material. Whether the model uses that material correctly also needs checking.

We can now connect the first four articles:

```text
Article 01: How is a response generated token by token?

Article 02: How does model() turn context into candidate scores?

Article 03: How does the application choose the context to provide?

Article 04: How are the parameters used in those computations learned?
```

The once-mysterious `model()` now has both a backstory and a concrete path from input to output.

### Next: Put Task Instructions and Conversation Roles Back into the Input

One piece remains. When the input contains the same phrase, “我喜欢猫” (“I like cats”), why might the model translate it, repeat it, or continue a conversation about cats?

```text
Translate “我喜欢猫” into English.

Repeat exactly: 我喜欢猫

I like cats. How about you?
```

This article explained how training shapes assistant behavior. In the next article, we’ll return to a particular request and examine how task instructions and roles such as user and assistant are formatted into the input and influence generation.

**The final chapter of Part I: How Does AI Know Whether to Answer, Translate, or Continue?**

---

**English** | [简体中文](README.zh-CN.md) · [Series home](../../README.md) · [Part I](../README.md)

**Previous:** [When AI Says “I’ll Remember,” Where Does That Memory Go?](../03-memory-and-context/README.md)

**Next:** [Answer, Translate, or Continue: How Does an LLM Know What to Do?](../05-answer-translate-or-continue/README.md)
