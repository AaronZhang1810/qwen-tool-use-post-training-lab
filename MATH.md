# Mathematical Specification

This note maps one ToolACE assistant turn to the exact causal-language-model objective used by `run_tool_sft.py`. It distinguishes the fixed prompt and reference answer from the model parameters that are actually updated.

## 1. One observation

Let conversation (c) contain a system message, user messages, optional earlier assistant messages, optional tool results, and one assistant turn selected as a training target. The corresponding observation is

$$
O_i=(P_i,Y_i),
$$

where (P_i) is every message available before the selected assistant turn after Qwen's chat template is applied, and (Y_i) is that turn's fixed reference assistant response. The training algorithm changes neither (P_i) nor (Y_i); it changes the model parameters so that (p_\theta(Y_i\mid P_i)) increases.

Complete conversation content is hashed before splitting. All targets from the same conversation are assigned to the same side, so earlier or later turns from one conversation cannot cross the training/evaluation boundary. Tool-result turns are represented in this experiment as user text prefixed by `[TOOL RESULT]`.

The checked reference configuration selects 256 training targets from 240 conversations and 64 held-out development targets from 56 different conversations. Each partition is balanced equally between strict tool calls and ordinary or clarification responses, and the conversation overlap is zero. This forced 50/50 balance is a diagnostic design choice rather than an estimate of deployment prevalence.

## 2. Prompt and target tokenization

Let the tokenizer map the templated prompt to

$$
P_i=(p_{i,1},\ldots,p_{i,M_i})
$$

and the reference assistant response plus end-of-message token to

$$
Y_i=(y_{i,1},\ldots,y_{i,T_i}).
$$

The sequence passed to Qwen is the concatenation

$$
X_i=P_i\mathbin{\|}Y_i.
$$

Its label sequence is

$$
L_i=(\underbrace{-100,\ldots,-100}_{M_i\text{ prompt positions}},y_{i,1},\ldots,y_{i,T_i}).
$$

PyTorch's causal-language-model loss treats `-100` as an ignored label. Prompt tokens therefore condition every target prediction but do not contribute direct loss terms. Padding positions, if present, also receive label `-100` and attention-mask value zero.

## 3. Concrete prompt-to-loss example

The following is a pedagogical ToolACE-style observation, not a copied ToolACE row. The token IDs below were produced by the pinned Qwen tokenizer revision used by this repository.

```text
System:
You may call this tool:
get_weather(city: string, date: string)

User:
What will the weather be in Boston tomorrow?

Assistant target:
[get_weather(city="Boston", date="tomorrow")]
```

After `tokenizer.apply_chat_template(..., add_generation_prompt=True)`, the prompt has (M_i=38) tokens:

```text
P_i = [151644, 8948, 198, 2610, 1231, 1618, 419, 5392, 510,
       455, 69364, 43502, 25, 914, 11, 2400, 25, 914, 8,
       151645, 198, 151644, 872, 198, 3838, 686, 279, 9104,
       387, 304, 10196, 16577, 30, 151645, 198, 151644, 77091, 198]
```

The final prompt tokens decode to the user question followed by Qwen's assistant-generation marker:

| Token ID | Decoded piece |
|---:|---|
| 3838 | `What` |
| 686 | ` will` |
| 279 | ` the` |
| 9104 | ` weather` |
| 387 | ` be` |
| 304 | ` in` |
| 10196 | ` Boston` |
| 16577 | ` tomorrow` |
| 30 | `?` |
| 151645 | `<\|im_end\|>` |
| 151644 | `<\|im_start\|>` |
| 77091 | `assistant` |

The target has (T_i=13) tokens, including the end-of-message token:

| (t) | (y_{i,t}) | Decoded piece |
|---:|---:|---|
| 1 | 58 | `[` |
| 2 | 455 | `get` |
| 3 | 69364 | `_weather` |
| 4 | 43502 | `(city` |
| 5 | 428 | `="` |
| 6 | 64332 | `Boston` |
| 7 | 497 | `",` |
| 8 | 2400 | ` date` |
| 9 | 428 | `="` |
| 10 | 37401 | `tom` |
| 11 | 7768 | `orrow` |
| 12 | 30917 | `")]` |
| 13 | 151645 | `<\|im_end\|>` |

Thus

```text
Y_i = [58, 455, 69364, 43502, 428, 64332, 497,
       2400, 428, 37401, 7768, 30917, 151645]

X_i = P_i || Y_i

L_i = [-100 repeated 38 times,
       58, 455, 69364, 43502, 428, 64332, 497,
       2400, 428, 37401, 7768, 30917, 151645]
```

At the last prompt position, the model should predict token 58, `[`. Given the prompt and `[`, it should next predict token 455, `get`. Given the prompt and `[get`, it should predict token 69364, `_weather`, and so on until `<|im_end|>`.

## 4. Causal supervised-fine-tuning objective

For target position (t), Qwen produces vocabulary logits (z_{i,t,v}). Softmax gives

$$
p_\theta(v\mid P_i,y_{i,<t})=
\frac{\exp z_{i,t,v}}{\sum_{v'=1}^{V}\exp z_{i,t,v'}}.
$$

The token loss is

$$
\ell_{i,t}=-\log p_\theta(y_{i,t}\mid P_i,y_{i,<t}).
$$

For example, if the correct first token `[` receives probability (0.70), then

$$
\ell_{i,1}=-\log(0.70)\approx0.357.
$$

If the next correct token `get` receives probability (0.40), its contribution is

$$
\ell_{i,2}=-\log(0.40)\approx0.916.
$$

The observation-level mean negative log-likelihood is

$$
\mathcal L_i=-\frac{1}{T_i}\sum_{t=1}^{T_i}\log p_\theta(y_{i,t}\mid P_i,y_{i,<t}).
$$

This is teacher forcing: when predicting (y_{i,t}), the model receives the correct preceding target tokens (y_{i,<t}), while the causal mask prevents access to (y_{i,t}) and future tokens. Hugging Face performs the one-position causal shift internally.

With the default batch size of one, each microbatch loss is exactly the mean over one observation's unmasked target tokens. Four microbatch losses are divided by the actual accumulation-group size and backpropagated before an optimizer update, so the default update uses the mean gradient of four observation losses. With 256 training observations and one epoch, this produces 256 microbatches and 64 optimizer updates. A larger `--batch-size` first averages all unmasked target tokens within each microbatch.

## 5. LoRA parameterization

The pretrained Qwen parameters remain frozen. For each attention projection (W\in\{W_Q,W_K,W_V,W_O\}), LoRA introduces trainable low-rank matrices

$$
A\in\mathbb R^{r\times d_{\mathrm{in}}},\qquad
B\in\mathbb R^{d_{\mathrm{out}}\times r}
$$

and uses

$$
W'=W+\frac{\alpha}{r}BA.
$$

Here (r=8), (alpha=16), and therefore (alpha/r=2). For a query projection in this checkpoint,

$$
A_Q\in\mathbb R^{8\times896},\qquad
B_Q\in\mathbb R^{896\times8},\qquad
B_QA_Q\in\mathbb R^{896\times896}.
$$

Because Qwen2.5-0.5B uses grouped-query attention, one key projection has

$$
A_K\in\mathbb R^{8\times896},\qquad
B_K\in\mathbb R^{128\times8},\qquad
B_KA_K\in\mathbb R^{128\times896}.
$$

The corresponding value projection has the same low-rank shapes as the key projection, while the output projection uses an (896\times896) update. Across 24 transformer layers and four projections, the adapter stores (24\times4\times2=192) learned tensors and trains 1,081,344 of 495,114,112 total parameters, approximately (0.218\%\).

The optimized problem is

$$
\min_{\{A_\ell,B_\ell\}}
\frac{1}{N}\sum_{i=1}^{N}\mathcal L_i,
$$

with the frozen base parameters supplying the rest of (p_\theta). AdamW applies a separate decoupled weight-decay update to the LoRA parameters; that penalty is not included in the model-reported cross-entropy value. The saved `adapter_model.safetensors` contains the (A) and (B) tensors, not a second copy of the base checkpoint and not permanently merged (W') matrices.

## 6. Evaluation estimands

Greedy generation is run before and after SFT on the same held-out prompts. For a reference call (Y_i) and generated text \(\widehat Y_i\), the script reports:

- call/no-call accuracy: whether the strict parser's call decision matches the selected target class;
- tool-call precision and recall under that same strict parser;
- tool-name exact accuracy on call targets;
- whitespace-normalized exact call accuracy on call targets;
- exact assistant-text accuracy across both calls and non-calls;
- non-call accuracy on ordinary or clarification targets;
- generation-budget diagnostics.

These metrics test serialization behavior, not whether arguments are semantically equivalent, conform to a runtime schema, execute successfully, or lead to a correct final answer. Under the implementation, a prediction counts as a call only when it passes the strict ToolACE-style parser, so “valid call syntax on call targets” is numerically the same event as strict-parser call recall.

## 7. What this objective does and does not learn

The SFT objective can increase the probability of selecting a call, choosing a tool name, copying argument values, serializing the expected syntax, producing a clarification, and stopping correctly. It supplies no direct reward for real execution, argument semantics beyond matching the reference tokens, recovery after an API failure, multi-step planning, safety authorization, or user satisfaction. Those behaviors require additional data, runtime engineering, and independent evaluation rather than a different interpretation of this token-level loss.
