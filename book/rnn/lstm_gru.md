# Long Short-Term Memory and Gated Recurrent Units

In the [previous lecture](rnn.md), an RNN read one week of hourly water demand to forecast the next hour. The first of these 168 values is a useful clue, because it was measured at the same hour and on the same day of the week as the hour we want to predict. It is also the value the network read longest ago. By the end of the sequence, the hidden state has been updated another 167 times. Can the network still learn that this first value matters?

For a simple RNN, this is very difficult. In this lecture, we first look at how RNNs are trained and why the training signal from the distant past tends to get lost. We then introduce **Long Short-Term Memory** (LSTM) networks, which add a second state and use **gates** to control what the network remembers. Finally, we look at the **Gated Recurrent Unit** (GRU), a simpler design based on the same idea. LSTM and GRU layers can replace the simple recurrent layer in all the designs we have seen, including encoder-decoder, bidirectional and deep RNNs.

**Resources**

- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning* (MIT Press, 2016), sections 10.7 and 10.10. You do not need the parts highlighted in <span style="color:red">**red**</span> in [this version of the chapter](https://surfdrive.surf.nl/files/index.php/s/SjyZ8qZk121D9Jx). [Book website](https://www.deeplearningbook.org/)

## Backpropagation Through Time

We train an RNN like any other network: we compare its output with a target, compute the gradient of the loss and use it to update the weights. The difference is that an RNN uses the same hidden layer many times. We therefore unfold the network in time, as in {numref}`bptt_single_output`, and treat each time step as one layer of a deep network. The gradient starts at the loss and flows back through the hidden states, from the last time step to the first. This is called **backpropagation through time** (BPTT).

```{figure} ../figures/single_output_rnn.svg
:name: bptt_single_output
:alt: An RNN with a loop is unfolded into three time steps. The inputs update the hidden state at each step, but only the final step produces an output, which a loss compares with a target.
:height: 350px
:align: center

An RNN with a single output, unfolded in time. The inputs are processed from top to bottom. During training, the gradient flows in the opposite direction, from the loss back to the first hidden state. The final time step is labelled $t+1$ in this diagram and $T$ in the text.
```

Consider an RNN that reads a sequence of $T$ time steps and then produces its output. Recall how it computes its hidden state and its output:

```{math}
:label: lstm_simple_rnn
\begin{aligned}
\mathbf{h}^{(t)} &= f(\mathbf{U} \mathbf{x}^{(t)} + \mathbf{W} \mathbf{h}^{(t-1)} + \mathbf{b}_h),\\
\mathbf{o}^{(T)} &= g(\mathbf{V} \mathbf{h}^{(T)} + \mathbf{b}_o).
\end{aligned}
```

The loss $L$ compares $\mathbf{o}^{(T)}$ with the target $\mathbf{y}^{(T)}$. Suppose we want to update the weights $\mathbf{W}$. The network used them at every time step, so each step has contributed to the loss. The gradient adds up these contributions:

```{math}
:label: bptt_gradient
\frac{\partial L}{\partial \mathbf{W}} = \frac{\partial L}{\partial \mathbf{o}^{(T)}} \frac{\partial \mathbf{o}^{(T)}}{\partial \mathbf{h}^{(T)}} \sum_{t=1}^{T} \left( \prod_{j=t+1}^{T} \frac{\partial \mathbf{h}^{(j)}}{\partial \mathbf{h}^{(j-1)}} \right) \frac{\partial \mathbf{h}^{(t)}}{\partial \mathbf{W}}.
```

The two factors before the sum bring the gradient from the loss to the last hidden state. Each term of the sum is then the contribution of one time step $t$. Its product carries the gradient from the last hidden state back to step $t$, with one factor for every step in between. The last factor measures the effect of $\mathbf{W}$ in the update at step $t$ alone, with the previous state $\mathbf{h}^{(t-1)}$ held constant.

```{admonition} Where does this equation come from?
:class: dropdown tip

You do not need to derive this equation, but the steps show where the sum and the product come from. The chain rule first takes us from the loss to the last hidden state:

$$
\frac{\partial L}{\partial \mathbf{W}} = \frac{\partial L}{\partial \mathbf{o}^{(T)}} \frac{\partial \mathbf{o}^{(T)}}{\partial \mathbf{h}^{(T)}} \frac{\mathrm{d} \mathbf{h}^{(T)}}{\mathrm{d} \mathbf{W}}.
$$

We write $\mathrm{d}$ for the total effect of $\mathbf{W}$ on a hidden state, and $\partial$ for its effect in a single update. The total effect on $\mathbf{h}^{(T)}$ has two parts. The weights appear directly in the last update, and they were also used to compute the previous state $\mathbf{h}^{(T-1)}$:

$$
\frac{\mathrm{d} \mathbf{h}^{(T)}}{\mathrm{d} \mathbf{W}} = \frac{\partial \mathbf{h}^{(T)}}{\partial \mathbf{W}} + \frac{\partial \mathbf{h}^{(T)}}{\partial \mathbf{h}^{(T-1)}} \frac{\mathrm{d} \mathbf{h}^{(T-1)}}{\mathrm{d} \mathbf{W}}.
$$

The total effect on $\mathbf{h}^{(T-1)}$ on the right can be split in the same way, and so on until we reach the first time step. Let us do this for a sequence with $T=3$:

$$
\begin{aligned}
\frac{\mathrm{d} \mathbf{h}^{(3)}}{\mathrm{d} \mathbf{W}} &= \frac{\partial \mathbf{h}^{(3)}}{\partial \mathbf{W}} + \frac{\partial \mathbf{h}^{(3)}}{\partial \mathbf{h}^{(2)}} \frac{\mathrm{d} \mathbf{h}^{(2)}}{\mathrm{d} \mathbf{W}},\\
\frac{\mathrm{d} \mathbf{h}^{(2)}}{\mathrm{d} \mathbf{W}} &= \frac{\partial \mathbf{h}^{(2)}}{\partial \mathbf{W}} + \frac{\partial \mathbf{h}^{(2)}}{\partial \mathbf{h}^{(1)}} \frac{\mathrm{d} \mathbf{h}^{(1)}}{\mathrm{d} \mathbf{W}},\\
\frac{\mathrm{d} \mathbf{h}^{(1)}}{\mathrm{d} \mathbf{W}} &= \frac{\partial \mathbf{h}^{(1)}}{\partial \mathbf{W}}.
\end{aligned}
$$

The last line has a single term because the initial state $\mathbf{h}^{(0)}$ is fixed and does not depend on $\mathbf{W}$. We now substitute the third line into the second, and the result into the first:

$$
\frac{\mathrm{d} \mathbf{h}^{(3)}}{\mathrm{d} \mathbf{W}} =
\underbrace{\frac{\partial \mathbf{h}^{(3)}}{\partial \mathbf{W}}}_{t=3}
+ \underbrace{\frac{\partial \mathbf{h}^{(3)}}{\partial \mathbf{h}^{(2)}} \frac{\partial \mathbf{h}^{(2)}}{\partial \mathbf{W}}}_{t=2}
+ \underbrace{\frac{\partial \mathbf{h}^{(3)}}{\partial \mathbf{h}^{(2)}} \frac{\partial \mathbf{h}^{(2)}}{\partial \mathbf{h}^{(1)}} \frac{\partial \mathbf{h}^{(1)}}{\partial \mathbf{W}}}_{t=1}.
$$

There is one term for each time step. The further back the step, the more factors $\partial \mathbf{h}^{(j)} / \partial \mathbf{h}^{(j-1)}$ we need to reach the last hidden state. For a sequence of any length $T$, we can write this as

$$
\frac{\mathrm{d} \mathbf{h}^{(T)}}{\mathrm{d} \mathbf{W}} = \sum_{t=1}^{T} \left( \prod_{j=t+1}^{T} \frac{\partial \mathbf{h}^{(j)}}{\partial \mathbf{h}^{(j-1)}} \right) \frac{\partial \mathbf{h}^{(t)}}{\partial \mathbf{W}}.
$$

For $t=T$ there are no steps in between, so the product has no factors and equals 1 (the identity matrix). Substituting this result in the first equation gives {eq}`bptt_gradient`.
```

## Vanishing and Exploding Gradients

The product in {eq}`bptt_gradient` is what makes long sequences difficult. To see why, consider an RNN whose hidden layer has a single recurrent weight $\omega$. For simplicity, we also assume that $f$ is linear:

```{math}
:label: single_weight_rnn
\begin{aligned}
h^{(t)} &= f(\omega \cdot h^{(t-1)} + U \cdot x^{(t)} + b)\\
&= \omega \cdot h^{(t-1)} + U \cdot x^{(t)} + b,\\
\frac{\partial h^{(t)}}{\partial h^{(t-1)}} &= \omega.
\end{aligned}
```

Every step back in time multiplies the gradient by this same weight. As the number of steps grows, there are two possible outcomes:

```{math}
:label: gradient_limits
\begin{aligned}
\lim_{t \rightarrow \infty} |\omega|^{t} &= \infty \text{ if } |\omega| > 1,\\
\lim_{t \rightarrow \infty} |\omega|^{t} &= 0 \text{ if } |\omega| < 1.
\end{aligned}
```

The effect is already strong after 100 steps, even for weights close to 1:

- With a weight of 1.1, we get $1.1^{100} \approx 1.4 \times 10^{4}$. The gradient **explodes**. The weight updates become very large and training becomes unstable.
- With a weight of 0.9, we get $0.9^{100} \approx 2.7 \times 10^{-5}$. The gradient **vanishes**. The distant past has almost no influence on the weight updates, so the network does not learn from it.

We can now answer the question about water demand. With a weight of 0.9, the gradient that reaches the first hour of the week is multiplied by $0.9^{167} \approx 2 \times 10^{-8}$. The network receives almost no signal that this value matters.

The same happens in a network with many hidden units, where the gradient is multiplied at every step by the matrix $\mathbf{W}$ and by the derivative of the activation function. {numref}`rnn_gradient_flow` shows a gradient that vanishes as it travels back in time.

```{figure} ../figures/rnn_gradient_flow.svg
:name: rnn_gradient_flow
:alt: Three time steps of a simple RNN, each with a box for the weights and the tanh activation. The gradient arrow starts at the loss on the right and points back in time. It becomes thinner every time it passes a box.
:width: 100%
:align: center

Gradient flow in a simple RNN. The only way back in time leads through the weights and the tanh activation of every step. Here, each multiplication makes the gradient smaller, as shown by the thinner arrows.
```

## Gated RNNs

A simple RNN computes a completely new hidden state at every time step. Whatever it remembers has to pass through the weights and the activation function each time. **Gated RNNs** treat their memory differently, in two ways:

- **Additive updates.** The network keeps its previous memory and adds new information to it.
- **Gates.** At each step, the network decides how much of the old memory to keep and how much new information to add. It learns how to make this decision during training.

The two most common gated RNNs are the LSTM and the GRU.

## Long Short-Term Memory (LSTM)

LSTM networks were introduced by {cite:t}`lstm-hochreiter1997lstm` to learn dependencies over long sequences. Besides the hidden state $\mathbf{h}^{(t)}$, an LSTM layer has a second state called the **cell state** $\mathbf{s}^{(t)}$, which serves as its long-term memory.

The cell state runs along the whole sequence, and each time step makes only small changes to it. {numref}`lstm_gradient_flow` shows why this helps. The cell state works like a highway: the gradient can travel back in time without passing through learnable weights at every step.

```{figure} ../figures/lstm_gradient_flow.svg
:name: lstm_gradient_flow
:alt: Three time steps of an LSTM. The gradient arrow starts at the loss, moves up to the cell state in the last step and then runs straight back in time along the cell state. It keeps the same thickness and passes only through multiplications and additions.
:width: 100%
:align: center

Gradient flow along the cell state of an LSTM. Along this path, the gradient passes through elementwise operations only and avoids the learnable weights. The gradient can also take other paths, which we discuss with {numref}`lstm_gradient_paths`.
```

*Cell diagrams on this page drawn after [Olah (2015), Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)*

### How a gate works

A gate works like a valve that controls how much information flows through. Each gate has its own weights and biases. It takes the current input $\mathbf{x}^{(t)}$ and the previous hidden state $\mathbf{h}^{(t-1)}$, applies a linear transformation, and passes the result through a sigmoid function. The output lies between 0 and 1, and we multiply it by the information we want to control:

- With a value of 0, nothing passes the gate.
- With a value of 1, everything passes.
- With a value in between, only a part passes.

{numref}`gating_mechanism_lstms` shows a gate for an LSTM layer with $N_i = 3$ inputs and $N_h = 1$ hidden unit. The gate computes a value of 0.2, so an incoming value of 2 leaves the gate as $2 \times 0.2 = 0.4$. This gate has five learnable parameters: three weights for the inputs, one weight for the hidden state and one bias.

```{figure} ../figures/gating_mechanism_lstms.png
:name: gating_mechanism_lstms
:alt: A bias, three inputs and the previous hidden state are connected to a sigmoid unit. The unit outputs 0.2, which multiplies an incoming value of 2 and gives 0.4.
:height: 300px
:align: center

Example of a gate with three inputs and one hidden unit. The sigmoid turns the weighted sum of the inputs, the previous hidden state and the bias into a value between 0 and 1.
```

In general, a gate has $N_h \times N_i + N_h \times N_h + N_h$ learnable parameters. With more than one hidden unit, it computes a separate value for each element of the cell state, so the network can keep one piece of information and discard another.

Gates are dynamic. Their weights stay the same along the sequence, but their values change at each time step, because they depend on $\mathbf{x}^{(t)}$ and $\mathbf{h}^{(t-1)}$.

### Inside an LSTM cell

An LSTM cell has three gates. We can follow what happens during one time step in {numref}`lstm_cell_steps`:

1. The **forget gate** $\mathbf{f}^{(t)}$ decides which information to remove from the cell state.
2. The **input gate** $\mathbf{i}^{(t)}$ decides which values of the cell state to update. At the same time, the cell computes the **candidate** $\tilde{\mathbf{s}}^{(t)}$, a vector of new values that could be added. The candidate is computed like the hidden state of a simple RNN, with its own weights and a tanh function.
3. The cell state is **updated**. The old state is multiplied by the forget gate, and the candidate, multiplied by the input gate, is added to it. The candidate values lie between $-1$ and $1$, so the update can increase or decrease the cell state.
4. The **output gate** $\mathbf{q}^{(t)}$ decides which parts of the cell state to share as the new hidden state. The cell state first passes through a tanh function, which brings its values between $-1$ and $1$.

```{figure} ../figures/lstm_cell_steps.svg
:name: lstm_cell_steps
:alt: The same LSTM cell is drawn four times, each time with a different active part. The forget gate is computed first, then the input gate and the candidate. The cell state is then multiplied by the forget gate and the gated candidate is added. Finally, the output gate multiplies the tanh of the cell state to give the hidden state.
:width: 100%
:align: center

The four steps in an LSTM cell. The parts that are active in each step are shown in full colour.
```

Steps 3 and 4 give the new cell state and the new hidden state:

```{math}
:label: lstm_updates
\begin{aligned}
\mathbf{s}^{(t)} &= \mathbf{f}^{(t)} \odot \mathbf{s}^{(t-1)} + \mathbf{i}^{(t)} \odot \tilde{\mathbf{s}}^{(t)},\\
\mathbf{h}^{(t)} &= \tanh (\mathbf{s}^{(t)}) \odot \mathbf{q}^{(t)}.
\end{aligned}
```

The symbol $\odot$ represents element-wise multiplication. In the water demand example, the network could use the first equation to keep the usual level of demand in its memory for the whole week, while quickly forgetting a single unusual hour. In this way, an LSTM can capture both short-term and long-term dependencies.

```{admonition} Equations of the gates and the candidate
:class: dropdown tip

You do not need these equations to follow the lecture, but you can refer to them if you want to see how each value is computed:

$$
\begin{aligned}
\mathbf{f}^{(t)} &= \sigma(\mathbf{U}_f \mathbf{x}^{(t)} + \mathbf{W}_f \mathbf{h}^{(t-1)} + \mathbf{b}_f) && \text{(forget gate)}\\
\mathbf{i}^{(t)} &= \sigma(\mathbf{U}_i \mathbf{x}^{(t)} + \mathbf{W}_i \mathbf{h}^{(t-1)} + \mathbf{b}_i) && \text{(input gate)}\\
\mathbf{q}^{(t)} &= \sigma(\mathbf{U}_q \mathbf{x}^{(t)} + \mathbf{W}_q \mathbf{h}^{(t-1)} + \mathbf{b}_q) && \text{(output gate)}\\
\tilde{\mathbf{s}}^{(t)} &= \tanh(\mathbf{U}_s \mathbf{x}^{(t)} + \mathbf{W}_s \mathbf{h}^{(t-1)} + \mathbf{b}_s) && \text{(candidate)}
\end{aligned}
$$

Here $\sigma$ is the sigmoid function. All four equations have the same form as the hidden state of a simple RNN in {eq}`lstm_simple_rnn`, but each one has its own weights and biases.
```

The original LSTM of 1997 had no forget gate, so it could add information to its cell state but had no way to clear it. {cite:t}`lstm-gers2000forget` added the forget gate in 2000, and it is now a standard part of the LSTM.

### Four sets of weights instead of one

{numref}`rnn_vs_lstm_weights` compares a simple RNN layer with an LSTM layer. The simple RNN has one set of learnable weights: the matrices $\mathbf{U}$ and $\mathbf{W}$ and the biases $\mathbf{b}_h$ in {eq}`lstm_simple_rnn`, which it uses to compute the new hidden state. The LSTM has four: one for each of the three gates and one for the candidate. Each set has the same size as the one in the simple RNN, so an LSTM layer has **four times the parameters** of a simple recurrent layer with the same number of inputs and hidden units.

```{figure} ../figures/rnn_vs_lstm_weights.svg
:name: rnn_vs_lstm_weights
:alt: A simple RNN with one numbered box of weights next to an LSTM cell with four, three followed by a sigmoid and one by a tanh. In the LSTM, the four boxes stand side by side and receive the same input and previous hidden state.
:width: 100%
:align: center

Sets of learnable weights in a simple RNN and in an LSTM. In the LSTM, sets 1, 2 and 4 belong to the forget, input and output gates. Set 3 computes the candidate.
```

These four parts are often called layers too, but they are not stacked like the layers of an MLP or a CNN. They work side by side: all four read the same $\mathbf{x}^{(t)}$ and $\mathbf{h}^{(t-1)}$, and none of them builds on the features of another. Together they form a single LSTM layer. To learn a hierarchy of features, we stack several LSTM layers, as in the deep RNN of {numref}`deep_rnn`.

### Gradient flow through the cell state

We can now check how well the highway works. As before, we consider a network that produces a single output at the last time step $T$, and a loss $L$ that compares this output with the target. The gradient starts at the loss, so it first has to reach the cell state.

The output is not computed from the cell state directly. The cell state $\mathbf{s}^{(T)}$ first gives the hidden state $\mathbf{h}^{(T)}$, as shown by the second equation in {eq}`lstm_updates`. The hidden state then gives the output $\mathbf{o}^{(T)}$ in the same way as in a simple RNN, with the second equation in {eq}`lstm_simple_rnn`. Finally, the output gives the loss. The gradient follows the same path in the opposite direction:

```{math}
:label: loss_to_cell_state
\frac{\partial L}{\partial \mathbf{s}^{(T)}} = \underbrace{\frac{\partial L}{\partial \mathbf{o}^{(T)}} \frac{\partial \mathbf{o}^{(T)}}{\partial \mathbf{h}^{(T)}}}_{\partial L / \partial \mathbf{h}^{(T)}} \frac{\partial \mathbf{h}^{(T)}}{\partial \mathbf{s}^{(T)}}.
```

The first two factors are the same as in the simple RNN in {eq}`bptt_gradient`. They bring the gradient from the loss to the last hidden state. The third factor is new and takes the gradient from the hidden state up to the cell state. We find it by taking the derivative of the hidden state in {eq}`lstm_updates`, where the cell state passes through a tanh and is multiplied by the output gate. Both operations work element by element, so we write the derivative as a vector with one value for each element:

```{math}
:label: hidden_to_cell_state
\frac{\partial \mathbf{h}^{(T)}}{\partial \mathbf{s}^{(T)}} = \left(1 - \tanh^2 (\mathbf{s}^{(T)})\right) \odot \mathbf{q}^{(T)}.
```

This is the vertical part of the gradient arrow in {numref}`lstm_gradient_flow`. The gradient passes through this tanh and this output gate only once, however long the sequence is. From here on, it can stay on the highway.

Consider now the cell state at an earlier step $t$. It influences the loss in more than one way. Its values are carried forward along the highway, from $\mathbf{s}^{(t)}$ to $\mathbf{s}^{(t+1)}$ and so on until $\mathbf{s}^{(T)}$. They also affect the hidden state $\mathbf{h}^{(t)}$, which the gates and the candidate read at the next step. The gradient is therefore a sum over many paths, as {numref}`lstm_gradient_paths` shows for a sequence of three time steps. All of them pass through the learnable weights of the gates or the candidate at least once, except the highway.

```{figure} ../figures/lstm_gradient_paths.svg
:name: lstm_gradient_paths
:alt: Three time steps of an LSTM, softened in the background. A thick red arrow, the highway, starts at the loss, goes up to the cell state in the last step and runs straight back to the first cell state. Thinner blue arrows, the other paths, leave the highway in steps 3 and 2, pass through the gates and the candidate to the previous hidden state, and go up to the cell state of that step.
:width: 100%
:align: center

The paths of the gradient from the loss back to the first cell state, for a sequence with $T=3$. The highway stays on the cell state. The other paths pass through a gate or the candidate and reach the hidden state of the previous step. From there, they can go up to the cell state or pass through the output gate to go back another step.
```

We follow the highway, because it is the path that a simple RNN does not have. Each step back multiplies the gradient by one more factor, so this path contributes a product:

```{math}
:label: cell_state_chain_rule
\frac{\partial L}{\partial \mathbf{s}^{(t)}} = \underbrace{\frac{\partial L}{\partial \mathbf{s}^{(T)}} \prod_{k=t+1}^{T} \frac{\partial \mathbf{s}^{(k)}}{\partial \mathbf{s}^{(k-1)}}}_{\text{highway}} + \text{other paths}.
```

Each factor measures the effect of the previous cell state in the update at step $k$ alone, with the gates and the candidate held constant. The box below works out this product for a sequence of three time steps.

```{admonition} Where does this product come from?
:class: dropdown tip

Take a sequence with $T=3$ and suppose we want the gradient at the first cell state, $\mathbf{s}^{(1)}$. Along the highway, $\mathbf{s}^{(1)}$ is used to compute $\mathbf{s}^{(2)}$, which is used to compute $\mathbf{s}^{(3)}$. From there, we reach the loss through the hidden state and the output:

$$
\mathbf{s}^{(1)} \rightarrow \mathbf{s}^{(2)} \rightarrow \mathbf{s}^{(3)} \rightarrow \mathbf{h}^{(3)} \rightarrow \mathbf{o}^{(3)} \rightarrow L.
$$

There are other ways to get there, shown in blue in {numref}`lstm_gradient_paths`. For example, $\mathbf{s}^{(1)}$ also gives the hidden state $\mathbf{h}^{(1)}$, which the gates and the candidate use to compute $\mathbf{s}^{(2)}$:

$$
\mathbf{s}^{(1)} \rightarrow \mathbf{h}^{(1)} \rightarrow \mathbf{s}^{(2)} \rightarrow \mathbf{s}^{(3)} \rightarrow \mathbf{h}^{(3)} \rightarrow \mathbf{o}^{(3)} \rightarrow L.
$$

We already know the gradient at the last cell state, $\partial L / \partial \mathbf{s}^{(3)}$, from {eq}`loss_to_cell_state`. We now go back one step at a time. At each step, we apply the chain rule along the highway and keep the other paths apart:

$$
\begin{aligned}
\frac{\partial L}{\partial \mathbf{s}^{(2)}} &= \frac{\partial L}{\partial \mathbf{s}^{(3)}} \frac{\partial \mathbf{s}^{(3)}}{\partial \mathbf{s}^{(2)}} + \text{other paths},\\
\frac{\partial L}{\partial \mathbf{s}^{(1)}} &= \frac{\partial L}{\partial \mathbf{s}^{(2)}} \frac{\partial \mathbf{s}^{(2)}}{\partial \mathbf{s}^{(1)}} + \text{other paths}.
\end{aligned}
$$

The gradient at $\mathbf{s}^{(2)}$ appears in both lines. Substituting the first line into the second gives

$$
\frac{\partial L}{\partial \mathbf{s}^{(1)}} = \frac{\partial L}{\partial \mathbf{s}^{(3)}} \underbrace{\frac{\partial \mathbf{s}^{(3)}}{\partial \mathbf{s}^{(2)}}}_{k=3} \, \underbrace{\frac{\partial \mathbf{s}^{(2)}}{\partial \mathbf{s}^{(1)}}}_{k=2} + \text{other paths}.
$$

Each step back along the highway has added one factor. To go from the last step $T$ back to any earlier step $t$, we need the factors from $k=T$ down to $k=t+1$. The product in {eq}`cell_state_chain_rule` collects them.

We also found a sum for the simple RNN in {eq}`bptt_gradient`, but for a different reason. There, we took the derivative with respect to $\mathbf{W}$, and each term was one of the time steps at which the network used these weights. Here, we take the derivative with respect to a single cell state, and each term is one of the paths from that state to the loss.
```

The update of the cell state in {eq}`lstm_updates` tells us what each factor is. With the gates and the candidate held constant, the previous cell state is only multiplied by the forget gate, so

```{math}
:label: cell_state_derivative
\frac{\partial \mathbf{s}^{(k)}}{\partial \mathbf{s}^{(k-1)}} = \mathbf{f}^{(k)}.
```

The gradient then becomes

```{math}
:label: cell_state_gradient
\frac{\partial L}{\partial \mathbf{s}^{(t)}} = \underbrace{\frac{\partial L}{\partial \mathbf{s}^{(T)}} \prod_{k=t+1}^{T} \mathbf{f}^{(k)}}_{\text{highway}} + \text{other paths}.
```

Along the highway, the gradient is still multiplied at every step, but the factors are different from those of a simple RNN. They are the values of the forget gate, which lie between 0 and 1 and can change from step to step. When some information needs to be preserved, the network can learn to keep the gate close to 1, and this part of the gradient passes almost unchanged. With a value of 0.999 at every step, for example, the highway multiplies the gradient by $0.999^{167} \approx 0.85$ on its way back to the first hour of the week. With a value of 0.9, the factor would be $2 \times 10^{-8}$, as in our simple RNN.

The highway is only one part of the gradient, and the other paths can be larger. The equation does not tell us the size of the full gradient. It shows that an LSTM has a path along which the gradient can survive for many steps. In a simple RNN, the only path back in time leads through the same weights and the activation function at every step. It could in theory learn weights that keep its gradient stable, but this is very difficult in practice. The gates of an LSTM are designed to make it easier.

LSTMs therefore make **vanishing** gradients much less of a problem, although the gradient can still vanish if the forget gate stays well below 1 for many steps. **Exploding** gradients need a different solution. The highway cannot cause them, because the forget gate never exceeds 1, but the paths through the gates and the candidate can. A common remedy is **gradient clipping**, which scales the gradient down whenever its norm exceeds a chosen limit.

An LSTM can read a sequence of any length, but this does not mean that it uses all of it. There is no fixed limit, because it depends on the data and the task, but a few hundred time steps is a useful rule of thumb. {cite:t}`lstm-khandelwal2018context` found that an LSTM language model used about 200 words of context on average. In hydrology, LSTMs often read one year of daily data, which is 365 time steps. With hourly data, the same year has 8,760 steps, and training becomes slow and difficult. {cite:t}`lstm-gauch2021timescales` therefore read the distant past at a daily resolution, and use hourly data only for the last two weeks.

## Gated Recurrent Unit (GRU)

The GRU was introduced by {cite:t}`lstm-cho2014gru` as a simpler alternative to the LSTM. As {numref}`lstm_vs_gru_cells` shows, it differs from the LSTM in three ways:

1. **A single state.** The GRU has no separate cell state. Its hidden state $\mathbf{h}^{(t)}$ takes over both roles.
2. **An update gate.** The **update gate** $\mathbf{z}^{(t)}$ combines the roles of the forget and input gates. It sets the balance between old and new information: the more the network adds of the candidate, the less it keeps of the previous state.
3. **A reset gate.** The **reset gate** $\mathbf{r}^{(t)}$ replaces the output gate. It controls how much of the previous state is used to compute the candidate. This allows the network to ignore the past when only recent inputs matter.

```{figure} ../figures/lstm_vs_gru_cells.svg
:name: lstm_vs_gru_cells
:alt: An LSTM cell with two states and four sets of weights next to a GRU cell with one state and three sets of weights. In the GRU, the update gate multiplies the candidate, and one minus the update gate multiplies the previous hidden state.
:width: 100%
:align: center

An LSTM cell and a GRU cell. The GRU has a single state, two gates and a candidate.
```

With two gates and one candidate, a GRU has three sets of weights and therefore **three times the parameters** of a simple recurrent layer, compared with four times for an LSTM. This makes it lighter to train and often a good choice for smaller datasets. In many tasks, the two perform similarly, so it is worth trying both.

## Summary

RNNs are trained with backpropagation through time, which multiplies the gradient at every step back through the sequence. Over long sequences, the gradient tends to vanish or explode, and a simple RNN struggles to learn long-term dependencies.

An LSTM adds a cell state, a long-term memory that is updated by addition. The forget gate decides what to remove from it, the input gate what to add, and the output gate what to share as the hidden state. When the forget gate stays close to 1, the gradient can travel back along the cell state with little loss. This makes vanishing gradients much less of a problem, while exploding gradients can still occur and are usually handled with gradient clipping. In exchange, an LSTM layer has four times the parameters of a simple recurrent layer.

A GRU merges the two states and uses only an update gate and a reset gate. It has fewer parameters than an LSTM and often performs similarly.

```{admonition} Exam questions    
:class: danger    
You are not required to memorize the mathematical details of BPTT or derive its equations during the exam. However, you are expected to understand the core limitations of standard RNNs, such as vanishing and exploding gradients, and explain how LSTM and GRU architectures mitigate vanishing gradients through gating mechanisms and cell state management. In particular, you should know well what each LSTM gate does: what the forget, input and output gates control, and how they act on the cell state and the hidden state during one time step. Focus on conceptual understanding rather than detailed mathematical derivations.
+++    
{bdg-primary}`written-exam`    
```

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: lstm-
```
