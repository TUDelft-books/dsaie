# Recurrent Neural Networks

To predict how much water a river will carry tomorrow, knowing today's rainfall is not enough. The answer also depends on how wet the soil is and how much snow is waiting to melt, and these depend on the weather of the past weeks and months. A model for this task has to read a series of measurements in order and keep track of what has happened so far.

A **recurrent neural network** (RNN) does this with a **hidden state**, a vector that serves as its memory. The network reads the sequence one time step at a time. At each step, it combines the current input with the hidden state from the previous step to compute a new hidden state. The network is called *recurrent* because of this loop. It can process river data, but also text, sensor readings and other time series.

In this lecture, we compare RNNs with Multi-Layer Perceptrons (MLPs) and 1D convolutions, and see how sharing weights across time steps makes them efficient. We then look at the ways an RNN can produce its outputs, and use drinking water demand as an example to forecast the next hour and the next 24 hours. Finally, we introduce three more advanced designs: **encoder-decoder**, **bidirectional** and **deep** RNNs.

**Resources**

- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning* (MIT Press, 2016), chapter 10 up to and including section 10.5. You do not need the parts highlighted in <span style="color:red">**red**</span> in [this version of the chapter](https://surfdrive.surf.nl/files/index.php/s/SjyZ8qZk121D9Jx). [Book website](https://www.deeplearningbook.org/)

## Sequential Inductive Bias

In the [introduction to deep learning](../intro_deeplearning/introduction.md), we saw that an inductive bias is an assumption built into a model. RNNs have a **sequential inductive bias**, which combines two assumptions:

1. **Nearby elements in a sequence are highly correlated.** The discharge of a river today is usually close to that of yesterday.
2. **Patterns repeat over time.** In a river fed by melting snow, for example, the discharge rises every spring.

RNNs build in these assumptions by using the same parameters at every time step. You have already seen this idea in CNNs, which apply the same filter at every position.

{numref}`rnn_hydrograph_training` shows an RNN learning to predict streamflow from meteorological data and the characteristics of the river catchment. The plot is a **hydrograph**, which shows how the discharge of a river changes over time. As training advances, the predictions move closer to the observed discharge and reproduce its yearly peaks.

```{figure} ../figures/example_rnn_data.png
:name: rnn_hydrograph_training
:alt: Line plot of river discharge over three years. The first predictions are almost flat. The curves predicted after more training epochs come closer to the observed yearly peaks.
:height: 350px
:align: center

Observed discharge (blue) and predictions after an increasing number of training epochs, from grey and yellow to dark red. Figure from {cite:t}`rnn-kratzert2018rainfall`.
```

## RNN vs MLP

Suppose we train an MLP and an RNN to find which number in a sentence is a year. In the sentence "In **2009** I went to Nepal", both models learn to identify "2009". We then test them on "I went to Nepal in **2009**". {numref}`rnn_vs_mlp_year` shows how each model processes the two sentences.

```{figure} ../figures/rnn_vs_mlp_year.svg
:name: rnn_vs_mlp_year
:alt: Two networks process two sentences. The MLP has one set of weights per word position, and the weights trained to find the year always read the second word. It answers 2009 for the training sentence and went for the test sentence. The RNN applies the same weights to every word and passes a hidden state along the sentence. It answers 2009 for both.
:width: 100%
:align: center

The MLP weights that learned to find the year are tied to the second position, so in the test sentence they read "went". The RNN applies the same weights to every word, and its hidden state carries the year to the end of the sentence.
```

The MLP takes the whole sentence at once, as one long vector with separate weights for each word position. It has learned to find the year in the second position, and this does not carry over to the sixth. It may therefore miss the year in the new sentence. An MLP also needs inputs of a fixed size, so it cannot naturally handle sentences of different lengths.

The RNN reads the sentence one word at a time and applies the same weights to each word. What it has learned about "2009" still applies when the year comes at the end, and its hidden state carries information about the words that came before. Because it processes one element at a time, the RNN can continue for a sequence of any length.

```{admonition} From words to numbers
:class: tip
This example is simplified, because neural networks do not read raw text. In practice, each word is mapped to an index in a vocabulary and then converted into a vector of numbers called a **word embedding**. Embeddings capture relationships in meaning between words, and they are the actual input to the network. We will discuss word embeddings in a few lectures.
```

We can see the same difference in the equations. An MLP with one hidden layer computes its hidden units $\mathbf{h}$ and its outputs $\mathbf{o}$ in a single pass:

```{math}
:label: rnn_mlp_equations
\begin{aligned}
\mathbf{h} &= f(\mathbf{U} \mathbf{x} + \mathbf{b}_h),\\
\mathbf{o} &= g(\mathbf{V} \mathbf{h} + \mathbf{b}_o).
\end{aligned}
```

The vector $\mathbf{x}$ contains the whole sequence. The weights $\mathbf{U}$ connect the input to the hidden layer and the weights $\mathbf{V}$ connect the hidden layer to the output. The vectors $\mathbf{b}_h$ and $\mathbf{b}_o$ are biases, and $f$ and $g$ are activation functions. There is no loop, so the MLP has no memory of the inputs it processed before.

An RNN performs these two calculations at every time step $t$, using only the input $\mathbf{x}^{(t)}$ of that step:

```{math}
:label: rnn_equations
\begin{aligned}
\mathbf{h}^{(t)} &= f(\mathbf{U} \mathbf{x}^{(t)} + \mathbf{W} \mathbf{h}^{(t-1)} + \mathbf{b}_h),\\
\mathbf{o}^{(t)} &= g(\mathbf{V} \mathbf{h}^{(t)} + \mathbf{b}_o).
\end{aligned}
```

The new term $\mathbf{W} \mathbf{h}^{(t-1)}$ is the loop in the hidden layer. It adds the previous hidden state, multiplied by the weights $\mathbf{W}$, to the calculation of the new one. This is how information about earlier inputs reaches the current step. {numref}`mlp_vs_rnn` compares the two networks.

```{figure} ../figures/MLP_vs_RNN_structure.svg
:name: mlp_vs_rnn
:alt: On the left, six inputs connect to one hidden unit, which connects to one output. On the right, a single input connects to a hidden unit with a loop back to itself, which connects to one output.
:height: 350px
:align: center

The MLP receives all time steps together, each with its own weights in $\mathbf{U}$. The RNN receives one time step at a time, and the loop through $\mathbf{W}$ passes the hidden state on to the next step.
```

## Shared Weights

An RNN uses the same three sets of weights at every time step:

- The **input-hidden** weights $\mathbf{U}$ process the new input.
- The **hidden-hidden** weights $\mathbf{W}$ carry over the previous hidden state.
- The **hidden-output** weights $\mathbf{V}$ generate the output.

Sharing these weights allows the network to detect a pattern wherever it occurs in the sequence, and to process sequences of any length. It also encodes the assumption that the same rules apply throughout the sequence. In a language, for instance, the relationships between words follow the same grammar rules regardless of their position.

### Computing the number of learnable parameters

Weight sharing also affects how many parameters the network has to learn. Consider sequences of $T$ time steps with $N_i$ features each, and a network with $N_h$ hidden units and $N_o$ outputs. The table below compares the two networks. The MLP needs input-hidden weights for every time step. The RNN uses a single set for all of them, and adds the hidden-hidden weights.

| Parameters | MLP | RNN |
| :--- | :--- | :--- |
| Input-hidden weights $\mathbf{U}$ | $N_h \times (N_i \times T)$ | $N_h \times N_i$ |
| Hidden-hidden weights $\mathbf{W}$ | none | $N_h \times N_h$ |
| Hidden-output weights $\mathbf{V}$ | $N_o \times N_h$ | $N_o \times N_h$ |
| Biases $\mathbf{b}_h$ and $\mathbf{b}_o$ | $N_h + N_o$ | $N_h + N_o$ |

```{admonition} Example
:class: dropdown tip

Suppose each sequence has $T=10$ time steps with $N_i=20$ features, and the network has $N_h=30$ hidden units and $N_o=2$ outputs.

The MLP has $30\times(20\times10)=6{,}000$ input-hidden weights, $2\times30=60$ hidden-output weights and $30+2=32$ biases. In total, that gives $6{,}092$ learnable parameters.

The RNN has $30\times20=600$ input-hidden weights, $30\times30=900$ hidden-hidden weights, $2\times30=60$ hidden-output weights and $30+2=32$ biases. In total, that gives $1{,}592$ learnable parameters.
```

The number of parameters in the MLP grows linearly with the sequence length $T$, while the RNN has the same number for any length. Longer sequences therefore make the MLP more expensive to train and more prone to overfitting.

They also expose the MLP to the **curse of dimensionality**. Every extra time step adds $N_i$ dimensions to its input, and without assumptions about the structure of the data, the number of training samples needed can grow exponentially with the number of input dimensions. The RNN processes $N_i$ features at a time and assumes that the same rules apply at every step. When this assumption fits the data, it can reduce the number of samples needed.

## 1D Convolutions vs RNN

A [1D convolutional layer](../cnn/convolution_and_pooling.md) also has a sequential inductive bias and shares its parameters, but it does so in a different way. Each output depends on a few **neighbouring** inputs only, as {numref}`rnn_1d_conv` shows. This is useful for capturing local patterns, such as a sudden peak in a water demand series. We say that the layer has a **shallow** structure, because a single layer does not see beyond these nearby elements.

```{figure} ../figures/1d_conv.svg
:name: rnn_1d_conv
:alt: Six inputs and six outputs in two columns. Inputs 2, 3 and 4 are multiplied by three weights and summed to give output 3.
:height: 350px
:align: center

A 1D convolutional layer with three weights. The output $z_3$ depends only on the inputs $x_2$, $x_3$ and $x_4$.
```

We could include more neighbours by using a larger kernel, but this is usually not a good strategy, because the number of weights grows with the kernel size. To cover one week of hourly water demand with a single layer, for example, each filter would need 168 weights.

CNN-based models for sequence processing stack more layers instead. Each layer combines the outputs of the previous one, so the **receptive field** grows with depth. With a kernel size of 3, an output depends on 3 inputs after one layer, 5 after two layers and 7 after three, as we saw in {numref}`receptive_field_1`. Stride and dilation make the receptive field grow faster. With enough layers, the network can span long sequences while each filter keeps only a few weights.

An RNN covers the sequence in a different way. Each hidden state is computed from the previous one, always with the same update rule. This memory creates a **deep** computational graph that runs along the sequence. The last hidden state can therefore depend on the entire sequence, even with a single recurrent layer.

## RNN Hidden Layer as a Dynamical System

The state of a river catchment tomorrow depends on its state today and on the rain that falls in the meantime. The hidden layer of an RNN evolves in the same way, and we can describe it as a **dynamical system**:

```{math}
:label: rnn_dynamical_system
\mathbf{h}^{(t)} = f(\mathbf{h}^{(t-1)}, \mathbf{x}^{(t)}; \boldsymbol{\theta}).
```

Here $\mathbf{h}^{(t)}$ is the state at time $t$ and $\mathbf{x}^{(t)}$ is the external input that drives the system. The function $f$ now stands for the whole update of the hidden state in {eq}`rnn_equations`, with parameters $\boldsymbol{\theta} = \{\mathbf{U}, \mathbf{W}, \mathbf{b}_h\}$.

To see how the current state depends on the past, we can **unfold** the hidden layer. We replace the previous hidden state with its own update, and then do the same for the one before it:

```{math}
:label: rnn_unfolding
\begin{aligned}
\mathbf{h}^{(t)} &= f(\mathbf{h}^{(t-1)}, \mathbf{x}^{(t)}; \boldsymbol{\theta})\\
&= f(f(\mathbf{h}^{(t-2)}, \mathbf{x}^{(t-1)}; \boldsymbol{\theta}), \mathbf{x}^{(t)}; \boldsymbol{\theta})\\
&= f(f(f(\mathbf{h}^{(t-3)}, \mathbf{x}^{(t-2)}; \boldsymbol{\theta}), \mathbf{x}^{(t-1)}; \boldsymbol{\theta}), \mathbf{x}^{(t)}; \boldsymbol{\theta}).
\end{aligned}
```

We can continue until we reach the initial state $\mathbf{h}^{(0)}$, which is usually set to zero. The hidden state at time $t$ therefore depends on all the inputs up to that point. The function $f$, its parameters and the size of its inputs are the same at every step.

## RNN Design Patterns

RNNs can produce their outputs in different ways, depending on the task. The number of outputs does not have to match the length of the input sequence. We start with two common patterns.

### RNN producing outputs at each time step

In the first pattern, the RNN computes an output vector $\mathbf{o}^{(t)}$ after reading each element of the sequence ({numref}`output_per_time_step`). During training, a loss function $L$ compares each output with its target $\mathbf{y}^{(t)}$. The output vectors can have a different dimension from the input vectors.

```{figure} ../figures/output_per_time_step.svg
:name: output_per_time_step
:alt: An RNN with a loop is unfolded into three time steps. At each step, the input updates the hidden state, which produces an output that a loss compares with a target.
:height: 350px
:align: center

An RNN producing outputs at each time step, shown with its loop on the left and unfolded in time on the right. The weights $\mathbf{U}$, $\mathbf{W}$ and $\mathbf{V}$ are the same at every step.
```

This pattern is widely used to label each word in a sentence, for example as a noun, a verb or an adjective. In our fields, it is less common as a standalone architecture. Many of our tasks have input and output sequences of different lengths, which are handled with more complex architectures such as the encoder-decoder RNNs discussed below. The pattern is also used to build deeper RNNs, where the output at each step serves as input for the next layer.

### RNN producing outputs after processing the sequence

In the second pattern, the RNN reads the entire sequence before producing its output ({numref}`single_output_rnn`). The loss compares the final output $\mathbf{o}^{(T)}$ with the target $\mathbf{y}^{(T)}$. This is useful when a prediction requires information from the whole sequence. The output vector can contain one or more values, depending on the task.

```{figure} ../figures/single_output_rnn.svg
:name: single_output_rnn
:alt: An RNN with a loop is unfolded into three time steps. The inputs update the hidden state at each step, but only the final step produces an output, which a loss compares with a target.
:height: 350px
:align: center

An RNN producing its output after processing the entire sequence. Only the final time step contributes an output and a loss.
```

This pattern has found many practical applications, especially for predictive tasks. A notable example is rainfall-runoff modelling and river flood forecasting, starting from the work of {cite:t}`rnn-kratzert2018rainfall`. The RNN reads an entire year of daily meteorological data (365 time steps) along with fixed characteristics of the catchment. From these, it predicts the daily runoff or the water level in the river.

### Forecasting several steps ahead

The second pattern is also a natural choice for time series forecasting, where we predict the future of a variable from its own past. In the exercises, you will use it to forecast hourly drinking water demand. Suppose we have measured the demand over the last week, which gives us $T = 168$ hourly values $x^{(1)}, \dots, x^{(168)}$. The RNN reads them one at a time, and its final hidden state $\mathbf{h}^{(168)}$ summarizes the whole week. The output layer turns this summary into a forecast of the demand in the next hour, $\hat{x}^{(169)}$. This is called **one-step-ahead forecasting**.

In practice, a forecast for the next hour is often not enough. In a water distribution network, pumps move water from reservoirs to storage tanks, which then help supply the consumers. The operators want to fill the tanks when electricity is cheap, while keeping enough water in them for the morning and evening peaks in demand. To optimize this pump schedule for the coming day, they need a demand forecast for the next 24 hours. We can obtain it in two ways.

**Recursive forecasting** reuses the one-step-ahead model. We first predict $\hat{x}^{(169)}$. We then remove the oldest value $x^{(1)}$ from the input sequence, add $\hat{x}^{(169)}$ at the end, and run the model again to predict $\hat{x}^{(170)}$. After 24 runs, we have a forecast for the whole day. The same model can be used for any number of hours ahead, but it relies more and more on its own predictions. By the last run, the input contains 145 measured values and 23 predicted ones. An error in the first hours therefore affects the later ones, and errors can accumulate.

**Direct forecasting** trains a model to predict all 24 hours at once. The RNN reads the same 168 values, but the output layer now has $N_o = 24$ units, one for each hour ahead, and the loss compares all 24 forecasts with the measured demand. Since no prediction is fed back into the model, errors do not accumulate in the same way. The number of hours is now fixed, though. To forecast 48 hours ahead, we would have to change the output layer and train the model again.

With direct forecasting, the recurrence stops at the last measured hour. All 24 forecasts are computed from the same hidden state $\mathbf{h}^{(168)}$, and the model does not carry any information from one forecast hour to the next. The encoder-decoder architecture in the next section does this by using a second RNN to generate the forecasts step by step.

## Advanced RNN Design Patterns

Some tasks need more than a single recurrent layer that reads the sequence from start to end. The three designs below extend the basic RNN in different ways.

### Encoder-Decoder RNN

An encoder-decoder RNN maps an input sequence of length $T_1$ to an output sequence of length $T_2$. This is called **sequence-to-sequence** learning. The model consists of two RNNs ({numref}`encoder_decoder_rnn`):

- The **encoder** reads the input sequence. Its final hidden state is a latent representation of fixed length that summarizes the sequence. We call it the **context** $C$.
- The **decoder** uses $C$ to generate the output sequence step by step. The context can serve as the initial hidden state of the decoder, as an input at each time step, or both.

```{figure} ../figures/encoder_decoder_rnn_diagram.svg
:name: encoder_decoder_rnn
:alt: The encoder reads the input sequence one step at a time and produces the context C. Arrows connect C to every step of the decoder, which produces the output sequence.
:height: 350px
:align: center

The encoder summarizes the input sequence in the context $C$. In this diagram, the decoder receives $C$ as an input at each time step.
```

In the water demand example, the encoder reads the 168 past values and passes $C$ to the decoder. The decoder then runs for 24 steps, one for each hour ahead, and carries its hidden state from one hour to the next. As in direct forecasting, the model is trained on all 24 hours together.

We have already seen a similar idea with CNNs such as [U-Net](../cnn/cnn_beyond_ic.md), where the output can also have a different shape from the input. In image segmentation, for example, an image with 3 colour channels can be turned into a single map, or into as many maps as there are classes. There, the number of channels changes between input and output. Here, it is the length of the sequence.

Encoder-decoder RNNs also became the basis of machine translation. Translating a sentence word by word does not work well, because the meaning of a word depends on its context and each language has its own sentence structure. The encoder therefore reads the entire sentence before the decoder starts to translate it.

Encoder-decoder RNNs are particularly useful when we have new inputs for the period we want to predict. The decoder can read these inputs step by step while it generates the output sequence. River flood forecasting is a good example. The discharge over the coming week depends on the weather of the past months, but also on the rain that has yet to fall. We cannot measure that rain in advance, but a weather forecast gives us an estimate for each day.

Researchers at Google use this approach in the model behind their Flood Hub early warning system {cite:p}`rnn-nearing2024global`, which builds on the rainfall-runoff models described above. As {numref}`nearing_flood_model` shows, the encoder reads the meteorological data of the past 365 days and passes its final state to the decoder. The decoder then runs over the 7-day forecast horizon. At each step, it combines the state from the previous step with the weather forecast for that day to predict the river discharge. The encoder and the decoder also receive the fixed characteristics of the catchment. Both use LSTM layers, an advanced type of recurrent layer that we will study in the [next lecture](lstm_gru.md).

```{figure} ../figures/nearing2024_flood_forecast_model.jpg
:name: nearing_flood_model
:alt: A chain of encoder steps reads past inputs. The last encoder step passes its state through two small networks to a chain of decoder steps. Each decoder step reads forecast inputs and produces an output. Catchment characteristics are added to the inputs of every step.
:width: 100%
:align: center

The encoder-decoder model of Google's Flood Hub. The encoder (*hindcast LSTM*, dark blue) reads past meteorological data (cyan). Two small networks (yellow and brown) transfer its final state to the decoder (*forecast LSTM*, light blue), which reads the weather forecast (purple) for each day ahead. Every step also receives the characteristics of the catchment (red). The outputs (green) are the parameters of a probability distribution of the river discharge.
```

*[Nearing et al. (2024), Extended Data Fig. 4](https://www.nature.com/articles/s41586-024-07145-1/figures/10) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Reproduced unchanged*

### Bidirectional RNN

Suppose we want to fill in the word between "am" and "tired" in these two sentences:

1. I am **not** tired, I can play another game!
2. I am **very** tired, I think I am going to sleep...

Reading only from left to right, a model would see "I am" in both sentences and could not tell which word is missing. The rest of the sentence makes it clear.

A **bidirectional RNN** (Bi-RNN) processes the sequence in both directions with two separate hidden layers ({numref}`bidirectional_rnn`). The hidden state $\mathbf{h}$ carries information forward in time, and the hidden state $\mathbf{g}$ carries it backward. The output at each step combines the two, so it can use the context on both sides.

```{figure} ../figures/bidirectional_rnn.svg
:name: bidirectional_rnn
:alt: Three time steps of a bidirectional RNN. Each input feeds two hidden states, one linked forward in time and one linked backward. Both contribute to the output, which a loss compares with a target.
:height: 450px
:align: center

A bidirectional RNN. The states $\mathbf{h}$ are updated from left to right and the states $\mathbf{g}$ from right to left. The arrows between the inputs show the order of the sequence.
```

To run the backward layer, we need the entire input sequence beforehand. Bi-RNNs are therefore unsuitable for real-time forecasting, where the future inputs are not available yet. For the same reason, they cannot generate text or code one word at a time, as ChatGPT does.

### Deep RNN

A **deep RNN** stacks several recurrent layers on top of each other ({numref}`deep_rnn`). The first layer reads the input sequence and passes its result at every time step to the second layer, which does the same for the third. The sequence therefore keeps the same length throughout the network.

```{figure} ../figures/deep_rnn.svg
:name: deep_rnn
:alt: An input enters the first of several stacked hidden layers. Each layer has its own loop and passes its state to the layer above. The last layer produces the output, which a loss compares with a target.
:height: 450px
:align: center

A deep RNN. Each recurrent layer has its own loop and receives the output of the layer below.
```

Each layer builds on the features extracted by the previous one. This gives the network a **hierarchical inductive bias**, which can help it recognize more complex patterns in time. Training many recurrent layers is computationally intensive and requires care, so RNNs are rarely as deep as CNNs.

## Summary

An RNN processes a sequence one time step at a time and keeps a hidden state as its memory. It uses the same weights at every step, so its number of parameters does not depend on the length of the sequence. An MLP needs separate weights for each time step, and a 1D convolutional layer only sees nearby elements, so CNNs stack several layers to span long sequences.

An RNN can produce an output at every time step or a single output after reading the whole sequence. The second pattern is widely used for prediction. To forecast several steps ahead, we can apply such a model recursively, feeding its predictions back as inputs, or train it to predict all the steps at once.

Encoder-decoder RNNs map an input sequence to an output sequence of a different length by passing a context vector from one RNN to another. Bidirectional RNNs use the context on both sides of each element, but need the entire sequence beforehand. Deep RNNs stack recurrent layers to learn a hierarchy of features.

```{admonition} Exam questions
:class: danger
You should be able to explain how an RNN uses its hidden state and shared weights to process a sequence, and how this differs from an MLP and a 1D convolutional layer. You should also be able to count the learnable parameters of a simple RNN and of an MLP that processes the same sequence, as in the chapter's example.

You should understand the two basic design patterns and the difference between recursive and direct forecasting. Finally, you should be able to explain how encoder-decoder, bidirectional and deep RNNs work, and choose a suitable design for a given task.
+++
{bdg-primary}`written-exam`
```

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: rnn-
```
