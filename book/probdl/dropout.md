# Dropout Regularization

Neural networks are very flexible models. With enough parameters, a network can reproduce its training data almost perfectly, including noise and other details that will not appear again in new data. It then **overfits**: the training error is low, but the predictions on unseen data are poor.

In this lecture, we look at **dropout**, a technique that reduces overfitting by switching off random neurons during training. We first review regularization and see why it helps to average the predictions of several models. We then show how dropout achieves a similar effect with a single network, and how to apply it in CNNs and RNNs. In the [next lecture](mcd.md), we will use dropout to estimate how uncertain a prediction is.

## Resources
[Slides](https://surfdrive.surf.nl/files/index.php/s/amyPZQpMv7URk4Z)

- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning* (MIT Press, 2016), section 7.11, and section 7.12 until page 257 (stop at "More formally, ..."). [Book website](https://www.deeplearningbook.org/)
- Simon J. D. Prince, *Understanding Deep Learning* (MIT Press, 2023), section 9.3.3. The figure credited to Prince is © MIT Press and is reproduced unchanged under the book’s license. [Book](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf) · [CC BY-NC-ND 4.0 International](https://creativecommons.org/licenses/by-nc-nd/4.0/)

## Regularization
Regularization is any modification we make to a learning algorithm that is intended to reduce its generalization error but not its training error. It discourages the model from learning patterns that are specific to the training data and do not carry over to unseen data.

{numref}`overfitting_dropout_diagram` shows why this is needed. As the model becomes more complex, its error on new data first decreases and then rises again, due to the bias-variance tradeoff.

```{figure} ../figures/bias_variance_tradeoff.svg
:name: overfitting_dropout_diagram
:alt: Error against model complexity. The bias decreases and the variance increases with complexity. The total error is lowest at an intermediate, optimal complexity.
:height: 300px
:align: center

Bias-variance tradeoff. The total error is lowest at the optimal complexity.
```

One way to limit overfitting is to choose a model with fewer parameters. Another is to keep all the parameters, but add a penalty on the size of the weights to the loss $\mathcal{L}$. The two most common penalties are L1 and L2 regularization, where the coefficient $\lambda$ sets the strength of the penalty.

**L1 Regularization (LASSO):** 
Adds the absolute values of the weights to the loss function. It drives some weights to exactly zero, which effectively performs feature selection.

$$\mathcal{L}_{\text{total}} = \mathcal{L} + \lambda \sum_{i=1}^n |w_i|$$

**L2 Regularization (Ridge):** 
Adds the squared values of the weights to the loss function. It discourages large weights across the whole model.

$$\mathcal{L}_{\text{total}} = \mathcal{L} + \lambda \sum_{i=1}^n w_i^2$$

L2 regularization is widely used in deep learning, usually in the form of **weight decay**, which shrinks all the weights slightly at every update. With plain gradient descent, this is equivalent to adding the L2 penalty to the loss. The AdamW optimizer we use in the exercises applies weight decay by default. L1 regularization is less common in deep learning, and is mainly used when we want a network with many weights equal to zero.

Large networks can still overfit with weight decay, so we usually combine it with other techniques. We have already explored three of them:
1. **Early Stopping:** Stops training when the validation loss gets worse, before the network learns the noise in the data.
2. **Data Augmentation:** Applies transformations to the training data, so that the network sees more of the variability it will meet in the real world.
3. **Batch Normalization:** Normalizes the inputs of a layer over each mini-batch. Its main purpose is to stabilize training, but it also has a regularizing effect.

## Ensembling as a Form of Regularization
Another way to improve generalization is to train several models and average their predictions. This is called **ensembling**. The models make different errors, and these partly cancel out in the average. **Bagging** (bootstrap aggregating) is an ensembling technique where $k$ models are trained on different datasets, each constructed by sampling with replacement from the original training data.

{numref}`bagging_diagram_probdl` shows an example with two models that recognize handwritten digits. The first model is trained on a dataset with only 8s and 9s, and learns that a loop at the bottom means an 8. The second is trained on 8s and 6s, and learns that a loop at the top means an 8. Each model relies on a single clue, but together they are only confident when both loops are present.

```{figure} ../figures/bagging_example.png
:name: bagging_diagram_probdl
:alt: Two datasets are resampled from an original dataset of handwritten digits. The first contains two 9s and an 8, and its model detects the bottom loop. The second contains an 8 and two 6s, and its model detects the top loop. The two models form an ensemble.
:height: 300px
:align: center

Bagging with two models on handwritten digits. Adapted from [Goodfellow et al. (2016), *Deep Learning*, Figure 7.5](https://www.deeplearningbook.org/contents/regularization.html).
```
To see how much ensembling helps, consider $k$ regression models where each makes an error $\epsilon_i$ with:

$$
\epsilon_i \sim N(0,v) \quad \text{with} \quad \text{Var}(\epsilon_i) = v  \quad \text{and} \quad \text{Cov}(\epsilon_i, \epsilon_j) = c
$$

The expected squared error of their average prediction is:

$$
\text{MSE} = E \left[ \left( \frac{1}{k} \sum_i \epsilon_i \right)^2 \right] = \frac{v}{k} + \frac{(k-1)c}{k}
$$

If the errors are perfectly correlated ($c=v$), then $\text{MSE} = v$ and averaging does not help. If they are uncorrelated ($c=0$), then $\text{MSE}=\frac{v}{k}$, and the error is inversely proportional to the number of models. Ten models would give one tenth of the error of a single one. In practice, we are somewhere in between, because models trained for the same task tend to make similar errors.

Training many large networks is expensive. **Dropout** approximates an ensemble of a very large number of networks while training only one.

## How Dropout Works
Dropout switches off random neurons during training. At each training iteration, we go through the following steps:

1. Every neuron in the chosen layers is switched off with a probability $p$, called the **dropout rate** (typically 20-50%). Its output is set to zero.
2. The remaining neurons make the prediction, and the gradient of the loss flows back through them only.
3. All neurons are switched on again, and the next iteration makes a new random choice.

{numref}`dropout_ensemble` shows a network with two different dropout rates. Each random choice gives a different sub-network, so we are effectively training an ensemble of sub-networks that share their weights. Since any neuron can disappear at any iteration, the others cannot rely on it. This prevents neurons from **co-adapting**, which means working only in combination with specific other neurons, and forces the network to learn more robust features.

```{figure} ../figures/dropout_rate_example.svg
:name: dropout_ensemble
:alt: A network with two hidden layers of four neurons. With a dropout rate of 50%, two neurons in each layer are switched off along with their connections. With a rate of 25%, one neuron in each layer is switched off.
:height: 450px
:align: center

A network with a dropout rate of 50% and 25%. The neurons that are switched off lose all their connections.
```

{numref}`dropout_mechanism` shows why co-adaptation is a problem. A shallow network learns to predict $y$ from $x$. The orange points are the training data, the black curve is the true function and the cyan curve is the prediction of the network.

```{figure} ../figures/prince/RegDropout.svg
:name: dropout_mechanism
:class: prince-original
:width: 100%
:alt: Three plots of the same training points and true function. In the first, the prediction has a spike in a region without training points. In the second, hidden unit 8 is switched off and the prediction rises far above the remaining points. In the third, after 2000 iterations with dropout, the spike has disappeared.

Dropout mechanism. a) The prediction has a spike in a region without training data. b) Hidden unit 8, which produces the circled joint, is switched off. c) The prediction after 2000 iterations with dropout applied to hidden units 7, 8 and 9.
```

*[Prince, Figure 9.9](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf#page=163) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

In panel (a), the prediction has a spike in the middle, where there are no training points. The training loss only considers the training points, so the network is not penalized for this error. The spike is the result of three neurons working together, called *hidden units* in the figure. As $x$ increases, unit 7 makes the prediction rise, unit 8 makes it fall again, and unit 9 brings it back to its original path.

The training error is low, but the solution is fragile. In panel (b), unit 8 is switched off. Nothing compensates for unit 7 any more, and the prediction moves far away from all the training points on the right.

With dropout, this situation occurs many times during training. Each time, the large error leads to an update that makes the three neurons less dependent on each other. Panel (c) shows the result after many iterations: the spike has disappeared, and the prediction is smoother and closer to the true function.

### From training to inference
Once the network is trained, we want to use all its neurons to make predictions. This creates a mismatch. Consider a hidden layer with 100 neurons and a dropout rate of $p=0.2$. During training, about 80 neurons are active at a time, and the next layer learns to work with the sum of their contributions. At inference, all 100 are active, so this sum becomes about $100/80 = 1.25$ times what the next layer is used to.

We can correct this in two ways:

- **Weight scaling inference rule.** We train as described above, and multiply the weights that leave the layer by $1-p$ at inference. In our example, $1.25 \times 0.8 = 1$, and the expected input of the next layer is the same as during training.
- **Inverted dropout.** We make the correction during training instead, by dividing the outputs of the active neurons by $1-p$. The 80 active neurons then give the same expected sum as all 100, and there is nothing left to change at inference.

PyTorch uses inverted dropout. In training mode, set with `model.train()`, a `nn.Dropout` layer switches off random neurons and scales the others. In evaluation mode, set with `model.eval()`, it leaves its input unchanged. Forgetting to call `model.eval()` before testing is a common mistake, because dropout then remains active and the predictions change at every run.

## Dropout in CNNs and RNNs

The dropout we have seen so far works well in dense (fully connected) layers. Convolutional and recurrent layers have a structure that we need to take into account.

**CNNs and Spatial Dropout.** Neighbouring values in a feature map are usually similar. If we switch off a single value, the network can recover most of the missing information from the values around it, so standard dropout has little effect. **Spatial Dropout** (`nn.Dropout2d` in PyTorch) switches off entire feature maps instead. The network then learns not to rely on a single feature, while the spatial patterns in the remaining maps stay intact.

**RNNs.** In a recurrent network, we can apply dropout in three places:

1. **Input dropout** switches off random elements of the input, so that the network does not rely too much on a specific feature:
   
   $$x_{\text{drop}}^{(t)} = x^{(t)} \odot r_x, \quad h^{(t)} = f(W_x x_{\text{drop}}^{(t)} + W_h h^{(t-1)} + b)$$

2. **Hidden state dropout** switches off random elements of the previous hidden state, which regularizes how the network uses its memory:
   
   $$h_{\text{drop}}^{(t-1)} = h^{(t-1)} \odot r_h, \quad h^{(t)} = f(W_x x^{(t)} + W_h h_{\text{drop}}^{(t-1)} + b)$$

3. **Output dropout** switches off random elements of the hidden state only when it is passed on to the next layer. The recurrent computation itself does not change.

The masks $r_x$ and $r_h$ are vectors of zeros and ones. They are drawn once for each sequence and used at every time step, so the same elements stay switched off along the whole sequence. LSTMs and GRUs can use the same three types of dropout.

Output dropout is the simplest to implement, and it is the one you will use in the exercise. The LSTM reads the week of past water demand without any dropout. We then apply dropout to its last hidden state, just before the linear layer that computes the 24 forecasts.

## Summary

Regularization reduces overfitting. Weight decay, early stopping, data augmentation and batch normalization are common choices in deep learning. Ensembling also helps, because the errors of different models partly cancel out, but training many networks is expensive.

Dropout approximates an ensemble with a single network. It switches off random neurons at every training iteration, so that neurons cannot rely on specific other neurons. At inference, all neurons are active, and a scaling by $1-p$ keeps the expected outputs consistent with training. In CNNs we switch off entire feature maps, while in RNNs we can apply dropout to the input, the hidden state or the output.

```{admonition} Exam questions
:class: danger
You should be able to explain how dropout works during training and at inference, why it can be seen as an ensemble of sub-networks, and why the outputs need to be scaled. You should also be able to explain why averaging the predictions of several models reduces the error, and when it does not. Finally, you should know how dropout is adapted to CNNs and RNNs. You do not need to memorize the equations.
+++
{bdg-primary}`written-exam`
```
