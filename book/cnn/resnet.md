# Residual Networks, Batch Normalization and Transfer Learning

Stacking convolutional layers allows a CNN to combine simple features, such as edges, into more complex patterns, such as object shapes. Adding layers can improve performance, but it can also make training harder. A deeper network may even make more errors on the training data than a shallower one.

**Residual networks** address this training difficulty by adding **residual connections**, which form shortcuts around groups of layers. Each shortcut adds the group’s input to its output, so the group can learn a change to the existing features. We will examine how these connections help gradients propagate and how **batch normalization** stabilizes training by preventing the uncontrolled growth of activation variance across residual blocks. Residual connections enable the training of very deep networks on large datasets. Instead of training such powerful models from scratch for every new task, we will explore how **transfer learning** allows us to reuse and adapt them, even when limited labeled data are available.

**Resources**

- Simon J. D. Prince, *Understanding Deep Learning* (MIT Press, 2023), sections 11.1–11.5.1 and 11.6. The seven figures credited to Prince and their captions are © MIT Press and are reproduced unchanged under the book’s license. [Book](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf) · [CC BY-NC-ND 4.0 International](https://creativecommons.org/licenses/by-nc-nd/4.0/)

## Going deeper with CNNs

In the CNNs we have studied so far, each layer passes its output to the next. We can write this **sequential model** as a series of nested functions.

For example, {numref}`someneuralnetwork` illustrates a net with **4** layers. We can compute the output, $y$, as follows:

```{math}
:label: neural_network_formula

y = f_4[f_3[f_2[f_1[x, \phi_1], \phi_2], \phi_3], \phi_4],
```

where $x$ is the input, $f_i[x, \phi_i] = h_i$ represents an intermediate hidden layer, $\phi_i$ are the learned parameters at $i$th hidden layer and $f_i$ is the function performing the processing at $i$th hidden layer.

```{figure} ../figures/prince/ResidualSequential.svg
:name: someneuralnetwork
:class: prince-original
:alt: Four functions in series pass the input through three hidden representations to the output.

Sequential processing. Standard neural networks pass the output of each layer directly into the next layer.
```

*[Prince, Figure 11.1](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf#page=201) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

Consider the two networks trained on the CIFAR-10 dataset in {numref}`performance_going_down`. By the end of training, the 56-layer network makes more classification errors on the test set than the 20-layer network. It also makes more errors on the training set. The deeper network struggled even to fit the examples it had already seen.

```{figure} ../figures/prince/ResidualMotivation.svg
:name: performance_going_down
:class: prince-original
:alt: Test and training error on CIFAR-10 over successive training steps. The 56-layer network finishes with higher error than the 20-layer network in both plots.

Decrease in performance when adding more convolutional layers. a) A 20-layer convolutional network outperforms a 56-layer neural network for image classification on the test set of the CIFAR-10 dataset (Krizhevsky & Hinton, 2009). b) This is also true for the training set, which suggests that the problem relates to training the original network rather than a failure to generalize to new data. Adapted from He et al. (2016a).
```

*[Prince, Figure 11.2](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf#page=202) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

## Gradients

As we saw in [Stochastic Gradient Descent](../frequentist/ridge_sgd.md), SGD updates the parameters by taking a step opposite to the loss gradient. On the other hand, [automatic differentiation](../coding/exercises-clean/intro.ipynb) computes derivatives through an arbitrary computational graph using the chain rule. Here we use that rule to examine how network depth affects the gradients.

For the four-layer network in {numref}`someneuralnetwork`, a change in the first hidden state, $h_1$, affects the output $y$ through $h_2$ and $h_3$. Holding the parameters fixed, the chain rule gives

```{math}
:label: simple_derivative

\frac{\partial y}{\partial h_1}
= \frac{\partial y}{\partial h_3}
  \frac{\partial h_3}{\partial h_2}
  \frac{\partial h_2}{\partial h_1}.
```

Each factor measures how one layer's output changes in response to its input. For vector-valued hidden states, these derivatives are Jacobian matrices and the product is matrix multiplication. To obtain the loss gradient for a parameter in the first layer, backpropagation combines this product with the derivatives of the loss with respect to $y$ and of $h_1$ with respect to that parameter. Adding more layers introduces more factors, so the updates to early layers depend on how these derivatives behave along the chain.

## Shattered Gradients

Now that we saw how to compute the gradients, an interesting question might arise. Does the length of the network have any impact on the gradients?

To answer this question, consider the following three plots from {numref}`shattered_gradients`. For a shallow network, small changes in the input lead to **small adjustments in the output gradient** ({numref}`shattered_gradients`, left). In contrast, a minor change in the input of a deep network can produce a **drastically different gradient** ({numref}`shattered_gradients`, middle). This behavior is illustrated by the autocorrelation function of the gradient ({numref}`shattered_gradients`, right), where gradients in shallow networks show strong correlation, while this **correlation diminishes rapidly to zero** in deep networks. The rapid drop in gradient correlation in deep networks can lead to **unstable training, poor generalization, and inefficient learning**, ultimately affecting the model's performance. This phenomenon is known as **shattered gradients**.

```{figure} ../figures/prince/ResidualBalduzzi.svg
:name: shattered_gradients
:class: prince-original
:alt: The input gradient changes in steps in the shallow network and fluctuates rapidly in the deep network. The autocorrelation plot compares these changes at different input separations.

Shattered gradients. a) Consider a shallow network with 200 hidden units and Glorot initialization (He initialization without the factor of two) for both the weights and biases. The gradient $\partial y/\partial x$ of the scalar network output $y$ with respect to the scalar input $x$ changes relatively slowly as we change the input $x$. b) For a deep network with 24 layers and 200 hidden units per layer, this gradient changes very quickly and unpredictably. c) The autocorrelation function of the gradient shows that nearby gradients become unrelated (have autocorrelation close to zero) for deep networks. This *shattered gradients* phenomenon may explain why it is hard to train deep networks. Gradient descent algorithms rely on the loss surface being relatively smooth, so the gradients should be related before and after each update step. Adapted from Balduzzi et al. (2017).
```

*[Prince, Figure 11.3](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf#page=202) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

## Residual Connections

A possible solution to the problem described above is represented by the use of **Residual** or **Skip** connections. They are branches in the computational path, where the input of each layer is added to the output. It is represented mathematically in {eq}`residual_connection`. For example, to compute $h_2$, we sum up the input that is fed in $h_2$, that is, $h_1$, and the output of $f_2$, as in the original forward pass.

```{math}
:label: residual_connection

\begin{array}{rl}
h_1 &= f_1[x, \phi_1] \\
h_2 &= f_2[h_1, \phi_2] \\
h_3 &= f_3[h_2, \phi_3] \\
y &= f_4[h_3, \phi_4] \\
\end{array}
\Longrightarrow
\begin{array}{rl}
h_1 &= x + f_1[x, \phi_1] \\
h_2 &= h_1 + f_2[h_1, \phi_2] \\
h_3 &= h_2 + f_3[h_2, \phi_3] \\
y &= h_3 + f_4[h_3, \phi_4] \\
\end{array}
```

If we put together the formulas presented in {eq}`residual_connection`, the output is computed as follows:
```{math}
:label: residual_connection_extended

\begin{aligned}
y &= x + f_1[x] \\
  & \quad + f_2[x + f_1[x]] \\
  & \quad + f_3[x + f_1[x] + f_2[x + f_1[x]]] \\
  & \quad + f_4[x + f_1[x] + f_2[x + f_1[x]] + f_3[x + f_1[x] + f_2[x + f_1[x]]]]
\end{aligned}
```

Follow the dashed path in panel (a) of {numref}`residual_connection_extended_figure`. At each addition, a signal can reach the sum by the shortcut or through the learned function. Panel (b) shows the same path when we expand the sums. Equation 11.5 in Prince’s caption is the expansion given here in {eq}`residual_connection_extended`.

```{figure} ../figures/prince/ResidualUnravel.svg
:name: residual_connection_extended_figure
:class: prince-original
:alt: Four residual blocks shown as a chain of additions and as an expanded graph. A dashed line traces the same route from input to output in both panels.

Residual connections. a) The output of each function $\mathbf{f}_k[\mathbf{x}, \boldsymbol{\phi}_k]$ is added back to its input, which is passed via a parallel computational path called a residual or skip connection. Hence, the function computes an additive change to the representation. b) Upon expanding (unraveling) the network equations, we find that the output is the sum of the input plus four smaller networks (depicted in white, orange, gray, and cyan, respectively, and corresponding to terms in equation 11.5); we can think of this as an ensemble of networks. Moreover, the output from the cyan network is itself a transformation $\mathbf{f}_4[\bullet, \boldsymbol{\phi}_4]$ of another ensemble, and so on. Alternatively, we can consider the network as a combination of 16 different paths through the computational graph. One example is the dashed path from input $\mathbf{x}$ to output $\mathbf{y}$, which is the same in panels (a) and (b).
```

*[Prince, Figure 11.4](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf#page=204) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

### Gradients in Residual Connections

Equation {eq}`simple_derivative` expresses how the output $y$ changes with the first hidden state in a sequential network. With residual connections, the derivative includes contributions from several paths, as shown in {eq}`residual_connections_derivative`. Here, derivatives with respect to $f_i$ refer to the output of the corresponding learned function.

```{math}
:label: residual_connections_derivative

\frac{\partial y}{\partial f_1} = I + \frac{\partial f_2}{\partial f_1} + \left( \frac{\partial f_3}{\partial f_1} + \frac{\partial f_3}{\partial f_2} \frac{\partial f_2}{\partial f_1} \right) + \left( \frac{\partial f_4}{\partial f_1} + \frac{\partial f_4}{\partial f_2} \frac{\partial f_2}{\partial f_1} + \frac{\partial f_4}{\partial f_3} \frac{\partial f_3}{\partial f_1} +  \frac{\partial f_4}{\partial f_3} \frac{\partial f_3}{\partial f_2} \frac{\partial f_2}{\partial f_1} \right)
```

Generally, gradients that follow shorter paths tend to behave more predictably. Since both the identity term and various short chains of derivatives will contribute to the derivative for each layer, networks with residual links suffer less from shattered gradients.

## Residual Blocks

So far, we have implied that the additive functions $f(x)$ could be any valid network layer (e.g. fully connected or convolutional). This is mostly true, but the order of the operations in these functions is imperative. They must contain a nonlinear activation function like a ReLU, or the entire network will be linear. There are 3 important orders of operations in residual blocks.

- First, we place the ReLU activation function at the end ({numref}`residual_blocks`, a), so the output will always be non-negative. However, if we adopt this convention, then each residual block can only increase the input values. 

- Given this impediment, we typically change the order of operations such that the network starts with a linear transformation, followed by a residual block, illustrated in {numref}`residual_blocks`, b. Moreover, in the remaining of the network, we first apply the activation function (e.g. ReLU), then another linear transformation. 

- Sometimes, there may be several layers of processing within the residual block ({numref}`residual_blocks`, c), but these usually end with a linear transformation. Lastly, we note that starting a residual block with a ReLU operation, then it will not do anything if the initial input is all negative, as the ReLU operation will transform the entire input to zero. Therefore, it's typically better to start a network with a linear transformation, as in {numref}`residual_blocks`.b, rather than a residual block.

```{figure} ../figures/prince/ResidualOrder.svg
:name: residual_blocks
:class: prince-original
:alt: Three diagrams show a residual branch ending in ReLU, one ending in a linear transformation, and one containing two transformations.

Order of operations in residual blocks. a) The usual order of linear transformation or convolution followed by a ReLU nonlinearity means that each residual block can only add non-negative quantities. b) With the reverse order, both positive and negative quantities can be added. However, we must add a linear transformation at the start of the network in case the input is all negative. c) In practice, it’s common for a residual block to contain several network layers.
```

*[Prince, Figure 11.5](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf#page=205) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

## Batch Normalization

Residual connections help ensuring stable gradients during backpropagation. Yet, the residual connections may lead to **exponential growth of the variance**. Such exponential variance can trigger **numerical instability** and **exploding gradient** issues, disrupting model training. Fortunately, we can address it using **batch normalization**.

**Batch Normalization** (also known as BN) corrects layer output distributions **per batch** $\mathbf{\mathcal{B}}$. Below, we will illustrate how does BN work.

1. **Mean and standard deviation** of the batch are computed, as in {eq}`mean_std_bn`.

```{math}
:label: mean_std_bn

m_h = \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} h_i \quad \quad s_h = \sqrt{\frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} (h_i - m_h)^2}
```

2. **Standardize** the batch activations to have **mean zero** and **unit variance** ({eq}`standardize_bn`).

```{math}
:label: standardize_bn

h_i \leftarrow \frac{h_i - m_h}{s_h + \epsilon} \quad \forall i \in \mathcal{B}
```

3. The normalized variable ($h_i$) is **scaled** by $\gamma$ and **shifted** by offset $\delta$.

```{math}
:label: scale_and_shift_bn

h_i \leftarrow \gamma h_i + \delta \quad \forall i \in \mathcal{B}
```

After these operations, the activations ($h_i$) have **mean** $\mathbf{\delta}$ and **standard deviation** $\mathbf{\gamma}$ across the batch. Both quantities ($\delta, \gamma$) are **learned during training**. Note that we apply BN independently to each hidden unit.

```{admonition} Number of learned parameters
:class: tip

Adding batch normalization blocks increases the number of learnable parameters. As a rule of thumb, for each hidden unit we have **two additional learnable parameters**.

For example, in an **MLP** with $K$ layers, and $D$ hidden units in each layer, we will end up with $2 KD$ learnable parameters. In the case of a **CNN** with $K$ layers, each containing $C$ channels, we get $2 KC$ learnable parameters.
```

### Benefits of Batch Normalization

- **Maintains the variance of activations**, helping to avoid the disappearing or exploding gradient phenomena during training.

- **Combats the covariate shift** (different distributions in input data for different batches, which can confuse the learning model) by ensuring that each layer receives inputs with a consistent distribution.

- Allows for the **use of higher learning rates**, which can dramatically speed up network training.

### Cons of Batch Normalization

- Introduces **redundancy in weight parameters** and compensates with additional parameters, enlarging the model.

- **Relies on batch statistics**, which can vary, potentially affecting stability in smaller batches or at inference.

- **Adds complexity to the network's architecture**, requiring careful implementation, especially during the inference phase (i.e., testing). BN is typically applied after convolutional layers but before the non-linear activation functions. At inference time, BN relies on the entire population's statistics rather than individual mini-batch statistics for stability.

## ResNet

Residual connections are now a standard part of deep learning pipelines. We will discuss about **ResNet**, a common residual architecture.

In ResNets, each residual block includes a batch normalization operation, a ReLU activation function, and a convolutional layer. This sequence is repeated before the output is added back to the original input (see {numref}`resnet`.a). In very deep networks, the **parameter count can grow excessively large**. Bottleneck residual blocks optimize parameter usage by employing **three convolutions**. The first convolution uses a $1 \times 1$ kernel to **reduce the number of channels**, followed by a standard $3 \times 3$ kernel, and finally another $1 \times 1$ kernel to restore the channel count to its original size ({numref}`resnet`.b). This approach allows us to aggregate information over a $3 \times 3$ pixel area while using fewer parameters.

```{figure} ../figures/prince/ResidualResNet1.svg
:name: resnet
:class: prince-original
:alt: The standard block has two 3 by 3 convolutions. In the bottleneck block a 1 by 1 convolution changes the channel count on either side of the 3 by 3 convolution.

ResNet blocks. a) A standard block in the ResNet architecture contains a batch normalization operation, followed by an activation function, and a 3×3 convolutional layer. Then, this sequence is repeated. b). A bottleneck ResNet block still integrates information over a 3×3 region but uses fewer parameters. It contains three convolutions. The first 1×1 convolution reduces the number of channels. The second 3×3 convolution is applied to the smaller representation. A final 1×1 convolution increases the number of channels again so that it can be added back to the input.
```

*[Prince, Figure 11.7](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf#page=210) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

## Changing the number of channels with 1x1 convolutions

We saw that ResNet reduces the number of channels in very deep networks by applying the $1 \times 1$ kernels. Each element of the output layer is calculated by taking a **weighted sum** of all channels at the corresponding position (see {numref}`apply_1_x_1_conv`). This process can be repeated multiple times with different weights to produce as many output channels as required. The corresponding convolution weights are sized $1 \times 1 \times C_i \times C_o$, which is why it is referred to as $1 \times 1$ convolution. When combined with a bias and an activation function, this is equivalent to applying the same fully connected layer independently to the vector of input channels at every spatial position.

```{figure} ../figures/prince/Conv1DChannels.svg
:name: apply_1_x_1_conv
:class: prince-original
:alt: At one spatial position, a column of input channel values is multiplied by a weight matrix to form the output channel values.

1×1 convolution. To change the number of channels without spatial pooling, we apply a 1×1 kernel. Each output channel is computed by taking a weighted sum of all of the channels at the same position, adding a bias, and passing through an activation function. Multiple output channels are created by repeating this operation with different weights and biases.
```

*[Prince, Figure 10.14](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf#page=189) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

### Advantages of using the $1 \times 1$ convolutions

- **Dimensionality Reduction**: Reduces depth, controls complexity, and minimizes parameters in CNNs.
- **Channel-wise Feature Integration**: Combines features across channels for enhanced feature representation.
- **Efficient Network Depth Increase**: Adds depth with minimal computational cost, improving learning capacity.

(resnet-transfer-learning)=
## Transfer Learning

Suppose we want to train an image classifier but have only a few labelled examples of each class. A network trained on a large image collection has already learned to detect edges, textures and shapes. **Transfer learning** lets us reuse those features. We load the pretrained **feature extractor** and replace its original **classification head** with a new one. The new head takes the same features as input and produces one score for each of our target classes.

We pass the new training images through the network and compute the classification loss from the predicted scores and the target labels. We can choose which weights the optimizer updates.

- **Fine-tune only the head.** We freeze the pretrained feature extractor and train the new head to distinguish the target classes using the existing features.
- **Fine-tune the later layers.** We train the head and the last few layers of the feature extractor together. The early filters stay fixed, while the later layers learn to combine their responses into features better suited to the new classes.
- **Fine-tune the whole network.** We update the head and every layer of the feature extractor. A common choice is to use a smaller learning rate for the pretrained layers than for the new head, so the features change gradually.

When labelled images are scarce, training just the head gives us a starting point. We can then unfreeze more layers and compare accuracy on validation images to see whether adapting the features helps.

In [Part 3 of the land-use classification exercise](exercises-clean/landuse_cnn_part_3.ipynb), we adapt a network pretrained on ImageNet to aerial images from the **UC Merced Land Use Dataset**. The dataset groups images into 21 categories, including forest, runway and tennis court. In {numref}`transfer_learning_example`, we freeze the pretrained feature extractor and replace the 1,000-output ImageNet head with a new head that produces one score per land-use category.

```{figure} ../figures/cnn_transfer_learning.svg
:name: transfer_learning_example
:alt: The lower network copies and freezes the ImageNet feature extractor. Only its highlighted new 21-class head is trained on labelled aerial images.

For an aerial image labelled *tennis court*, the frozen extractor provides the features. Training updates only the new head’s weights and biases so it can use those features to predict land use.
```

## Summary

A residual block adds a learned change to its input. The shortcut carries features forward and gives gradients a direct path back through the block, which helps train deeper networks. Batch normalization uses mini-batch statistics during training and stored statistics at inference to control the scale of each feature channel. Transfer learning uses what a model has learned on one task as a starting point for another. We can keep the pretrained weights fixed or fine-tune some or all of them on the new task.

```{admonition} Exam questions
:class: danger
You do not need to memorize the equations or specific architectures. You should be able to explain why deeper sequential networks can be harder to train, including the idea of shattered gradients, and why residual connections give gradients shorter, more stable paths. You should also be able to describe the steps of batch normalization with its benefits and drawbacks, explain what a $1\times1$ convolution does and why bottleneck blocks reduce the number of parameters.

For transfer learning, you should be able to explain how a network pretrained on a large dataset is reused for a new task, and why this helps when labelled data are limited. In practice, this means replacing the original classification head and deciding which pretrained weights to update. Be ready to compare training only the new head, fine-tuning the later layers and fine-tuning the whole network, and to explain how validation performance can guide the choice.
+++
{bdg-primary}`written-exam`
```
