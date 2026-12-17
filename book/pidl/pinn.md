# Physics-Informed Neural Networks

## Brief Overview

Today's lecture focuses on **Physics-Informed Neural Networks (PINNs)**, a type of neural network that <u>uses known physical laws to guide its training</u>. This approach is particularly useful when dealing with systems where the underlying physics, typically described by *Ordinary or Partial Differential Equations* (ODEs/PDEs), are known or sufficiently understood.

PINNs are gaining attention in many areas related to our work. Their unique feature is the integration of physical principles into the learning algorithm, guiding the network towards solutions that are not only consistent with the observed data but also with the known laws of physics. To implement this, the **loss function** of PINNs is more complex than that of conventional neural networks. It typically includes terms that penalize departures from the physical equations governing the system, in addition to the usual data-driven terms like mean squared error. This pushes the network's output to agree with both the data and the physics. Because the physics enters the loss as a penalty, the governing equations are satisfied only approximately, not exactly. By embedding physical knowledge, PINNs can be more data-efficient, often requiring fewer data points to train effectively compared to traditional neural networks, as they leverage the underlying physics to supplement the learning process.

One interesting application of PINNs is in parameter **inversion** tasks, where the goal is to determine unknown system parameters or inputs based on observed data. The unknown parameters appear in the physics terms of the loss, so they can be trained together with the network weights. The values that let the network fit the observations while satisfying the governing equations are the estimates.

For practical implementation, PINNs often use Multi-Layer Perceptrons (MLPs). Grid-based models such as CNNs and sequence models such as RNNs work on discretized inputs. An MLP instead takes the coordinates themselves, such as time $t$ or position $x$, as continuous inputs and returns the value of the solution at that point. It therefore represents the solution as a continuous function of the coordinates, like the original physical equations, and automatic differentiation can compute its derivatives at any point. For these derivatives to be useful, the activation functions must be smooth, such as $\tanh$. A ReLU network is piecewise linear, so its second derivative is zero almost everywhere, and a term such as $\frac{d^2u}{dt^2}$ in the governing equation cannot be evaluated meaningfully.

To illustrate PINNs, we will work through an example involving a 1D damped oscillator. This example will show how PINNs can model systems governed by well-defined differential equations. We'll look at how to set up and train a PINN, including designing the loss function and incorporating physical laws into the model. Finally, we use the same example to discuss the limitations of PINNs.

## Basics of PINNs
As discussed in the {doc}`chapter overview <overview>`, there are several ways to combine data-driven models with physics. Here we focus on **PINNs (physics-informed neural networks)** ({ref}`Raissi et al., 2019 <pinn-ref-raissi>`), which are specialized neural networks that embed physical laws directly into their learning algorithms. They treat **physics as an inductive bias**, added through the loss function: the network itself is an ordinary MLP. PINNs usually learn by minimizing a loss function that includes separate terms for data fit and adherence to governing equations (i.e. ODEs or PDEs). This allows the model to learn from both data and physics, making it more data-efficient and physically consistent.

PINNs have been applied in many fields governed by ODEs or PDEs, such as:
* Computational Fluid Dynamics ({ref}`Raissi et al., 2019 <pinn-ref-raissi>`)
* Solid Mechanics ({ref}`Haghighat et al., 2021 <pinn-ref-haghighat>`)
* Hydraulic Transients in Pipelines ({ref}`Ye et al., 2022 <pinn-ref-ye>`)
* Traffic State Estimation ({ref}`Shi et al., 2021 <pinn-ref-shi>`)
* Seismic Wave Modelling ({ref}`Ren et al., 2024 <pinn-ref-ren>`)

For forward simulation with known parameters, a PINN is usually slower than an established numerical solver. PINNs are most useful when observations are sparse or noisy, or when unknown parameters must be inferred from data, as in the inverse problems described below.

## The PINN Framework

The PINN framework (see {numref}`pinn_framework`) consists of a neural network that integrates a data-driven approach with physics-informed constraints through boundary/initial conditions, and residuals on ODE/PDE equations. The neural network approximates the solution to the ODE/PDE by taking inputs usually in the form of spatial and temporal coordinates, and producing the value of the solution at those coordinates. When labeled training data is available, a data loss is computed between the network’s predictions and the observed values of the target variable(s). Simultaneously, physics-based loss terms are computed. These are derived from the residuals of the ODE/PDE at selected points in the domain, as well as residuals with respect to boundary conditions and initial conditions. By minimizing these terms during training, PINNs try to predict values that are consistent with the underlying physics. To compute these additional physics-based losses, we need the **derivatives** of the output with respect to the inputs. These are computed with the [automatic differentiation capabilities](https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) of Deep Learning frameworks such as PyTorch. Unlike finite differences, automatic differentiation gives the exact derivatives of the network's output, not an approximation. As usual, backpropagation adjusts the neural network parameters based on all the loss components we specified. The **total loss** which the optimizer uses to update weights is calculated as the weighted sum of the data loss, boundary/ initial condition loss, and residual loss, where the weights are specified as hyperparameters $\omega_{\mathcal{D}}$, $\omega_{\mathcal{B}}$, $\omega_{\mathcal{F}}$. 

```{figure} ../figures/pinn_framework_figure.png
:name: pinn_framework
:height: 300px
:align: center

Overview of the PINN framework
```

### Loss function of PINNs

The **data loss** is computed in the same way as traditional data-driven neural networks, e.g., the MSE between the predicted values and training data. Consider a training dataset of $N_{\text{data}}$ points, with input variable $z_i$, target variable $u_{\text{i}}$, and model prediction $\hat{u}_\theta(z_i)$. The data loss is then:

$$
\text{Data Loss:} \quad \mathcal{L}_{\mathcal{D}} = MSE_{\mathcal{D}} =  \frac{1}{N_{\text{data}}} \sum_{i=1}^{N_{\text{data}}} \left\| \hat{u}_\theta(z_i) - u_{\text{i}} \right\|^2
$$

The **boundary/initial condition loss** measures how well the model respects the boundary and initial conditions, evaluated at $N_{\mathcal{B}}$ points $z_i$ on the boundary or at the initial time. We write each condition so that a function $\mathcal{B}$ returns how far the prediction is from satisfying it. For example, the initial condition $u(0) = 1$ gives $\mathcal{B}(\hat{u}_\theta(0)) = \hat{u}_\theta(0) - 1$. The boundary/initial condition loss is then:

$$
\text{Boundary/Initial Condition Loss:} \quad \mathcal{L}_{\mathcal{B}} = \frac{1}{N_{\mathcal{B}}} \sum_{i=1}^{N_{\mathcal{B}}} \mathcal{B}(\hat{u}_\theta(z_i)) ^2
$$

The **residual loss** is the MSE of the residual of the ODE/PDE. To define the residual, write the governing equation with all its terms on one side, as $\mathcal{F}(u) = 0$. Substituting the network's prediction and its derivatives into the left-hand side gives the residual $\mathcal{F}(\hat{u}_\theta)$. It is zero where the prediction satisfies the equation, and its magnitude shows how far the prediction departs from it. For the damped oscillator in the example below, $\mathcal{F}(u) = m\frac{d^2u}{dt^2} + \mu\frac{du}{dt} + ku$. The residual is evaluated at $N_{\mathcal{F}}$ points $z_i$ sampled across the domain, called **collocation points**. These points need no measured targets, so they can be chosen freely and independently of the data used in the data loss. This loss term ensures that the neural network learns the underlying physics of the system. The residual loss is then:

$$
\text{Residual ODE/PDE Loss:} \quad \mathcal{L}_{\mathcal{F}} = MSE_{\mathcal{F}} = \frac{1}{N_{\mathcal{F}}} \sum_{i=1}^{N_{\mathcal{F}}} \mathcal{F}(\hat{u}_\theta(z_i)) ^2
$$

Finally, the **total loss** is a weighted sum of the loss components:

$$
\text{Total Loss:} \quad \mathcal{L}_{\text{total}} = \omega_{\mathcal{D}} \mathcal{L}_{\mathcal{D}} + \omega_{\mathcal{B}} \mathcal{L}_{\mathcal{B}} + \omega_{\mathcal{F}} \mathcal{L}_{\mathcal{F}}
$$ 

### Types of PINN Tasks and Required Loss Components

The loss components needed for a Physics-Informed Neural Network (PINN) depend on the specific task it is solving. Below is an overview of common PINN tasks and the corresponding loss terms.

#### **1. Simulation (Forward Problems)**
- **Description**: Solve ODEs/PDEs to predict system behavior in the absence of labeled data.
- **Required Loss Components**:
  - **Boundary/Initial Condition Loss** ($\mathcal{L}_{\mathcal{B}}$): Ensures the predicted solution aligns with the required physical constraints at boundaries and initial conditions.
  - **Residual Loss** ($\mathcal{L}_{\mathcal{F}}$): Enforces consistency with the governing equations across the domain.
- **Not Needed**:
  - **Data Loss** ($\mathcal{L}_{\mathcal{D}}$).

#### **2. Inverse Problems**
- **Description**: Estimate unknown quantities from observed data. These are often parameters of the governing equations, such as a friction coefficient, but they can also be source terms or boundary and initial conditions, such as an unknown inflow. The unknowns are trained together with the network weights (see {numref}`pinn_inverse`). Each unknown is updated only through the loss terms in which it appears.
- **Required Loss Components**:
  - **Data Loss** ($\mathcal{L}_{\mathcal{D}}$): Ensures the model predictions align with the observed data.
  - **Residual Loss** ($\mathcal{L}_{\mathcal{F}}$): Enforces the governing equations, which contain the unknown parameters.
- **If Known**:
  - **Boundary/Initial Condition Loss** ($\mathcal{L}_{\mathcal{B}}$): Include the conditions that are known. They are needed when the data alone do not determine the solution, for example when a few sensors measure the solution of a PDE in a 2D or 3D domain.

#### **3. Hybrid Models (Data + Physics)**
- **Description**: Reconstruct or forecast the solution of a partially observed system whose governing equations are fully known. The data constrain the solution where measurements exist, and the physics constrains it in the rest of the domain.
- **Required Loss Components**:
  - **Data Loss** ($\mathcal{L}_{\mathcal{D}}$): Fits the model predictions to the labeled data.
  - **Residual Loss** ($\mathcal{L}_{\mathcal{F}}$): Ensures physical consistency based on the governing equations.
- **If Known**:
  - **Boundary/Initial Condition Loss** ($\mathcal{L}_{\mathcal{B}}$): Include the conditions that are known. As for inverse problems, they are needed when the data alone do not determine the solution. For example, a flood forecast based on a few water-level gauges also needs the inflow at the upstream boundary.

### Summary Table

| Task                     | $\mathcal{L}_{\mathcal{D}}$ | $\mathcal{L}_{\mathcal{B}}$ | $\mathcal{L}_{\mathcal{F}}$ | Unknowns trained (parameters, sources, conditions) |
|--------------------------|-----------------------------|-----------------------------|-----------------------------|----------------------------------------------------|
| Simulation               | Not Needed                 | Required                    | Required                    | No                                                 |
| Inverse Problems         | Required                   | If known\*                  | Required                    | Yes                                                |
| Hybrid Models            | Required                   | If known\*                  | Required                    | No                                                 |

\* Needed when the data alone do not determine the solution, for example with a few sensors in a PDE problem.

## Example: 1D Damped Harmonic Oscillator
To see how the PINN framework works in practice, consider the 1D damped harmonic oscillator: a mass on a spring whose oscillation slowly dies out because of friction ({numref}`pinn_oscillator`). This example follows {ref}`Moseley (2021) <pinn-ref-moseley>`.

```{figure} ../figures/moseley/oscillator.gif
:name: pinn_oscillator
:alt: A mass attached to a spring moves back and forth, and its swings become smaller over time.
:height: 150px
:align: center

Animation of a 1D damped harmonic oscillator, from {ref}`Moseley (2022) <pinn-ref-moseley-workshop>`. © 2022 Ben Moseley, [MIT License](https://github.com/benmoseley/harmonic-oscillator-pinn-workshop/blob/main/LICENSE).
```

Suppose we have measured the position of the oscillator at a few times during the first part of its motion, and we want to predict where it will be later. A purely data-driven neural network trained on these measurements can fit them well, but it has no information about how the oscillator behaves after the last measurement. Its predictions beyond that point do not follow the oscillation ({numref}`pinn_nn_prediction`).

```{figure} ../figures/moseley/nn.gif
:name: pinn_nn_prediction
:alt: A neural network trained on measurements from the first part of the motion fits them, but its prediction does not follow the oscillation after the last measurement.
:height: 200px
:align: center

Predictions of a purely data-driven neural network during training, from {ref}`Moseley (2021) <pinn-ref-moseley>`. © 2021 Ben Moseley, [MIT License](https://github.com/benmoseley/harmonic-oscillator-pinn/blob/main/LICENSE).
```

The network was trained only to minimize the error at the $N$ measured times $t_i$,

$$
\mathcal{L}_{\mathcal{D}} = \dfrac{1}{N} \sum_{i=1}^N \left(\hat{u}_\theta(t_i) - u_i\right)^2,
$$

so nothing in training constrains its output after the last measurement.

To instead use a PINN, we add the governing ODE. The displacement $u(t)$ of a damped harmonic oscillator satisfies:

$$
m \dfrac{d^2u}{dt^2} + \mu \dfrac{du}{dt} + ku = 0
$$

where:
* $m$ is the mass of the oscillator
* $\mu$ is the coefficient of friction
* $k$ is the spring constant

The oscillator starts from rest at $u(0) = 1$, so its initial conditions are $u(0) = 1$ and $\frac{du}{dt}(0) = 0$. In this example, the measurements near $t = 0$ already constrain the start of the motion, so we do not add a separate initial-condition loss. This is the hybrid task from the table above. The total loss combines the data loss with the residual of the ODE at $M$ collocation points $t_j$, spread over the whole time interval, including the times after the last measurement:

$$
\mathcal{L}_{\text{total}} = \dfrac{1}{N} \sum_{i=1}^N \left(\hat{u}_\theta(t_i) - u_i\right)^2 + \dfrac{\omega_{\mathcal{F}}}{M} \sum_{j=1}^M \left( \left[ m \dfrac{d^2}{dt^2} + \mu \dfrac{d}{dt} + k \right] \hat{u}_\theta(t_j) \right)^2
$$

Because the residual is evaluated after the last measurement as well, the physics term constrains the prediction there too, and the PINN follows the oscillation over the whole interval ({numref}`pinn_pinn_prediction`). In the exercise, Task 1 instead simulates the oscillator from its initial conditions alone, using an initial-condition loss in place of the data loss.

```{figure} ../figures/moseley/pinn.gif
:name: pinn_pinn_prediction
:alt: A PINN trained on the same measurements, with the ODE residual evaluated across the whole interval, follows the oscillation after the last measurement.
:height: 200px
:align: center

Predictions of a PINN during training, from {ref}`Moseley (2021) <pinn-ref-moseley>`. © 2021 Ben Moseley, [MIT License](https://github.com/benmoseley/harmonic-oscillator-pinn/blob/main/LICENSE).
```

### Solving Inverse Problems

Inverse problems are those where we observe the behaviour of a system, but some parameters of its governing equations are unknown. For the damped oscillator, suppose we know the spring constant $k$ and set $m = 1$, but do not know the friction coefficient $\mu$. A PINN can estimate $\mu$ by treating it as a trainable parameter: $\mu$ appears in the residual loss, and the optimizer updates it together with the network weights. The data loss pulls the prediction toward the noisy observations, while the residual loss is small only when the prediction and $\mu$ together satisfy the ODE. At the end of training, the value of $\mu$ is the estimate. {numref}`pinn_inverse` shows the prediction approaching the observations as training proceeds. You will train this model in Task 2 of the exercise.

```{figure} ../figures/inverse_problem_pinn.png
:name: pinn_inverse
:alt: Three panels at training steps 0, 10000 and 30000 show noisy observations of the oscillator, the physics sampling points and the PINN prediction. The prediction starts flat and ends close to the exact solution.
:height: 300px
:align: center

A PINN trained on noisy observations of the damped oscillator, with the ODE residual evaluated at the physics sampling points. As training proceeds, the prediction approaches the exact solution while $\mu$ is estimated. Generated with the code of Task 2 in the {doc}`exercise <exercises-clean/pinn>`, which is adapted from {ref}`Moseley (2022) <pinn-ref-moseley-workshop>`.
```

#### Why not estimate all three parameters?

Above, we fixed $m = 1$ and estimated only $\mu$. Could the PINN estimate $m$, $\mu$ and $k$ all at once? Not from displacement data alone, because different combinations of the three parameters produce exactly the same motion.

To see this, take the oscillator from the exercise, with $m = 1$, $\mu = 4$ and $k = 400$, and a second oscillator with every parameter doubled: $m = 2$, $\mu = 8$ and $k = 800$. The ODE of the second oscillator is

$$
2\dfrac{d^2u}{dt^2} + 8\dfrac{du}{dt} + 800\,u = 2\left(\dfrac{d^2u}{dt^2} + 4\dfrac{du}{dt} + 400\,u\right) = 0.
$$

The expression in brackets is the ODE of the first oscillator. Two times an expression is zero exactly when the expression itself is zero, so any displacement $u(t)$ that satisfies one ODE also satisfies the other. Starting from the same initial conditions, the two oscillators therefore move in exactly the same way, and their displacement curves cannot be told apart. Physically, the second mass is twice as heavy and so twice as hard to accelerate, but its spring also pulls twice as hard and its friction also brakes twice as hard. These effects cancel.

The same argument works for any constant, not only 2. Dividing the ODE by $m$ shows what the motion actually depends on:

$$
\dfrac{d^2u}{dt^2} + \dfrac{\mu}{m}\dfrac{du}{dt} + \dfrac{k}{m}\,u = 0.
$$

Only the ratios $\mu/m$ and $k/m$ appear, so these ratios are all that displacement data can determine. Every combination of $m$, $\mu$ and $k$ with the same ratios fits the observations equally well.

This has two consequences for training a PINN with all three parameters trainable. First, the loss has no unique minimum, so the estimates of $m$, $\mu$ and $k$ need not converge to the true values. Second, setting all three parameters to zero makes the residual zero for any prediction, so the physics term would no longer constrain the network. Fixing $m = 1$ removes both problems: the PINN then estimates $\mu$ and $k$ relative to the mass, which is all the data can tell us.

All three parameters can be identified only with extra information. If we weigh the mass, $m$ is known and the ratios give $\mu$ and $k$. If we push the mass with a known external force $F(t)$, the ODE becomes $m\frac{d^2u}{dt^2} + \mu\frac{du}{dt} + ku = F(t)$. Doubling the parameters now doubles the left-hand side but not the right-hand side, so the motion changes, and the data can distinguish the two oscillators.

## Limitations of PINNs

The damped oscillator is a favourable problem for a PINN. It has a single input, $t$. Its solution varies smoothly, with about three oscillations on $t \in [0, 1]$. And its governing equation is known exactly. Engineering problems rarely have all three properties. This section uses the oscillator to show what makes PINNs hard to train or limits what a trained PINN can do, and points to the parts of the exercise where you can see these limitations yourself.

### The network must learn the derivatives too

The residual loss is computed from the derivatives of the prediction, not only from its values. For the oscillator, $\mathcal{F}(\hat{u}_\theta)$ contains $\frac{d^2\hat{u}_\theta}{dt^2}$, so the network has to get the curvature of the solution right as well as its values. A small error in the values can be a large error in the derivatives. Suppose the prediction is exact apart from a small ripple, $0.01\sin(200t)$, which oscillates about ten times faster than the solution. The ripple changes $\hat{u}_\theta$ by at most $0.01$, but it changes $\frac{d^2\hat{u}_\theta}{dt^2}$ by up to $0.01 \times 200^2 = 400$. That is as large as the term $ku$ itself, which is at most $400$ for $k = 400$ and $|u| \le 1$. A PINN is therefore only as good as the network's ability to represent a function whose derivatives also satisfy the governing equation. This is why the network needs smooth activation functions, as explained at the start of this page, and enough capacity to represent both the solution and its derivatives.

### The physics must be correct

The residual loss is an inductive bias, and it helps only if it is correct. Suppose we forget friction and write the residual with $\mu = 0$. Without friction, the ODE describes an oscillation that never dies out. The data loss then pulls the prediction toward the measured oscillation, whose amplitude decays, while the residual loss pulls it toward an oscillation with constant amplitude. Training ends in a compromise that matches neither the measurements nor the true motion. Adding measurements does not remove the conflict, because the wrong equation is still enforced across the whole domain. We can only correct the equation or lower its weight $\omega_{\mathcal{F}}$, and a lower weight also reduces the help that the physics gives. Real governing equations are often simplified, for example by neglecting a process or by assuming a uniform roughness. Where the simplification matters, the PINN inherits its error.

### Balancing the loss terms

The terms of the total loss measure different quantities, on very different scales. Consider an error of $0.01$ in the predicted displacement. In the data loss, it contributes $0.01^2 = 10^{-4}$. In the residual loss, the same error enters through the term $ku$ with $k = 400$ and contributes about $(400 \times 0.01)^2 = 16$, roughly 160,000 times more. With equal weights, the optimizer would work almost only on the residual. This is why Task 1 of the exercise multiplies the residual loss by $10^{-4}$, and Task 2 multiplies the data loss by $10^{4}$. The exercise calls these weights $\lambda$.

Poorly chosen weights lead to one of two failures. If $\omega_{\mathcal{F}}$ is too small, the physics is effectively ignored, and after the last measurement the PINN behaves like the purely data-driven network in {numref}`pinn_nn_prediction`. If $\omega_{\mathcal{F}}$ is too large, the network can satisfy the equation while ignoring the data or the initial conditions. The prediction $\hat{u}_\theta(t) = 0$, an oscillator at rest, has zero residual, so a heavily weighted residual can pull the prediction toward zero. Good weights depend on the problem and on the units of its variables. They are usually found by trial and error, which means training the PINN many times.

### Fast variations and spectral bias

Neural networks trained with gradient descent tend to learn the slowly varying parts of a function first and its rapid variations later. This tendency is called **spectral bias**, because slow variations correspond to low frequencies and rapid ones to high frequencies. In a PINN, it slows down or even prevents convergence when the solution varies quickly ({ref}`Waheed, 2022 <pinn-ref-waheed>`).

Task 3 of the exercise shows this effect. It raises the natural frequency of the oscillator, $\omega_0 = \sqrt{k/m}$, from 20 to 80, which means raising the spring constant from $k = 400$ to $k = 6400$. (This $\omega_0$ is a frequency, not one of the loss weights.) On $t \in [0, 1]$, the solution then completes about 13 oscillations instead of 3, and the PINN of Task 1 struggles to converge. The faster solution also needs more collocation points. The 100 points of Task 1 give about 31 points per oscillation at $\omega_0 = 20$, but only about 8 at $\omega_0 = 80$. As you will see, though, more points alone do not fix the problem. Task 3 tries a different remedy: it builds the expected shape into the model. The prediction becomes the network output multiplied by a sine wave whose frequency and phase are trained, so the network only has to learn how the amplitude changes slowly over time.

Rapid variations are common in engineering. Stress concentrates near cracks and sharp corners. In a flood, water depths and velocities change abruptly at building edges and at the wet–dry front. A pollutant plume carried by the wind can have a sharp concentration front. A PINN tends to resolve such features slowly, or to smooth them out.

### Computational cost

Training a PINN is expensive. At every training step, the residual is evaluated at all collocation points, and each evaluation needs derivatives of the network, computed by automatic differentiation. The gradient used to update the weights must then be propagated back through these derivative computations as well. Even the oscillator takes 15,000 training steps in Task 1 and 50,000 in Task 2. A PDE in two or three spatial dimensions, plus time, needs many more collocation points to cover its domain, so each step costs more. As noted in the section on the basics of PINNs, for forward simulation with known parameters an established numerical solver is usually faster.

### One trained network, one solution

A PINN takes only the coordinates as input, here the time $t$. The parameters of the equation, the initial conditions and the extent of the domain enter only through the loss. A trained PINN therefore represents a single solution: one oscillator, with fixed $m$, $\mu$ and $k$, starting from $u(0) = 1$, on $t \in [0, 1]$. To predict the motion from $u(0) = 0.5$, or for a stiffer spring, we have to train a new PINN. The same holds in space: a PINN trained for one geometry, such as a beam of a given length or a floodplain with a given terrain, does not transfer to another. We could add the parameters or the initial conditions as extra inputs, but then the network has to learn a whole family of solutions, which needs more collocation points and longer training. Surrogate models, described in the {doc}`chapter overview <overview>`, make the opposite trade-off: they are trained once, on many simulator runs, and can then predict new scenarios quickly.

```{admonition} Exam questions
:class: danger
For the exam, you should be able to compare the ways of combining physics and data described in the {doc}`chapter overview <overview>`, and explain how a PINN uses physics as an inductive bias through its loss function. You should know what each loss term measures, what collocation points are, and why a PINN uses an MLP with smooth activations that takes the coordinates as inputs. Given a problem, you should be able to tell whether it is a simulation, an inverse problem or a hybrid model, and which loss terms it needs. Finally, you should be able to explain the main limitations of PINNs.
+++
{bdg-primary}`written-exam`
```

## References

(pinn-ref-haghighat)=
Haghighat, E., Raissi, M., Moure, A., Gomez, H., & Juanes, R. (2021). A physics-informed deep learning framework for inversion and surrogate modeling in solid mechanics. *Computer Methods in Applied Mechanics and Engineering, 379*, 113741.

(pinn-ref-moseley)=
Moseley, B. (2021). [So, what is a physics-informed neural network?](https://benmoseley.blog/my-research/so-what-is-a-physics-informed-neural-network/) Blog post. Code and figures: [harmonic-oscillator-pinn](https://github.com/benmoseley/harmonic-oscillator-pinn), MIT License.

(pinn-ref-moseley-workshop)=
Moseley, B. (2022). [Harmonic oscillator PINN workshop](https://github.com/benmoseley/harmonic-oscillator-pinn-workshop). GitHub repository, MIT License.

(pinn-ref-raissi)=
Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). [Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations](https://doi.org/10.1016/j.jcp.2018.10.045). *Journal of Computational Physics, 378*, 686–707.

(pinn-ref-ren)=
Ren, P., Rao, C., Chen, S., Wang, J.-X., Sun, H., & Liu, Y. (2024). SeismicNet: Physics-informed neural networks for seismic wave modeling in semi-infinite domain. *Computer Physics Communications, 295*, 109010.

(pinn-ref-shi)=
Shi, R., Mo, Z., & Di, X. (2021). [Physics-informed deep learning for traffic state estimation: A hybrid paradigm informed by second-order traffic models](https://doi.org/10.1609/aaai.v35i1.16132). *Proceedings of the AAAI Conference on Artificial Intelligence, 35*(1), 540–547.

(pinn-ref-waheed)=
Waheed, U. B. (2022). Kronecker neural networks overcome spectral bias for PINN-based wavefield computation. *IEEE Geoscience and Remote Sensing Letters, 19*, 1–5.

(pinn-ref-ye)=
Ye, J., Do, N. C., Zeng, W., & Lambert, M. (2022). [Physics-informed neural networks for hydraulic transient analysis in pipeline systems](https://doi.org/10.1016/j.watres.2022.118828). *Water Research, 221*, 118828.
