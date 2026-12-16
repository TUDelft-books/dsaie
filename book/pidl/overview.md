# Physics-Informed Deep Learning

In civil and environmental engineering, we often know the laws that govern a system. Water spreading over a floodplain conserves mass and momentum, and a loaded beam deforms according to the balance of forces. A purely data-driven model does not use this knowledge. It must learn the behaviour of the system from examples alone, which takes a lot of data, and it can return predictions that break physical laws, especially for conditions unlike those in its training data.

In the {doc}`introduction to deep learning <../intro_deeplearning/introduction>`, we saw that **inductive biases**, assumptions built into a model, help it learn from limited data. Convolutional layers, for example, assume that nearby pixels are related. Known physics can serve as an inductive bias too. Guiding a model toward physically plausible solutions **reduces the amount of data** it needs, and can make its predictions more **interpretable** and **robust**. {numref}`pinn_diagram` compares a purely data-driven model with a physics-informed one.

```{figure} ../figures/dd_vs_pinn_diagram.png
:name: pinn_diagram
:alt: Two flowcharts side by side. In the data-driven one, inputs pass through an AI model to outputs, which a loss compares with targets. In the physics-informed one, the model box contains both the AI model and physics knowledge.
:height: 300px
:align: center

Data Driven AI Models vs. Physics-Informed AI Models
```

## Combining data and physics

There are several ways to combine a data-driven model with physical knowledge. Predicting how a flood spreads after a dike breach shows three of them.

- **Correcting a numerical simulator.** We run the simulator as usual, and a data-driven model learns how its predictions differ from measured ground truth. A hydrodynamic model might predict water levels at a set of gauges, and the network learns to correct the systematic errors that remain, for example from simplified physics or uncertain roughness coefficients. The simulator provides a physically consistent prediction, and the data-driven model only adjusts it. This approach needs observations of the real system, and the correction is reliable only for conditions similar to those observed.

- **Building a surrogate model.** We use the simulator to generate a dataset of scenarios and train a data-driven model to learn a shortcut of its input–output relationship. In the {doc}`flood arrival times workshop <../cnn/exercises-clean/FAT_application>`, a U-Net learned to map the terrain to the flood arrival time map that a hydrodynamic model would compute. Generating the training data takes many simulator runs, but this cost is paid once. Afterwards, the surrogate makes a prediction much faster than the simulator. This speed makes it practical to run thousands of scenarios, for example to estimate uncertainty by sampling uncertain inputs, to compare design alternatives, or to forecast in real time for early warning. However, a surrogate learns the simulator, not reality: it inherits the simulator's errors. It is also reliable only within the range of scenarios used to generate its training data. A terrain or breach location unlike any of the simulated ones can give a poor prediction, with no warning sign.

- **Adding physics to the model itself.** We build physical knowledge into the data-driven model. This can be done through the architecture, for example with an output activation that cannot predict negative water depths, or with layers designed to conserve mass. It can also be done through the loss function, by penalizing predictions that violate the governing equations, as **Physics-Informed Neural Networks (PINNs)** do.

In this chapter, we focus on PINNs. They use an ordinary neural network and add the physics through the loss function, so they show clearly how data and physics can be combined in one model. With the same framework, a PINN can simulate a system from its governing equations, estimate unknown parameters from observations, or fill the gaps between sparse measurements.

## Lectures

- {doc}`pinn`

## Exercises

- {doc}`exercises-clean/pinn`

<!-- Hidden until released
## Quiz

- {doc}`review`
-->
