# Monte Carlo Dropout

Suppose our LSTM predicts that tomorrow's demand for drinking water will peak at 1,100 L/s. This number alone does not tell the operators how far the real peak could be from the forecast. If similar days are common in the training data, the model may be very accurate. If tomorrow is the first day of an exceptional heat wave, it may be far off. In both cases, the network returns a single number and gives no warning.

In the [previous lecture](dropout.md), we used dropout during training to reduce overfitting. **Monte Carlo Dropout** (MCD) keeps dropout active when the network makes predictions. We run the network many times on the same input, and use the spread of the results to estimate the uncertainty of the model. In this lecture, we look at the different types of uncertainty and at how MCD works. We then build **prediction intervals** from its results and learn how to evaluate them.

## Resources
[Slides](https://surfdrive.surf.nl/files/index.php/s/amyPZQpMv7URk4Z)

## Understanding Uncertainty in Machine Learning

The uncertainty of a prediction can come from two sources:

- **Aleatoric uncertainty** is the noise in the data. Water demand depends on the decisions of thousands of people, and sensors make small measurement errors. Even a perfect model could not predict these variations, and collecting more data of the same kind does not remove them.

- **Epistemic uncertainty** is our lack of knowledge about the best model. It is large where we have few training data, for example during an exceptional heat wave. We can reduce it by collecting more data or by improving the model.

You have already seen both in [Bayesian linear regression](../bayesian/linear_models.md). The variance of the predictive distribution in {eq}`bayesreg-finalmarginal2` has two terms: the first is the noise in the observations (aleatoric), and the second comes from the uncertainty in the weights (epistemic).

## How Monte Carlo Dropout Works

A network trained with dropout can be seen as an ensemble of many sub-networks. In standard dropout, we switch off dropout at inference and obtain a single prediction. With MCD, we use the sub-networks one by one:

1. We train the network with dropout, as usual.
2. We keep dropout active and give the network the input for which we want a prediction.
3. We repeat this $k$ times with the same input. Each forward pass switches off different neurons, so it gives a slightly different prediction.

The result is an ensemble of $k$ predictions. Where the sub-networks agree, the model is confident. Where they disagree, the epistemic uncertainty is large.

In PyTorch, we keep dropout active by leaving the network in training mode with `model.train()`, without updating any weights. If the network also contains batch normalization, only the dropout layers should be in training mode.

The main advantage of MCD is that we train a single network. We still need $k$ forward passes for each prediction, but these are much cheaper than training $k$ networks. MCD also has a theoretical basis. {cite:t}`mcd-gal2016dropout` showed that it approximates Bayesian inference over the weights of the network, which is usually too expensive to carry out exactly.

### Choosing the dropout rate and the layers

The **dropout rate** controls how much the predictions differ from each other:

- **Higher dropout rates** switch off more neurons and give more diverse predictions. If the rate is too high, the network underfits and its predictions become less accurate.
  
- **Lower dropout rates** give predictions that are closer together. The network keeps more of its capacity, but the ensemble may underestimate the uncertainty.

We also need to choose **which layers** use dropout. Early layers extract simple features, such as edges and textures in an image, while later layers combine them into more complex patterns. Dropout in the early layers therefore affects everything that follows, while dropout in the last layers only changes how the final features are combined. Both choices are usually made by comparing a few options on the validation set.

## Prediction Intervals (PIs)

A list of $k$ predictions is difficult to use in practice. We can summarize it with a **prediction interval** (PI), a range of values in which we expect the true value to lie with a certain probability.

### Building PIs
To build a prediction interval, we follow this procedure:

1. **Get the forecasts** of the $k$ models in the ensemble. With MCD, these are the $k$ forward passes with dropout active.
2. **Select the level of confidence** for the PI, typically $95\%$.
3. **Sort the predictions** in ascending order.
4. **Identify the percentiles** that give the lower and upper bounds of the interval. For a $95\%$ level, these are the $2.5$th and $97.5$th percentiles, which leave out $2.5\%$ of the predictions on each side.

With $100$ predictions, for example, the bounds are approximately the 3rd and the 98th values in the sorted list. When we forecast the demand for the next 24 hours, we repeat this for each hour and obtain 24 intervals.

### Does a 95% interval contain 95% of the observations?

Not necessarily. The interval contains 95% of the **predictions of the ensemble**, but this does not mean that it contains 95% of the **observed values**. There are two reasons:

- The spread of the predictions reflects the epistemic uncertainty only. It does not include the noise in the data, so the interval may be too narrow.
- The spread depends on the dropout rate, which we choose ourselves. With a rate of 0, all the predictions are identical and the interval has zero width. As we increase the rate, the interval becomes wider, although the data have not changed.

We therefore treat 95% as a target that we need to verify. We build the intervals for the validation set, count how many observations fall inside, and adjust the dropout rate until the result is close to 95%. The test set is used only once, at the end, to check that the chosen rate also works on new data. 

This procedure compensates for the missing noise by making the intervals wide enough, but it only works on average. An interval can still be too narrow in some situations and too wide in others.

### What makes a good PI?

PIs should meet the **target coverage** and be as **narrow** as possible.

- **Coverage** is the proportion of observations that fall within the prediction intervals. It is linked to *reliability*: if we aim for 95%, about 95% of the observations should be inside.
  
- **Narrowness** refers to the width of the intervals. It is linked to *informativeness*: knowing that the peak will be between 1,050 and 1,150 L/s is much more useful than knowing that it will be between 500 and 1,700 L/s.

The two are in conflict. A very wide interval contains almost every observation, but it does not help us make a decision. A very narrow one is informative, but often wrong. The dropout rate controls this trade-off: higher rates usually give wider intervals with a higher coverage, and lower rates give narrower intervals that miss more observations. Among the rates that reach the target coverage on the validation set, we choose the one with the narrowest intervals.

### Evaluating PIs

To make this choice, we need to measure coverage and narrowness. The *Prediction Interval Coverage Probability* (**PICP**) measures **coverage**. It is the proportion of observations that fall within their prediction intervals:

$$
PICP = \dfrac{1}{N} \sum^N_{i=1} I \left( y_i \in [L_i, U_i] \right)
$$

where:
* $N$ is the total number of observations
* $y_i$ is the actual value of the $i$-th observation
* $L_i$ and $U_i$ are the lower and upper bounds of the prediction interval for the $i$-th observation
* $I(\cdot)$ is the indicator function, which returns $1$ if $y_i$ falls within $[L_i, U_i]$, and $0$ otherwise

If 960 out of 1,000 observations fall inside their intervals, the PICP is 0.96, or 96%. We compare this value with our target.

The *Prediction Interval Normalized Average Width* (**PINAW**) measures **narrowness**. It is the average width of the intervals, divided by the range of the observed values:

$$
PINAW = \dfrac{1}{R \cdot N} \sum^N_{i=1} \left( U_i - L_i \right)
$$

where $R$ is the difference between the maximum and minimum observed values, and the other symbols are the same as above. If the observed demand varies between 400 and 1,400 L/s, then $R = 1{,}000$ L/s. A PINAW of 0.1 means that the intervals are on average 100 L/s wide.

The two metrics should always be read together. A PICP of 100% is easy to obtain with very wide intervals, and a PINAW close to 0 is easy to obtain with intervals that miss most observations.

### From Intervals to Point Predictions
Many applications still need a single value. We can derive it from the $k$ predictions $\hat{y}_1, \dots, \hat{y}_k$ in several ways:

- The **mean** is the most common choice. It is suitable when we want to keep the squared error low:

  $$\hat{y} = \frac{1}{k}\sum_{i=1}^k \hat{y}_i$$

- The **median** is less sensitive to a few extreme predictions:

  $$\hat{y} = \text{median}(\{\hat{y}_1, ..., \hat{y}_k\})$$

- The **mode** is the most frequent value, which we can estimate from a histogram of the predictions. It can be useful when the predictions form separate groups, because the mean could then fall between the groups, where there are almost no predictions.

- A **low or high percentile** is a better choice when errors in one direction are more serious than in the other. Consider the load-bearing capacity of a bridge. Overestimating it could be dangerous, while underestimating it only makes the assessment more cautious. An engineer would therefore not use the mean or the median, but a low value, such as the 5th percentile. For the peak in water demand, the risk is the opposite, and the operators would use a high percentile.

The percentiles have the same limitation as the intervals: they describe the predictions of the ensemble, so we should check on validation data how often the true value falls below or above them.

## Limitations and Alternatives

MCD is easy to apply to any network with dropout, but it has two main limitations:

- **Partial uncertainty.** MCD primarily captures epistemic uncertainty and does not model the noise in the data.
  
- **Sensitivity to our choices.** The results depend on the dropout rate, on the layers where we apply dropout and on the number of forward passes $k$.

There are two common alternatives to estimate epistemic uncertainty:

- **Deep Ensembles** train several networks independently and combine their predictions. They often give better uncertainty estimates, but the cost of training grows with the number of networks.
  
- **Bayesian Neural Networks** learn a probability distribution for each weight instead of a single value. This is a more principled approach, but it is usually very expensive.

To include aleatoric uncertainty as well, we can train the network to predict the variance of the noise together with the mean. This can be combined with any of the methods above.

## Summary

A prediction can be uncertain because the data are noisy (aleatoric) or because we do not know the best model (epistemic). MCD estimates the epistemic part by keeping dropout active at inference and running the same network many times.

From the resulting predictions, we can build prediction intervals. Their nominal level, such as 95%, is not guaranteed, so we measure the coverage with the PICP and the width with the PINAW. We choose the dropout rate that reaches the target coverage on the validation set with the narrowest intervals, and check it once on the test set.

```{admonition} Exam questions
:class: danger
You should be able to explain the difference between aleatoric and epistemic uncertainty, and how MCD estimates the latter. You should know how to build a prediction interval from an ensemble of predictions, and explain why its coverage has to be verified. You should also be able to interpret the PICP and PINAW, and use them to choose between models or dropout rates.
+++
{bdg-primary}`written-exam`
```

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: mcd-
```
