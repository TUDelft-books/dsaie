# Probabilistic Deep Learning

In the previous lectures, we trained recurrent networks to forecast the drinking water demand of the next 24 hours. For each hour, the network returns a single number. The operators of the water network also need to know how much they can trust it. If the forecast for tomorrow's morning peak is 1,100 L/s, should they prepare for 1,150 L/s or for 1,400 L/s?

A **probabilistic forecast** answers this question with a range of likely values. In this section, we obtain one with **dropout**, a technique that switches off random neurons in a network. We first use dropout during training, where it helps to reduce overfitting. We then keep it active when we make predictions, which is called **Monte Carlo Dropout**. Each run of the network now gives a slightly different forecast, and the spread of these forecasts tells us how uncertain the model is. Finally, we turn the forecasts into prediction intervals and check whether these contain the observed values often enough while remaining narrow enough to be useful.

## Lectures
- {doc}`dropout`
- {doc}`mcd`

## Exercises
- {doc}`exercises-clean/waterdemand_rnn_part_4`
  
## Quiz
- {doc}`review`
