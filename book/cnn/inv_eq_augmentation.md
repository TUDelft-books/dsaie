# Invariance, Equivariance and Data Augmentation

## Introduction

This lecture will try to unpack the concepts of **translational invariance** and **translational equivariance** — key properties that enable CNNs to understand images consistently, regardless of object placement. We'll explore why these properties are crucial for CNNs to function effectively. Despite their strengths, we'll see how basic CNN models lack inherent invariance and equivariance to transformations like *rotation* and *scaling*. To partially address this issue — without designing sophisticated CNNs that inherently account for such transformations — we can resort using to *data augmentation*.

Diving into **image augmentation**, we'll review the main *geometric* and *photometric transformations* applied in computer vision. We'll touch on how these techniques not only prevent overfitting and enhance model generalization but also grant improved invariance and equivariance properties to our CNNs. We will also see the downsides and challenges of data augmentation, acknowledging that while these techniques are powerful, they come with trade-offs such as potential data quality degradation, introduction of biases, and increased computational demands.

## Translational Invariance

Suppose a classifier labels a photograph “plastic bottle.” If the bottle appears elsewhere in the image, we still want the classifier to call it a plastic bottle. When the predicted label stays the same under a shift, we call this **translational invariance**.

In {numref}`translational_invariance`, let $x$ be the original image, $t(x)$ the shifted image and $f(x)$ the predicted class label. The two images receive the same label, so

```{math}
:label: translational_invariance_formula

f(t(x)) = f(x).
```

```{figure} ../figures/translational_invariance.svg
:scale: 40%
:name: translational_invariance

The bottle moves toward the upper right. Both images receive the label “Plastic Bottle.” Adapted from [Bernhard Kainz, *Deep Learning*](https://www.youtube.com/watch?v=a4Quhf9NhMY).
```

## Translational Equivariance

Now suppose we want to mark the part of the image covered by the bottle. The marked region is the **segmentation mask**. If the bottle moves, the mask should move in the same direction and by the same amount so that it still covers the bottle. When a shift in the input produces the same shift in the output, we call this **translational equivariance**.

Follow the arrows in {numref}`translational_equivariance` from the original image at the top left. Going across and then down, we shift the image and predict its mask, $f(t(x))$. Going down and then across, we predict the mask first and then shift it, $t(f(x))$. Both paths should give the same mask, so

```{math}
:label: translational_equivariance_formula

f(t(x)) = t(f(x)).
```

```{figure} ../figures/translational_equivariance.svg
:scale: 40%
:name: translational_equivariance

The black silhouette is the predicted mask. It follows the bottle toward the upper right. Adapted from [Bernhard Kainz, *Deep Learning*](https://www.youtube.com/watch?v=a4Quhf9NhMY).
```

## How convolution and pooling respond to translations

### Why convolution is equivariant

Suppose a filter has learned to recognise the cap of the bottle in {numref}`translational_equivariance`. How can it find the cap when the bottle moves? A convolutional layer learns one set of weights for the filter and reuses it at every position. This **weight sharing** is the key to translational equivariance. When the filter sees the cap at its new location, it multiplies the same image values by the same weights and produces the same score. If each position had its own weights, the very same patch could receive a different score simply because it moved.

### Why pooling can make a classifier approximately invariant

For classification, a high score for the cap can help identify the bottle wherever the cap falls within a small region. **Max pooling** keeps the largest score in each region, as in {numref}`max_pooling`. To see what happens when the cap moves, take one row of the feature map and pool adjacent pairs. In the table, each pair in parentheses is one pooling window. The cap gives a score of 8 and the background gives 0. For this example, suppose the classifier takes just the two pooled values as input.

| Position of the cap response | Feature map grouped into pairs | Maximum of each pair |
| --- | --- | --- |
| First position | (8, 0) (0, 0) | 8, 0 |
| Second position | (0, 8) (0, 0) | 8, 0 |
| Third position | (0, 0) (8, 0) | 0, 8 |

Compare the first two rows. In both cases the classifier receives $(8, 0)$, so it gives the same prediction. Pooling has discarded the cap’s position *within* the first window. The order of the two values still tells the classifier *which window* contains the cap. In the third row, the cap crosses into the second window and the classifier receives $(0, 8)$.

Would it still predict “plastic bottle”? A classifier that treats a high score in either window as evidence of a bottle could give the same label in all three cases. One that relies more on the first window could change its prediction in the third case. Exact translational invariance would require the label to stay the same for every shift that keeps the bottle in view. Local pooling makes some shifts invisible to the classifier, which is why it supports **approximate translational invariance**.

## Translational Invariance and Equivariance in different fields

We've seen so far the theory behind these two concepts, but it's also imperative to understand how they are used. The table below illustrates the importance of both translational invariance and equivariance in various fields.

```{list-table}
:header-rows: 1

* - Field
  - Task Description
  - Invariance
  - Equivariance
* - **Image Classification**
  - Identify the categories represented in an image.
  - Crucial for recognizing objects regardless of their location in the image.
  - Less critical, as exact positioning within the image is not the primary concern.
* - **Object Detection**
  - Locate and classify individual objects within an image.
  - Important for consistently identifying objects anywhere in the image.
  - Important to accurately locate and bound objects within the image.
* - **Semantic Segmentation**
  - Classify each pixel in an image into a predefined category.
  - Less crucial, as the focus is on pixel-level classification.
  - Crucial to maintain spatial accuracy of pixel classifications relative to object positions.
```

## Are CNNs rotation and scale invariant?

So far we have considered translations. What happens if we rotate or scale an object? Will the CNN still be able to accurately recognize or classify it?

However, the answer is ***no***. **CNNs are not scale or rotation invariant** (or we can say that **CNNs are scale and rotation variant**) because they rely on fixed filters that are trained on specific sizes and orientations, leading to difficulties in recognizing scaled or rotated objects due to the changed spatial relationships and potential loss of important features.

Fortunately, one way to address it is to make use of **data augmentation**. Of course, we can also consider other CNNs that can inherently account for such transformations, but that is outside the scope of this course.

## Data (Image) Augmentation

Data Augmentation is about altering the original training data to increase it and diversify it. This approach improves model generalization on new data and reduces the risk of overfitting. 

For images, we usually employ **geometric** and **photometric** (i.e. changes made to the brightness, contrast, etc of the image) transformations. {numref}`data_augmentation` illustrates different transformations applied to an input image.

```{figure} ../figures/data_augmentation.svg
:scale: 60%
:name: data_augmentation

Flipping, rotating or brightening the image gives us several training examples with the same “cat” label. For segmentation, apply the same flip or rotation to the mask so it still covers the cat. Adapted from [Pranjal Ostwal](https://pranjal-ostwal.medium.com/data-augmentation-for-computer-vision-b88b818b6010).
```

### Benefits of Image Augmentation
It **enhances model robustness to translation, scaling, rotation or other transformations**. By using this technique, we can achieve better invariance as the model becomes consistent across various inputs. Moreover, we get better equivariance, such that the model produces appropiate responses to input transformations.

### Challenges of Image Augmentation
1. One of the main challenges when using image augmentation is the **risk of degrading the quality of the data**. By employing improper augmentation techniques or an excessive augmentation, we might end up changing the target label. For example, {numref}`data_augmentation_challenge` illustrates the case where cropping the input image changes the target class (e.g. input image is classified to "plastic bag", but the cropped image cannot be classified to "plastic bag" anymore).
2. It might **introduce bias** in the data, reducing model's understanding. 
3. Adds significant **overhead to the computational resources** and time required for processing. 
4. It is **hard to choose an appropiate augmentation technique** for specific tasks.

```{figure} ../figures/data_augmentation_challenge.svg
:scale: 30%
:name: data_augmentation_challenge

Cropping compromises the correctness of the original label.
```

## Summary

When an object moves across an image, its class label should stay the same (translational invariance) and its segmentation mask should move with it (translational equivariance). A convolutional filter shares its weights across positions, so the same patch produces the same response at its new location. Max pooling keeps only the highest score in each small region. A feature can move within a region and still give the classifier the same score. This helps the classifier keep the same label for small shifts (approximate translational invariance). A shift into another region can still change the prediction.

Data augmentation exposes a model to changes in orientation, scale or lighting during training. For classification, we can reuse the original label if it still describes the transformed image. For segmentation, we apply the same geometric transformation to the image and its mask so that each region stays aligned with the object it labels.

```{admonition} Exam questions
:class: danger
You do not need to memorize the formal definitions. You should be able to explain the difference between translational invariance and equivariance, and why they are connected to convolution, shared weights and pooling. You should also be able to explain why standard CNNs are not invariant to rotation or scaling, and how data augmentation can help.

You should be able to describe common geometric and photometric augmentations and discuss the benefits and risks of augmentation. You should also be able to explain two practical points: each transformation must keep the label valid, and augmentation adds computational cost.
+++
{bdg-primary}`written-exam`
```

## Resources

Chapter 10.1 {bdg-warning}`prince-udl`
