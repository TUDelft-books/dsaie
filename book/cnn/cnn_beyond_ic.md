# CNNs Beyond Image Classification

## Introduction

Image classification assigns labels to an image as a whole. Many applications also require spatial information: the location of individual objects, the boundaries between regions, or the value of a physical quantity at each point on a grid. CNNs can make these predictions by combining a feature extractor with an **output head**, the final layers that produce the predictions required by the task. Building on the [image classification lecture](cnn.md), we will examine object detection, semantic segmentation and prediction of continuous spatial fields.

**Resources**

- [Lecture slides](https://surfdrive.surf.nl/files/index.php/s/KQYkdD6UsDkUibt)
- Simon J. D. Prince, *Understanding Deep Learning* (MIT Press, 2023), sections 10.5.2, 10.5.3 and the discussion of U-Net in section 11.5.3. [Book website](https://udlbook.github.io/udlbook/)

## Object Detection

To identify individual objects in an image, a model must predict both their classes and their locations. **Object detection** combines these tasks: classification assigns a class label, and localisation estimates a **bounding box**, a rectangle enclosing the object. Predicting the box coordinates is a regression task. Each detection consists of a bounding box, a class label and a score used to rank or filter predictions. Several detections can have the same class label, and their boxes may overlap.

```{figure} ../figures/object_detection.svg
:name: object_detection
:alt: Object detections on the Beatles' Abbey Road album cover, with boxes labelled person around the band members and car around vehicles in the background.

Object detection applied to the Beatles' *Abbey Road* album cover. Each bounding box is annotated with a predicted class and score. Image from the [Deci YOLO-NAS example](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md).
```

## YOLO (You Only Look Once)

**YOLO** predicts bounding boxes and class probabilities for an entire image in a single forward pass. This avoids running a separate classifier on each candidate region and makes detection efficient. The network produces a fixed number of candidate boxes; post-processing filters these into a variable number of detections.

Here we study the original YOLO architecture, which uses 24 convolutional layers for feature extraction and two fully connected layers for the detection head ({numref}`YOLO_architecture`). Its feature extractor was adapted from a network pretrained on ImageNet, then trained for detection {cite:p}`beyond-redmon2016yolo`.

### Predictions on a grid

The model divides the image into an $S\times S$ grid. The cell containing the centre of an object's bounding box is responsible for detecting that object. The predicted box can extend beyond the cell boundaries: the grid organises the predictions, while the network uses features from the whole image.

```{figure} ../figures/cnn_yolo_architecture.svg
:name: YOLO_architecture
:alt: A 448 by 448 RGB image passes through 24 convolutional layers and two fully connected layers. Each of 49 grid cells has two sets of five box values and one set of 20 class probabilities.

The original YOLO architecture and its output tensor. Each grid cell has two box predictions, each with five values, and a shared set of 20 class probabilities.
```

Each cell predicts $B$ candidate boxes. A box is represented by five values: its centre coordinates $(x,y)$, width $w$, height $h$ and **box confidence**. The centre coordinates are offsets from the cell's top-left corner, normalised by the cell width and height. The box width and height are normalised by the dimensions of the whole image. Box confidence combines estimated object presence with localisation accuracy; we define it more precisely below.

For a task with $C$ classes, each cell also predicts $C$ class probabilities, conditional on an object being present. These probabilities are shared by all $B$ boxes in that cell. There are therefore $5B+C$ values per cell, giving an output tensor of shape

```{math}
:label: YOLO_output_tensor
S \times S \times (5B+C).
```

For the original model's 20-class detection task, $S=7$ and $B=2$. Its $7\times7\times30$ output tensor contains 98 candidate boxes, together with the class probabilities needed to score them.

### Confidence scores and post-processing

The **intersection over union** (IoU) measures how closely two bounding boxes overlap:

```{math}
\operatorname{IoU} = \frac{\text{area shared by both boxes}}{\text{area covered by either box}}.
```

IoU ranges from 0 for non-overlapping boxes to 1 for identical boxes. During training, it compares a predicted box with a **ground-truth box**, the reference box supplied in the training annotations. Within the responsible grid cell, the box predictor with the highest IoU is assigned to the object, and its confidence target is that IoU. Predictors not assigned an object have a confidence target of zero. At inference, the network estimates confidence from the image without access to ground-truth boxes.

For each candidate box, multiplying its confidence by the cell's conditional probability for a class gives a **class-specific detection score**. This score combines evidence for the class with the estimated quality of the box.

Post-processing first removes predictions whose class scores fall below a chosen threshold. Several remaining boxes may describe the same object. **Non-maximum suppression** (NMS) reduces these duplicate detections: for each class, it keeps the highest-scoring box and removes other boxes whose IoU with it exceeds an overlap threshold. The procedure repeats with the remaining boxes. Here IoU compares two predictions, rather than a prediction and a ground-truth box.

```{figure} ../figures/cnn_yolo_detections.svg
:name: YOLO_example
:alt: A car's centre marks its grid cell. Two overlapping boxes receive car scores of 0.72 and 0.54. Only the box scoring 0.72 appears in the final detection.

Filtering candidate detections. Both boxes pass a class-score threshold of 0.50. Their IoU of 0.75 exceeds an NMS overlap threshold of 0.60, so only the higher-scoring box is retained.
```

## Semantic Segmentation

Tasks such as mapping land cover or delineating flooded areas require predictions that follow the boundaries of regions. **Semantic segmentation** assigns a class label to every pixel, producing a **segmentation mask**. Pixels belonging to different objects of the same class receive the same label. Distinguishing individual objects within a class is a separate task, called **instance segmentation**.

(semantic-segmentation-with-encoder-decoder)=
### Semantic segmentation with an encoder and decoder

Classifying a pixel requires information about its surroundings. An **encoder** extracts features through successive convolutional blocks, using pooling or strided convolutions to reduce their spatial resolution. Deeper features have larger receptive fields and capture context over broader regions of the image. Downsampling makes these representations more compact, but reduces the spatial detail available for locating boundaries.

A **decoder** progressively increases the resolution of the feature maps through upsampling and applies convolutions to combine and refine the features. It produces a prediction at each location on the output grid. In {numref}`semantic_segmentation_archi`, the encoder reduces a $32\times32$ input to an $8\times8$ representation, and the decoder restores the original grid dimensions. The encoder and decoder are trained together using images and their labelled segmentation masks.

```{figure} ../figures/cnn_segmentation_decoder.svg
:name: semantic_segmentation_archi
:alt: A street patch passes through grids of width 32, 16 and 8, then back to 16 and 32. Class scores at a marked location select road in the output mask.

An encoder–decoder for semantic segmentation. The encoder reduces spatial resolution to extract contextual features; the decoder upsamples these features to produce class scores at the input resolution.
```

At the output, a $1\times1$ convolution maps the decoder features to one score, or **logit**, per class at each pixel. For an image of height $H$ and width $W$ with $C$ mutually exclusive classes, the score tensor has shape $H\times W\times C$. A softmax over the class dimension converts these logits to class probabilities. Selecting the highest-scoring class at each pixel produces an $H\times W$ mask of class indices. During training, cross-entropy measures the error against the reference class at each pixel.

### Upsampling

**Upsampling** increases the height and width of a feature map. It supplies values on a finer grid so that subsequent layers can make predictions at a higher spatial resolution. Common methods include:

- **Nearest-neighbour upsampling:** assigns each output position the value of the nearest input sample. Doubling both dimensions repeats each value in a $2\times2$ block.
- **Max unpooling:** places each pooled value back at the position recorded by a corresponding max pooling layer and fills the other positions with zeros. It requires the saved pooling indices and cannot recover the values discarded during pooling.
- **Bilinear interpolation:** computes output values as weighted averages of neighbouring samples along both spatial axes. The weights depend on the output position relative to the input samples.

```{figure} ../figures/cnn_segmentation_upsampling.svg
:name: segmentation_upsampling
:alt: A two-by-two map containing 1, 4, 7 and 10 expands to four-by-four maps by repetition, returning maxima to saved positions, or interpolating between the four corners.

Three ways to expand a $2\times2$ feature map to $4\times4$. Max unpooling uses the marked positions saved during pooling. The bilinear example aligns the corner sample centres of the input and output grids.
```

A **transposed convolution** with stride greater than one can also increase spatial resolution using learned weights, as shown in {numref}`transposed_conv` in the convolution and pooling lecture. Upsampling alone does not recover information lost during downsampling. Accurate boundaries also depend on the features available to the decoder, which motivates the skip connections in U-Net.

## U-Net

The coarsest encoder representation, called the **bottleneck**, contains contextual features but has limited spatial resolution. Earlier encoder layers retain more detail about edges and boundaries. **U-Net** makes these earlier features available to the decoder through **skip connections** between matching spatial resolutions. Each connection concatenates encoder features with upsampled decoder features along the channel dimension. The following convolutions learn to combine spatial detail from the encoder with contextual information from the decoder {cite:p}`beyond-ronneberger2015unet`.

```{figure} ../figures/cnn_unet_skips.svg
:name: U-NET
:alt: A U-Net with two pooling steps passes encoder features across to the decoder at matching resolutions. At 16 by 16, two sets of 32 channels join to make 64.

A simplified U-Net with two downsampling stages. Skip connections concatenate encoder and decoder features at matching resolutions. The illustrated convolutions use padding to preserve spatial dimensions.
```

For example, at the $16\times16$ stage in {numref}`U-NET`, the decoder has 32 channels and receives another 32 from the encoder. Concatenation produces a $16\times16\times64$ tensor: the spatial dimensions stay the same, while the numbers of channels add. The next convolution can combine all 64 input channels.

### Spatial dimensions

Concatenation requires encoder and decoder features with matching heights and widths and corresponding spatial locations. The illustrated network uses padding to preserve dimensions within convolutional blocks, and its two pooling operations are matched by two upsampling operations. The original U-Net used *valid* convolutions, which reduce the feature-map dimensions. Its encoder maps therefore had to be cropped before concatenation, and its output mask covered the central part of the input image.

U-Net is **fully convolutional**: it has no fully connected layers tied to a fixed input size. The same learned weights can therefore process images of different sizes, provided the pooling, upsampling and skip connections produce compatible spatial dimensions.

### Spatial regression: predicting flood arrival times

An encoder–decoder can also predict a continuous quantity at each grid cell. This changes the output head and training objective, while retaining the architecture for extracting and combining spatial features.

The [flood arrival time workshop](exercises-clean/FAT_application.ipynb) uses a U-Net to predict the time elapsed between a dike breach and the arrival of floodwater at each location reached by the flood. Its inputs are three $64\times64$ maps: elevation and terrain slopes in the $x$ and $y$ directions. The simulations vary the terrain while keeping the breach location and discharge fixed.

The output head produces one continuous value per grid cell, giving a $64\times64\times1$ prediction tensor. Training minimises mean squared error against simulated arrival times on a normalised scale. The predictions are converted back to hours for interpretation. This is **spatial regression**, with a continuous target at each location.

## Summary

Object detection predicts bounding boxes, class labels and scores for individual objects. The original YOLO produces a fixed set of candidates in a single forward pass; score thresholding and non-maximum suppression select the final detections.

Semantic segmentation predicts a class at each pixel. Encoder–decoder networks combine feature extraction at coarser resolutions with upsampling to make these spatial predictions. U-Net adds skip connections that supply the decoder with detailed encoder features. Changing the output head and loss allows the same architecture to predict continuous spatial fields, such as flood arrival times.

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: beyond-
```
